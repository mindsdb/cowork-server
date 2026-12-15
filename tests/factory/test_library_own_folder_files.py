"""A project's own Library folder after the listing: the watcher watches each
folder that holds a page, at any depth; the delete keeps a listed file byte for
byte; and images and Restore file resolve against the folder."""

import asyncio
import errno
import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import signal
import sqlite3
import stat
import subprocess
import sys
import tracemalloc
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote
from uuid import UUID, uuid4

import pytest
from sqlalchemy.exc import OperationalError

from cowork.common import paths
from cowork.common.paths import rejoined_path
from cowork.common.settings.app_settings import get_app_settings
from cowork.common.structured_logging import make_formatter
from cowork.factory import library, library_actions, library_files, library_purge, library_watcher, start, write_path
from cowork.factory.contract import FACTORY_LIBRARY_PAGES_PATH, LIBRARY_MAX_BODY_BYTES
from cowork.factory.library import LibraryError
from cowork.factory.library_action_contracts import LibraryActionPage, LibraryActionRequest
from cowork.factory.library_contracts import PageActor, path_key
from cowork.factory.library_folder import list_library_folder, save_library_folder
from cowork.factory.models import FactoryProjectLibraryFolder, LibraryPageRow
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_factory_lineage import LIBRARY_FOLDER_ROLLBACK, LIBRARY_FOLDER_ROLLBACK_HEAD, _factory_heads
from tests.factory.test_library_project_folder import (
    LISTED,
    OWNER,
    PNG,
    _delete_archived,
    _delete_project,
    _keeps_file,
    _list_file,
    _put,
    _row,
    _set_folder,
    _store_page,
)
from tests.factory.test_library_watcher import _configured, _running, _until

Change = library_watcher.Change
POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="links and permission bits on POSIX")
#: Writable folders on volumes that fold case, separated by ``os.pathsep``,
#: such as mounted HFS+, exFAT and FAT32 disk images on a Mac.
FOLDING_VOLUMES_VAR = "COWORK_TEST_FOLDING_VOLUMES"
#: The root of a mounted volume no other test writes to, such as an APFS
#: disk image on a Mac, where a project's Library folder sits beside the
#: ``.Trashes`` folder Finder keeps at a volume's root.
VOLUME_ROOT_VAR = "COWORK_TEST_VOLUME_ROOT"


def _own_folder(*, db_uri: str, project_id: str, tmp_path: Path) -> Path:
    folder = tmp_path / "Team notes"
    folder.mkdir()
    _set_folder(db_uri=db_uri, project_id=project_id, folder=folder)
    return folder


def _listed(*, db_uri: str, project_id: str, folder: Path, path: str, body: bytes) -> tuple[str, Path]:
    """A file the user keeps in the folder, and the page a listing made for it."""
    file = _put(folder=folder, path=path, body=body)
    return _list_file(db_uri=db_uri, project_id=project_id, path=path, body=body), file


def _versions(*, home, page_id: str) -> list[tuple[int, str]]:
    return home.rows(
        sql="SELECT version, json_extract(actor, '$.kind') FROM page_versions WHERE page_id = ? ORDER BY version",
        parameters=(page_id,),
    )


def _edit(*, file: Path, body: bytes) -> None:
    """Save the file as an editor does: a temporary file renamed over it."""
    temporary = file.with_name(f".{file.name}.swp")
    temporary.write_bytes(body)
    temporary.replace(file)


def _fingerprint(*, file: Path) -> tuple[str, int, int]:
    """What a delete that rewrote or replaced the file would change: its bytes' sha256, its inode and its mtime."""
    info = os.lstat(file)
    return hashlib.sha256(file.read_bytes()).hexdigest(), info.st_ino, info.st_mtime_ns


# --- The watcher -------------------------------------------------------------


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
        # The watcher's audit passes over the file again and finds nothing new.
        await asyncio.sleep(2)

    assert _versions(home=home, page_id=page_id) == [(1, "external"), (2, "external")]
    assert library.get_page(db_uri=home.db_uri, owner_user_id=OWNER, page_id=page_id).body_markdown == (
        "# Notes\n\nA line from the user's editor.\n"
    )
    assert file.read_bytes() == b"# Notes\n\nA line from the user's editor.\n"


def test_an_event_that_spells_a_watched_folder_or_name_another_way_still_matches(
    watched_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """An agent's page stored under ``findings/`` lands in the user's
    ``Findings/`` on APFS, which reports the folder as it is on disk. A name
    the system reports in NFD matches a page stored in NFC. An event for an
    unregistered name, or in a folder no page is in, opens nothing."""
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

    def observed_check(*, db_uri, page_id, notify):
        opened.append(page_id)
        return check(db_uri=db_uri, page_id=page_id, notify=notify)

    monkeypatch.setattr(library_watcher, "check_page_file", observed_check)

    agent_file = folder / stored
    agent_file.write_bytes(b"# Edited by the user\n")
    on_disk = folder / "Findings" / agent_file.name
    case_insensitive = on_disk.exists()
    watcher._process(changes={(Change.modified, os.fspath(on_disk))})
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
    # Each stored spelling is a watched folder of its own, which on APFS is one folder on disk.
    assert {folder / "Findings", folder / "findings"} <= watcher.roots
    assert (folder / "findings").samefile(folder / "Findings") == case_insensitive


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
    assert watcher.stops == {big: library_watcher.StoppedFolder(project_id=project, status=stopped)}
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
    # A page published into the stopped folder leaves the watch as it is; one beside it wakes the watch.
    library_watcher.refresh_watch_targets(db_uri=home.db_uri, path=big / "new.md")
    assert not watcher.refresh.is_set()
    library_watcher.refresh_watch_targets(db_uri=home.db_uri, path=small_file.parent / "new.md")
    assert watcher.refresh.is_set()


# --- The delete and Archived -------------------------------------------------


def _window() -> dict[str, str]:
    from cowork import app_secret
    from tests._launch_handoff import PROOF

    return {app_secret.WINDOW_PROOF_HEADER: PROOF}


def _archived_list(*, library_api, project_id: str) -> dict[str, dict]:
    """The window's Library list, archived pages included, by page id."""
    response = library_api.get(FACTORY_LIBRARY_PAGES_PATH, params={"project_id": project_id, "include_trashed": "true"})
    assert response.status_code == 200, response.text
    return {page["page_id"]: page for page in response.json()["pages"]}


def _route_delete(*, library_api, page_id: str, keep_file: bool):
    return library_api.post(
        f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/delete", headers=_window(), json={"keep_file": keep_file},
    )


@pytest.mark.usefixtures("handoff_held")
def test_the_list_says_whose_file_delete_keeps_and_delete_does_what_its_dialog_said(
    factory_home, factory_work_item_project, tmp_path, library_api,
):
    """The window's Delete dialog says whether the page's file stays, from the list's ``delete_keeps_file``, and
    sends that back as ``keep_file``. A file the listing found stays byte for byte, and so does a file Cowork made
    that the person edited while its page was archived. A file Cowork made that still holds its page's version
    goes, as a file in the store's Library folder does. Each kept file is recorded, so no later listing lists it."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    listed_id, listed_file = _listed(db_uri=db_uri, project_id=project, folder=folder, path=LISTED, body=b"# Mine\n")
    edited_id = _store_page(db_uri=db_uri, project_id=project, kind="source")
    untouched_id = _store_page(db_uri=db_uri, project_id=project, kind="findings")
    still_listed_id, still_listed_file = _listed(
        db_uri=db_uri, project_id=project, folder=folder, path="notes/open.md", body=b"# Open\n",
    )
    edited_file, untouched_file = (folder / _row(db_uri=db_uri, page_id=page).path for page in (edited_id, untouched_id))
    for page_id in (listed_id, edited_id, untouched_id):
        assert library_api.delete(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}", headers=_window()).status_code == 204
    edit = b"# source\n\nThe person's own words, written while the page was archived.\n"
    _edit(file=edited_file, body=edit)

    pages = _archived_list(library_api=library_api, project_id=project)
    says = {page_id: pages[page_id]["delete_keeps_file"] for page_id in (listed_id, edited_id, untouched_id)}
    assert says == {listed_id: True, edited_id: True, untouched_id: False}
    assert pages[still_listed_id]["delete_keeps_file"] is False

    for page_id, keep_file in says.items():
        deleted = _route_delete(library_api=library_api, page_id=page_id, keep_file=keep_file)
        assert deleted.status_code == 204, deleted.text

    assert (listed_file.read_bytes(), edited_file.read_bytes()) == (b"# Mine\n", edit)
    assert not untouched_file.exists()
    assert factory_home.rows(sql="SELECT page_id FROM library_pages") == [(still_listed_id,)]
    assert sorted(factory_home.rows(sql="SELECT path FROM library_unlisted_files")) == sorted(
        [(LISTED,), (edited_file.relative_to(folder).as_posix(),)],
    )
    assert list_library_folder(db_uri=db_uri, project_id=UUID(project), owner_user_id=OWNER) == 0
    assert still_listed_file.read_bytes() == b"# Open\n"


@pytest.mark.usefixtures("handoff_held")
def test_a_delete_whose_dialog_said_the_file_goes_refuses_when_the_person_changed_the_file_since(
    factory_home, factory_work_item_project, tmp_path, library_api,
):
    """The list said the file goes, since it held its page's version, and the person edited it before they
    confirmed the dialog. The delete keeps the edit and refuses with ``page_file_kept``: the page stays archived
    with every version, the file holds the edit, no hidden file or marker is left, and the list now says the file
    stays, so the next Delete keeps it and the page goes."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    assert _archived_list(library_api=library_api, project_id=project)[page_id]["delete_keeps_file"] is False
    edit = b"# source\n\nThe person's edit, saved after the list was read.\n"
    _edit(file=file, body=edit)

    refused = _route_delete(library_api=library_api, page_id=page_id, keep_file=False)

    assert (refused.status_code, refused.json()["detail"]) == (409, {"error": "page_file_kept"})
    assert _row(db_uri=db_uri, page_id=page_id).trashed_at is not None
    assert _versions(home=factory_home, page_id=page_id) == [(1, "user")]
    assert _left_in(file.parent) == {file.name: edit}
    assert _marker(db_uri=db_uri, page_id=page_id) is None
    assert _archived_list(library_api=library_api, project_id=project)[page_id]["delete_keeps_file"] is True

    assert _route_delete(library_api=library_api, page_id=page_id, keep_file=True).status_code == 204
    assert _left_in(file.parent) == {file.name: edit}
    assert _row(db_uri=db_uri, page_id=page_id) is None


@pytest.mark.usefixtures("handoff_held")
def test_a_delete_whose_dialog_said_the_file_stays_keeps_it_though_it_holds_coworks_bytes(
    factory_home, factory_work_item_project, tmp_path, library_api,
):
    """The list said the file stays, since the person had edited it, and the person put Cowork's own bytes back
    before they confirmed the dialog. The delete keeps the file the dialog said stays, and the page goes."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    cowork_bytes = file.read_bytes()
    _edit(file=file, body=b"# source\n\nAn edit the person undoes.\n")
    assert _archived_list(library_api=library_api, project_id=project)[page_id]["delete_keeps_file"] is True
    _edit(file=file, body=cowork_bytes)

    assert _route_delete(library_api=library_api, page_id=page_id, keep_file=True).status_code == 204

    assert _left_in(file.parent) == {file.name: cowork_bytes}
    assert _row(db_uri=db_uri, page_id=page_id) is None


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize("held", ["coworks-bytes", "persons-edit"])
@pytest.mark.parametrize("away", ["folder-moved", "drive-away"])
def test_a_delete_while_the_projects_own_folder_is_away_says_the_file_stays_and_keeps_it(
    factory_home, factory_work_item_project, tmp_path, library_api, held, away,
):
    """Cowork never makes a project's own Library folder, so while it is away, after the person moved it or with the
    drive that holds it, the delete can't reach the file of a page Cowork made there, whatever the file holds. The
    list says the file stays. A delete that says it goes refuses with ``page_file_kept`` and leaves the page archived
    with every version and no marker. A delete that says it stays deletes the page and records the file's path, and
    once the folder is back the file is there byte for byte and no listing lists it."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    drive = tmp_path / "Drive"
    own = drive / "Team notes"
    own.mkdir(parents=True)
    _set_folder(db_uri=db_uri, project_id=project, folder=own)
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="source")
    file = own / _row(db_uri=db_uri, page_id=page_id).path
    assert library_api.delete(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}", headers=_window()).status_code == 204
    if held == "persons-edit":
        _edit(file=file, body=b"# source\n\nThe person's own notes, in no version.\n")
    body = file.read_bytes()
    gone = drive if away == "drive-away" else own
    moved = gone.with_name(f"{gone.name} (away)")
    gone.rename(moved)

    says = _archived_list(library_api=library_api, project_id=project)[page_id]["delete_keeps_file"]
    refused = _route_delete(library_api=library_api, page_id=page_id, keep_file=False)

    assert says is True
    assert (refused.status_code, refused.json()["detail"]) == (409, {"error": "page_file_kept"})
    assert _row(db_uri=db_uri, page_id=page_id).trashed_at is not None
    assert _versions(home=factory_home, page_id=page_id) == [(1, "user")]
    assert _marker(db_uri=db_uri, page_id=page_id) is None

    deleted = _route_delete(library_api=library_api, page_id=page_id, keep_file=True)

    assert deleted.status_code == 204, deleted.text
    assert _row(db_uri=db_uri, page_id=page_id) is None
    assert _versions(home=factory_home, page_id=page_id) == []
    assert factory_home.rows(sql="SELECT path FROM library_unlisted_files") == [(file.relative_to(own).as_posix(),)]
    moved.rename(gone)
    assert _left_in(file.parent) == {file.name: body}
    assert list_library_folder(db_uri=db_uri, project_id=UUID(project), owner_user_id=OWNER) == 0
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages") == [(0,)]


def test_a_list_reads_no_folder_row_no_version_and_no_folder_a_page_at_a_time_for_its_archived_pages(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """Each list read says for every archived page whether its Delete keeps the file, and an archived page stays
    until the person deletes it, so archived pages add up. The list reads the Library folders once and the archived
    pages' stored versions together, and opens each folder that holds their files once, so its queries and its
    folder opens stay the same as archived pages are added; only its reads of their files grow."""
    from sqlalchemy import event
    from sqlalchemy.engine import Engine

    db_uri, project = factory_home.db_uri, factory_work_item_project
    _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    opened = []
    real = library_purge._page_folder

    def counted(*, folder, create):
        opened.append(folder)
        return real(folder=folder, create=create)

    monkeypatch.setattr(library_purge, "_page_folder", counted)

    def a_list_read() -> tuple[int, int]:
        statements = []

        def capture(*_arguments):
            statements.append(_arguments[2])

        opened.clear()
        event.listen(Engine, "before_cursor_execute", capture)
        try:
            pages = library.list_pages(db_uri=db_uri, owner_user_id=OWNER, include_trashed=True)
        finally:
            event.remove(Engine, "before_cursor_execute", capture)
        assert pages and not any(page.delete_keeps_file for page in pages)
        return len(statements), len(opened)

    reads = []
    for count in (2, 12):
        while len(factory_home.rows(sql="SELECT page_id FROM library_pages WHERE trashed_at IS NOT NULL")) < count:
            page_id = _store_page(db_uri=db_uri, project_id=project, kind="findings")
            library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
        reads.append(a_list_read())

    assert reads[0] == reads[1]
    assert reads[1][1] == 1


@pytest.mark.usefixtures("handoff_held")
def test_a_delete_that_says_a_listed_file_goes_refuses_and_changes_nothing(
    factory_home, factory_work_item_project, tmp_path, library_api,
):
    """Cowork never removes a file the listing found, whatever a request says: a Delete that says its file goes
    refuses with ``page_file_kept``, and a body that says nothing about the file answers 422."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path=LISTED, body=b"# Mine\n")
    before = _fingerprint(file=file)
    assert library_api.delete(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}", headers=_window()).status_code == 204

    refused = _route_delete(library_api=library_api, page_id=page_id, keep_file=False)
    unsaid = library_api.post(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/delete", headers=_window())

    assert (refused.status_code, refused.json()["detail"]) == (409, {"error": "page_file_kept"})
    assert unsaid.status_code == 422
    assert _fingerprint(file=file) == before
    assert _row(db_uri=db_uri, page_id=page_id).trashed_at is not None
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_unlisted_files") == [(0,)]


@pytest.mark.usefixtures("handoff_held")
def test_archive_and_restore_of_a_listed_page_leave_its_file_and_a_listing_between_them_lists_nothing(
    factory_home, factory_work_item_project, tmp_path, library_api,
):
    """Archive and Restore never touch a file the listing found. While its page is archived, the page keeps the
    file's key, so Look for new files lists the file no second time. An edit the person makes meanwhile is theirs:
    after Restore, the page's next read keeps it as an outside version, and the file stays as the person left it."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path=LISTED, body=b"# Mine\n")
    before = _fingerprint(file=file)

    assert library_api.delete(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}", headers=_window()).status_code == 204
    assert _fingerprint(file=file) == before
    assert list_library_folder(db_uri=db_uri, project_id=UUID(project), owner_user_id=OWNER) == 0
    edit = b"# Mine\n\nAn edit while the page was archived.\n"
    _edit(file=file, body=edit)
    edited = _fingerprint(file=file)
    restored = library_api.post(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/restore", headers=_window())
    assert restored.status_code == 204, restored.text
    opened = library_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}", headers=_window())

    assert opened.status_code == 200, opened.text
    assert opened.json()["body_markdown"] == edit.decode()
    assert _versions(home=factory_home, page_id=page_id) == [(1, "external"), (2, "external")]
    assert _fingerprint(file=file) == edited
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages") == [(1,)]


def test_the_delete_keeps_a_listed_file_byte_for_byte_and_no_later_listing_lists_it_again(
    factory_home, factory_work_item_project, tmp_path,
):
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path=LISTED, body=b"# Committed\n")
    # A crashed save through Cowork leaves its temporary copy beside the file.
    leftover = file.with_name(f"{paths._staged_copy_prefix(file.name)}{uuid4().hex[:16]}.tmp")
    leftover.write_bytes(b"# Committed\n")
    before = _fingerprint(file=file)
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)

    assert _delete_archived(db_uri=db_uri) == 1

    assert _fingerprint(file=file) == before
    assert not leftover.exists()
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages") == [(0,)]
    assert factory_home.rows(sql="SELECT project_id, path_key, path FROM library_unlisted_files") == [
        (project, path_key(path=LISTED), LISTED),
    ]
    assert list_library_folder(db_uri=db_uri, project_id=UUID(project), owner_user_id=OWNER) == 0
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages") == [(0,)]
    assert _fingerprint(file=file) == before


@POSIX_ONLY
@pytest.mark.parametrize("broken", ["link", "unreadable"])
def test_the_delete_of_a_listed_page_whose_folder_it_cant_read_still_deletes_it_and_keeps_the_file(
    factory_home, factory_work_item_project, tmp_path, caplog, broken,
):
    """A listed page's delete removes nothing of the user's, so a folder it
    can't open, now behind a link or one the sidecar may not read, holds no
    temporary copy it can reach. A page Cowork made in such a folder still
    waits for the next delete, since its file is Cowork's to remove."""
    if broken == "unreadable" and os.geteuid() == 0:
        pytest.skip("permission bits stop only a sidecar that doesn't run as root")
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    listed_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path="reports/a.md", body=b"# A\n")
    made_id = _store_page(db_uri=db_uri, project_id=project, kind="source")
    made_file = folder / _row(db_uri=db_uri, page_id=made_id).path
    for page_id in (listed_id, made_id):
        library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    broken_folders = [file.parent, made_file.parent]
    if broken == "link":
        # The user moves each folder aside and leaves a link in its place.
        for index, broken_folder in enumerate(broken_folders):
            moved = broken_folder.rename(tmp_path / f"moved {index}")
            broken_folder.symlink_to(moved)
        kept = tmp_path / "moved 0" / "a.md"
    else:
        for broken_folder in broken_folders:
            broken_folder.chmod(0o000)
        kept = file
    try:
        with caplog.at_level(logging.WARNING, logger=library_purge.__name__):
            deleted = _delete_archived(db_uri=db_uri)
    finally:
        if broken == "unreadable":
            for broken_folder in broken_folders:
                broken_folder.chmod(0o755)

    assert deleted == 1
    assert factory_home.rows(sql="SELECT page_id FROM library_pages") == [(made_id,)]
    assert factory_home.rows(sql="SELECT path FROM library_unlisted_files") == [("reports/a.md",)]
    assert kept.read_bytes() == b"# A\n"
    assert [
        (record.event, record.page_id) for record in caplog.records
        if record.name == library_purge.__name__ and record.event == "factory_library_delete_copies_unreachable"
    ] == [("factory_library_delete_copies_unreachable", listed_id)]


def test_the_delete_of_a_page_cowork_made_in_the_folder_removes_its_file(
    factory_home, factory_work_item_project, tmp_path,
):
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="source")
    file = folder / _row(db_uri=db_uri, page_id=page_id).path
    assert file.read_bytes() == b"# source\n"
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)

    assert _delete_archived(db_uri=db_uri) == 1

    assert not file.exists()
    assert file.parent.is_dir()
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_unlisted_files") == [(0,)]


@pytest.mark.parametrize("change", [
    "editor", "after-the-delete-scans-its-folder", pytest.param("link", marks=POSIX_ONLY), "folder",
])
def test_the_delete_keeps_what_the_person_put_at_a_page_cowork_made_in_the_folder_while_it_sat_archived(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, change,
):
    """Nothing watches a page archived, so an edit made in the folder meanwhile, by an editor, a git pull or
    a sync, is in no version. The delete reads the file right before its unlink, so an edit that lands after the
    delete scanned the folder for a crashed publish's copies stays too, and so does a link or a folder the person
    put at the page's path. The page and its versions go, the copy goes, and the path is recorded as a deleted
    listed page's is, so no later listing lists it."""
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="source")
    path = _row(db_uri=db_uri, page_id=page_id).path
    file = folder / path
    leftover = file.with_name(f"{paths._staged_copy_prefix(file.name)}{uuid4().hex[:16]}.tmp")
    leftover.write_bytes(b"# source\n")
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    words = b"# source\n\nTwo weeks of the person's own notes, written in their editor.\n"
    outside = tmp_path / "theirs.md"
    if change == "editor":
        _edit(file=file, body=words)
    elif change == "after-the-delete-scans-its-folder":
        scan = library_purge.dir_scandir

        def edited_after_the_scan(pinned):
            entries = scan(pinned)
            _edit(file=file, body=words)
            return entries

        monkeypatch.setattr(library_purge, "dir_scandir", edited_after_the_scan)
    elif change == "link":
        outside.write_bytes(words)
        file.unlink()
        file.symlink_to(outside)
    else:
        file.unlink()
        file.mkdir()
        (file / "inside.md").write_bytes(words)
    assert library.page_watch_targets(db_uri=db_uri).pages == {}

    assert _delete_archived(db_uri=db_uri) == 1

    if change == "link":
        assert file.is_symlink() and outside.read_bytes() == words
    elif change == "folder":
        assert (file / "inside.md").read_bytes() == words
    else:
        assert file.read_bytes() == words
    assert not leftover.exists()
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages") == [(0,)]
    assert factory_home.rows(sql="SELECT COUNT(*) FROM page_versions WHERE page_id = ?", parameters=(page_id,)) == [
        (0,),
    ]
    assert factory_home.rows(sql="SELECT project_id, path_key, path FROM library_unlisted_files") == [
        (project, path_key(path=path), path),
    ]
    list_library_folder(db_uri=db_uri, project_id=UUID(project), owner_user_id=OWNER)
    # Only the person's own file inside the folder they made at the page's path lists.
    assert factory_home.rows(sql="SELECT path FROM library_pages") == (
        [(f"{path}/inside.md",)] if change == "folder" else []
    )


def _archived_page_in_own_folder(*, db_uri: str, project_id: str, tmp_path: Path) -> tuple[str, Path]:
    """A page Cowork made in the project's own Library folder, archived, and its file."""
    folder = _own_folder(db_uri=db_uri, project_id=project_id, tmp_path=tmp_path)
    page_id = _store_page(db_uri=db_uri, project_id=project_id, kind="source")
    file = folder / _row(db_uri=db_uri, page_id=page_id).path
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    return page_id, file


def _left_in(folder: Path) -> dict[str, bytes]:
    return {entry.name: entry.read_bytes() for entry in sorted(folder.iterdir()) if entry.is_file()}


@pytest.mark.parametrize("when", ["after-the-scan", "after-the-move"])
def test_a_folder_renamed_during_the_delete_keeps_the_persons_edit_in_the_renamed_folder(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, when,
):
    """The delete acts on the folder it pinned, so a rename of that folder in Finder or by a sync, whenever it lands,
    moves the person's edit with it, and the check reads the very file the unlink would remove. The edit is in no
    version, so it stays in the renamed folder under its own name."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nTwo weeks of the person's own notes, written in their editor.\n"
    _edit(file=file, body=words)
    renamed = file.parent.with_name("sources-renamed")
    hooked = "dir_scandir" if when == "after-the-scan" else "_holds_a_stored_version"
    original = getattr(library_purge, hooked)

    def renamed_meanwhile(*args, **kwargs):
        if file.parent.exists():
            file.parent.rename(renamed)
        return original(*args, **kwargs)

    monkeypatch.setattr(library_purge, hooked, renamed_meanwhile)

    assert _delete_archived(db_uri=db_uri) == 1

    assert _left_in(renamed) == {file.name: words}
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages WHERE page_id = ?", parameters=(page_id,)) == [
        (0,),
    ]


def test_an_editor_save_that_moves_the_old_file_aside_first_keeps_its_new_file(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """An editor that saves by moving the old file aside and writing the new one, as vim's backup does, can leave
    the name empty while the delete looks. A missing file unlinks nothing, so the new file that lands before the
    delete's first unlink, here of a crashed publish's copy, stays."""
    db_uri = factory_home.db_uri
    _, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    copy = file.with_name(f"{paths._staged_copy_prefix(file.name)}{uuid4().hex[:16]}.tmp")
    copy.write_bytes(b"# source\n")
    words = b"# source\n\nThe person's new words, saved just now.\n"
    scan, unlink = library_purge.dir_scandir, library_purge.dir_unlink

    def moved_aside_after_the_scan(pinned):
        entries = scan(pinned)
        file.rename(file.with_name(f"{file.name}~"))
        return entries

    saved = []

    def saved_before_the_first_unlink(pinned, name):
        if not saved:
            saved.append(name)
            file.write_bytes(words)
        unlink(pinned, name)

    monkeypatch.setattr(library_purge, "dir_scandir", moved_aside_after_the_scan)
    monkeypatch.setattr(library_purge, "dir_unlink", saved_before_the_first_unlink)

    assert _delete_archived(db_uri=db_uri) == 1

    assert _left_in(file.parent) == {file.name: words, f"{file.name}~": b"# source\n"}


@pytest.mark.parametrize("lands", ["before-the-move", "before-the-unlink"])
def test_an_editor_save_during_the_delete_stays_and_only_coworks_own_bytes_go(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, lands,
):
    """An editor's save that renames its new file over the page's file before the delete moves the name aside is the
    file the delete moves and checks: it holds no version, so it goes back. One that lands after the move, as late
    as right before the unlink, writes a new file at the name, which the delete never touches, while the moved
    file, Cowork's own bytes, goes."""
    db_uri = factory_home.db_uri
    _, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's new words, saved just now.\n"
    hooked = "dir_rename" if lands == "before-the-move" else "dir_unlink"
    original = getattr(library_purge, hooked)

    saved = []

    def saved_meanwhile(*args, **kwargs):
        if not saved:
            saved.append(args)
            _edit(file=file, body=words)
        return original(*args, **kwargs)

    monkeypatch.setattr(library_purge, hooked, saved_meanwhile)

    assert _delete_archived(db_uri=db_uri) == 1

    assert _left_in(file.parent) == {file.name: words}


@pytest.mark.parametrize("publish", ["exclusive", "copy"])
def test_the_persons_edit_the_delete_moved_aside_takes_a_name_beside_a_file_that_took_its_name_meanwhile(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog, publish,
):
    """The person edits the file after the window's list was read, so the Delete dialog said the file goes. A file
    that lands at the page's name while the delete checks the edit it moved aside keeps the name, and the edit goes
    back beside it under a visible name, never over it, with a warning whose JSON log line names the kept file. The
    delete then keeps a file the dialog said goes, so it refuses with ``page_file_kept``: the page stays archived,
    and the marker its first write recorded clears, since its move was undone. A volume with no hard link and no
    exclusive rename, such as exFAT and FAT32 on macOS, gets the edit back by a copy to a file created only where no
    name is."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(
        db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path,
    )
    edited = b"# source\n\nThe person's edit from last week.\n"
    landed = b"# source\n\nA sync's copy that landed during the delete.\n"
    _edit(file=file, body=edited)
    check = library_purge._holds_a_stored_version

    def landed_meanwhile(**arguments):
        file.write_bytes(landed)
        return check(**arguments)

    monkeypatch.setattr(library_purge, "_holds_a_stored_version", landed_meanwhile)
    if publish == "copy":
        def no_exclusive_publish(**_arguments):
            raise OSError(errno.ENOTSUP, "no hard link or exclusive rename on this volume")

        monkeypatch.setattr(library_purge, "dir_publish_exclusively", no_exclusive_publish)

    with caplog.at_level(logging.WARNING, logger=library_purge.__name__):
        assert _delete_refusal(db_uri=db_uri, page_id=page_id, keep_file=False) == "page_file_kept"

    left = _left_in(file.parent)
    beside = [name for name in left if name != file.name]
    assert len(beside) == 1 and beside[0].startswith(f"{file.stem} (kept ") and beside[0].endswith(".md")
    assert (left[file.name], left[beside[0]]) == (landed, edited)
    assert [_logged(record) for record in caplog.records if record.name == library_purge.__name__] == [
        {"event": "factory_library_delete_kept_beside", "page_id": page_id, "kept_file": str(file.parent / beside[0])},
    ]
    assert _row(db_uri=db_uri, page_id=page_id).trashed_at is not None
    assert _marker(db_uri=db_uri, page_id=page_id) is None


#: The hidden name the delete gives a page's file while it checks it.
SET_ASIDE = re.compile(r"\.cowork-purge-[0-9a-f]{12}-[0-9a-f]{16}\.purge")


def _logged(record: logging.LogRecord) -> dict[str, object]:
    """A delete warning's event, page and file, as the sidecar's JSON log line keeps them (``make_formatter``)."""
    line = json.loads(make_formatter().format(record))
    return {field: line[field] for field in ("event", "page_id", "kept_file", "set_aside_file") if field in line}


def _marker(*, db_uri: str, page_id: str) -> tuple[str, str] | None:
    """What the page's marker records, its Library folder and the hidden file's path there, or None."""
    row = _row(db_uri=db_uri, page_id=page_id)
    return None if row is None or row.set_aside_root is None else (row.set_aside_root, row.set_aside_path)


def _marker_of(*, own: Path, aside: str, folder: str = "source") -> tuple[str, str]:
    """The marker a delete writes for a file it moves to ``aside`` in ``folder`` of the Library folder ``own``."""
    return str(own), f"{folder}/{aside}"


def _hidden_below(root: Path) -> dict[str, bytes]:
    """Every file under a delete's hidden name below ``root``, by its path there."""
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*")) if SET_ASIDE.fullmatch(path.name) and path.is_file()
    }


def _delete_refusal(*, db_uri: str, page_id: str, keep_file: bool | None = None) -> str | None:
    """The code the window's Delete of ``page_id`` answers (``library.delete_archived``), or None when the page went.
    It sends ``keep_file``, by default what the page's dialog says about its file (``_keeps_file``)."""
    if keep_file is None:
        keep_file = _keeps_file(db_uri=db_uri, page_id=page_id)
    try:
        library.delete_archived(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, keep_file=keep_file)
    except library.LibraryError as error:
        return error.code
    return None


def _crash_after_the_move(*, home, page_id: str, file: Path, monkeypatch) -> str:
    """A delete of the page alone that stops right after it moved the page's file aside, as a crash does: the file
    sits under the delete's hidden name, alone in its folder, and the page stays archived. The delete's dialog said
    the file goes, as when the person edited it after the window's list was read. Returns the hidden name."""

    class Crash(Exception):
        pass

    def crash(**_arguments):
        raise Crash

    with monkeypatch.context() as patch:
        patch.setattr(library_purge, "_settle_set_aside", crash)
        with pytest.raises(Crash):
            library.delete_archived(db_uri=home.db_uri, owner_user_id=OWNER, page_id=page_id, keep_file=False)
    left = _files_in(file.parent)
    assert len(left) == 1 and SET_ASIDE.fullmatch(next(iter(left)))
    assert home.rows(sql="SELECT COUNT(*) FROM library_pages WHERE page_id = ? AND trashed_at IS NOT NULL",
                     parameters=(page_id,)) == [(1,)]
    return next(iter(left))


@pytest.mark.parametrize("held", ["edit", "version"])
def test_the_next_delete_settles_a_file_a_crashed_delete_left_aside(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, held,
):
    """A crash after the delete moved the page's file aside leaves it under a hidden name in the folder, and the page
    stays archived. The next delete puts the person's edit back at its name, where it stays, or removes the file
    when it holds one of the page's versions."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(
        db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path,
    )
    words = b"# source\n\nThe person's own notes.\n"
    if held == "edit":
        _edit(file=file, body=words)

    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    assert _left_in(file.parent) == {aside: words if held == "edit" else b"# source\n"}
    assert _marker(db_uri=db_uri, page_id=page_id) == _marker_of(own=file.parent.parent, aside=aside)

    assert _delete_archived(db_uri=db_uri) == 1

    assert _left_in(file.parent) == ({file.name: words} if held == "edit" else {})
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_unlisted_files") == [(1 if held == "edit" else 0,)]


def _trash_by_action(*, db_uri: str, project_id: str, page_id: str) -> UUID:
    """Move the page to Archived as the window's selection does, so its toast's Undo can take it out again."""
    request = LibraryActionRequest(
        request_id=uuid4(), project_id=project_id, action="trash",
        pages=[LibraryActionPage(page_id=page_id, head_version=1)],
    )
    library_actions.apply_action(db_uri=db_uri, owner=OWNER, request=request)
    return request.request_id


@pytest.mark.parametrize("held", ["edit", "version"])
@pytest.mark.parametrize("restore", ["restore", "undo"])
def test_a_restore_after_a_crashed_delete_gives_the_page_its_file_back(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, held, restore,
):
    """A crash after the delete moved the page's file aside, then a Restore of the page, or an Undo of its move to
    Archived, before the next delete: the file gets its name back first, so the page reads the person's edit, kept
    as an external version, or its own head, and nothing stays under the delete's hidden name."""
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    if restore == "undo":
        folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
        page_id = _store_page(db_uri=db_uri, project_id=project, kind="source")
        file = folder / _row(db_uri=db_uri, page_id=page_id).path
        action = _trash_by_action(db_uri=db_uri, project_id=project, page_id=page_id)
    else:
        page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes.\n"
    if held == "edit":
        _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)

    if restore == "undo":
        library_actions.undo_action(db_uri=db_uri, owner=OWNER, project=project, action_id=action)
    else:
        library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)

    body = words if held == "edit" else b"# source\n"
    assert _left_in(file.parent) == {file.name: body}
    page = library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    assert (page.file_state, page.body_markdown) == ("ok", body.decode())
    assert _versions(home=factory_home, page_id=page_id) == (
        [(1, "user"), (2, "external")] if held == "edit" else [(1, "user")]
    )


@pytest.mark.parametrize("held", ["edit", "version"])
def test_the_sidecars_start_gives_back_a_file_a_crashed_delete_left_aside(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, held,
):
    """The start's recovery puts the file a crashed delete left aside back at its name before it publishes pending
    writes, so a Restore before the next delete finds the page's file, and the next delete settles it as any delete
    does."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes.\n"
    if held == "edit":
        _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)

    library.recover_pending_pages(db_uri=db_uri)

    body = words if held == "edit" else b"# source\n"
    assert _left_in(file.parent) == {file.name: body}
    assert _row(db_uri=db_uri, page_id=page_id).trashed_at is not None
    library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    page = library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    assert (page.file_state, page.body_markdown) == ("ok", body.decode())


@pytest.mark.parametrize("held", ["edit", "version"])
def test_a_restore_settles_a_file_left_aside_as_the_delete_does_when_another_file_took_its_name(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog, held,
):
    """A sync's copy lands at the page's name while the file sits aside. The file that took the name stays, the
    person's edit goes back beside it under a kept name, and Cowork's own bytes go, since a version holds them."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes.\n"
    if held == "edit":
        _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    landed = b"# source\n\nA sync's copy that landed while the file sat aside.\n"
    file.write_bytes(landed)

    with caplog.at_level(logging.WARNING, logger=library_purge.__name__):
        library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)

    left = _left_in(file.parent)
    beside = [name for name in left if name != file.name]
    if held == "edit":
        assert len(beside) == 1 and beside[0].startswith(f"{file.stem} (kept ") and beside[0].endswith(".md")
        assert (left[file.name], left[beside[0]]) == (landed, words)
        assert [record.event for record in caplog.records if record.name == library_purge.__name__] == [
            "factory_library_delete_kept_beside",
        ]
    else:
        assert left == {file.name: landed}
    assert library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id).body_markdown == landed.decode()


def test_a_file_a_restore_could_not_give_back_gets_its_name_back_at_the_next_start(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog,
):
    """A file error while a Restore gives back a file left aside is logged, and the page still leaves Archived,
    reading its file as missing. The sidecar's next start gives the file back."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes.\n"
    _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)

    def unreadable(**_arguments):
        raise OSError(errno.EIO, "Input/output error")

    with monkeypatch.context() as patch, caplog.at_level(logging.WARNING, logger=library.__name__):
        patch.setattr(library_purge, "_return_set_aside", unreadable)
        library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    assert [(record.event, record.page_id) for record in caplog.records if record.name == library.__name__] == [
        ("factory_library_restore_set_aside", page_id),
    ]
    assert library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id).file_state == "missing"

    library.recover_pending_pages(db_uri=db_uri)

    assert _left_in(file.parent) == {file.name: words}
    page = library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    assert (page.file_state, page.body_markdown) == ("ok", words.decode())


def test_a_delete_that_cant_put_a_file_back_leaves_the_page_archived(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog,
):
    """The person edits the file after the window's list was read, so the Delete dialog said the file goes. When
    files took both the page's name and the kept name while the delete checked the edit, the edit stays under the
    delete's hidden name, with a warning whose JSON log line names the hidden file, the delete answers
    ``page_file_unwritable``, and the page stays archived, so its row still finds the file: the sidecar's next start
    puts it back beside them."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    edited = b"# source\n\nThe person's edit from last week.\n"
    landed = b"# source\n\nA sync's copy that landed during the delete.\n"
    taken = file.with_name(f"{file.stem} (kept 000000).md")
    _edit(file=file, body=edited)
    check = library_purge._holds_a_stored_version

    def landed_meanwhile(**arguments):
        file.write_bytes(landed)
        taken.write_bytes(b"Another file under the kept name.\n")
        return check(**arguments)

    with monkeypatch.context() as patch, caplog.at_level(logging.WARNING, logger=library_purge.__name__):
        patch.setattr(library_purge, "_holds_a_stored_version", landed_meanwhile)
        patch.setattr(library_purge, "_kept_name", lambda name: taken.name)
        assert _delete_refusal(db_uri=db_uri, page_id=page_id, keep_file=False) == "page_file_unwritable"

    assert _row(db_uri=db_uri, page_id=page_id).trashed_at is not None
    left = _left_in(file.parent)
    aside = [name for name in left if SET_ASIDE.fullmatch(name)]
    assert len(aside) == 1 and left[aside[0]] == edited
    assert {
        "event": "factory_library_delete_set_aside", "page_id": page_id, "set_aside_file": str(file.parent / aside[0]),
    } in [_logged(record) for record in caplog.records if record.name == library_purge.__name__]
    assert _marker(db_uri=db_uri, page_id=page_id) == _marker_of(own=file.parent.parent, aside=aside[0])

    library.recover_pending_pages(db_uri=db_uri)

    left = _left_in(file.parent)
    beside = [name for name in left if name not in (file.name, taken.name)]
    assert len(beside) == 1 and beside[0].startswith(f"{file.stem} (kept ")
    assert (left[file.name], left[taken.name], left[beside[0]]) == (
        landed, b"Another file under the kept name.\n", edited,
    )


def _warnings(*, caplog, logger_name: str) -> list[tuple[str, str, str]]:
    return [
        (record.event, record.page_id, record.reason) for record in caplog.records
        if record.name == logger_name and record.levelno == logging.WARNING
    ]


def test_a_page_whose_file_sits_aside_in_a_library_folder_that_is_away_stays_archived_until_it_is_back(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog,
):
    """A crash after the delete moved the person's edit aside, then the drive with the project's own Library folder
    goes away before the next start. The page's marker still records the hidden file, and the folder it records is
    away, so neither the start nor the delete reads the missing folder as "nothing of the page is left": each logs a
    warning that names the folder and the hidden file, and the page stays archived with its marker while the
    folder is away. Once the folder is back under its name, the next delete puts the edit back at the page's name,
    keeps it there as the person's file, and only then deletes the page."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    original = tmp_path / "Team notes"
    moved = original.with_name("Team notes (drive away)")
    original.rename(moved)

    with caplog.at_level(logging.WARNING):
        library.recover_pending_pages(db_uri=db_uri)
        refusals = [_delete_refusal(db_uri=db_uri, page_id=page_id) for _ in range(2)]

    assert refusals == ["page_file_unwritable"] * 2
    assert _left_in(moved / file.parent.name) == {aside: words}
    assert _warnings(caplog=caplog, logger_name=library.__name__) == [
        ("factory_library_start_set_aside", page_id, "ENOENT"),
    ]
    assert [
        (record.event, record.library_folder, record.set_aside_file, record.reason) for record in caplog.records
        if record.name == library_purge.__name__
    ] == [("factory_library_set_aside_unreachable", str(original), str(file.parent / aside), "ENOENT")] * 3
    row = _row(db_uri=db_uri, page_id=page_id)
    assert row.trashed_at is not None
    assert _marker(db_uri=db_uri, page_id=page_id) == _marker_of(own=original, aside=aside)

    moved.rename(original)
    assert _delete_archived(db_uri=db_uri) == 1

    assert _left_in(file.parent) == {file.name: words}
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages WHERE page_id = ?", parameters=(page_id,)) == [
        (0,),
    ]
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_unlisted_files") == [(1,)]


def test_a_drive_unplugged_during_the_delete_leaves_the_page_and_its_marker_until_the_drive_is_back(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """No crash: the drive goes away right after the move, so the check and the put-back both fail with EIO, and the
    page stays archived with its marker naming the hidden file. The next delete runs while the drive is still away
    and leaves the page again. Once the drive is back, the sidecar's next start gives the edit back at its name and
    clears the marker, and the delete after it keeps the edit as the person's file."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    own = tmp_path / "Team notes"
    away = own.with_name("Team notes (drive away)")

    def yanked(**_arguments):
        raise OSError(errno.EIO, "Input/output error")

    with monkeypatch.context() as patch:
        patch.setattr(library_purge, "_holds_a_stored_version", yanked)
        patch.setattr(library_purge, "_publish_set_aside", yanked)
        assert _delete_archived(db_uri=db_uri) == 0
    [aside] = _left_in(file.parent)
    assert SET_ASIDE.fullmatch(aside) and _left_in(file.parent)[aside] == words
    own.rename(away)

    assert _delete_archived(db_uri=db_uri) == 0
    assert _marker(db_uri=db_uri, page_id=page_id) == _marker_of(own=own, aside=aside)

    away.rename(own)
    library.recover_pending_pages(db_uri=db_uri)

    assert _left_in(file.parent) == {file.name: words}
    assert _row(db_uri=db_uri, page_id=page_id).trashed_at is not None
    assert _marker(db_uri=db_uri, page_id=page_id) is None
    assert _delete_archived(db_uri=db_uri) == 1
    assert _left_in(file.parent) == {file.name: words}
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_unlisted_files") == [(1,)]


@pytest.mark.parametrize("next_run", ["start", "delete"])
def test_a_crash_between_the_deletes_mark_and_its_move_leaves_a_marker_that_clears_and_the_delete_goes_on(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, next_run,
):
    """The delete commits the page's marker in a write of its own and moves the file in the next. A crash between the
    two leaves the marker with no file under its name, and the page's file where it was. The folder is there, the
    name is empty and a walk of the Library folder finds it nowhere, so the move never happened: the sidecar's next
    start clears the marker and leaves the page archived, and the next delete, with or without that start, goes
    on and removes Cowork's own bytes."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)

    class Crash(Exception):
        pass

    def crash(*_arguments):
        raise Crash

    with monkeypatch.context() as patch:
        patch.setattr(library_purge, "dir_rename", crash)
        with pytest.raises(Crash):
            library.delete_archived(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, keep_file=False)
    assert _marker(db_uri=db_uri, page_id=page_id) is not None
    assert _left_in(file.parent) == {file.name: b"# source\n"}

    if next_run == "start":
        library.recover_pending_pages(db_uri=db_uri)
        assert _row(db_uri=db_uri, page_id=page_id).trashed_at is not None
        assert _marker(db_uri=db_uri, page_id=page_id) is None
        assert _left_in(file.parent) == {file.name: b"# source\n"}
    assert _delete_archived(db_uri=db_uri) == 1

    assert _left_in(file.parent) == {}
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages WHERE page_id = ?", parameters=(page_id,)) == [
        (0,),
    ]


def test_the_delete_of_a_page_whose_kind_folder_the_person_deleted_goes_on(
    factory_home, factory_work_item_project, tmp_path,
):
    """A page with no marker whose folder isn't there has nothing left in it to settle, so the delete gives it no
    marker and goes on: a kind folder the person deleted never keeps its pages archived."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    shutil.rmtree(file.parent)

    assert _delete_archived(db_uri=db_uri) == 1

    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages WHERE page_id = ?", parameters=(page_id,)) == [
        (0,),
    ]
    assert not file.parent.exists()


def test_the_start_looks_only_in_the_folder_of_a_page_whose_marker_names_a_file(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """The start reads only the pages that have a marker, gives back only their files, opens only their folders,
    and looks there for exactly the name each marker holds. A page Cowork made in the same project's folder with no
    marker is never looked at, and a file beside it that looks like a delete's hidden name stays as it is."""
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    other_id = _store_page(db_uri=db_uri, project_id=project, kind="answer")
    other = tmp_path / "Team notes" / _row(db_uri=db_uri, page_id=other_id).path
    lookalike = other.with_name(
        f".cowork-purge-{hashlib.sha256(os.fsencode(other.name)).hexdigest()[:12]}-{'0' * 16}.purge",
    )
    lookalike.write_bytes(b"Not a file any delete moved.\n")
    given, opened = [], []
    give_back, page_folder = library_purge.return_set_aside_files_in_transaction, library_purge._page_folder

    def recorded_give_back(*, session, db_uri, page):
        given.append(page.page_id)
        give_back(session=session, db_uri=db_uri, page=page)

    def recorded_folder(*, folder, create):
        opened.append(folder.path())
        return page_folder(folder=folder, create=create)

    monkeypatch.setattr(library_purge, "return_set_aside_files_in_transaction", recorded_give_back)
    monkeypatch.setattr(library_purge, "_page_folder", recorded_folder)

    library.recover_pending_pages(db_uri=db_uri)

    assert (given, opened) == ([page_id], [file.parent])
    assert _left_in(file.parent) == {file.name: words}
    assert _left_in(other.parent) == {other.name: b"# answer\n", lookalike.name: b"Not a file any delete moved.\n"}
    assert _marker(db_uri=db_uri, page_id=page_id) is None


def test_the_start_gives_back_without_removing_the_file_of_a_page_whose_projects_own_folder_no_row_places(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog,
):
    """The marker records the Library folder the delete moved the file in, so the start finds the file there when no
    folder row places the page in that folder any more and the store's Library folder has a folder of the same kind.
    That folder is no longer Cowork's, so the start gives the file back at the page's name even though it holds one
    of the page's versions, unlinks nothing, and clears the marker."""
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    with write_transaction(db_uri=db_uri) as session:
        session.delete(session.get(FactoryProjectLibraryFolder, UUID(project)))
    (factory_home.home / "library" / project / "source").mkdir(parents=True)

    with caplog.at_level(logging.WARNING):
        library.recover_pending_pages(db_uri=db_uri)

    assert [record.event for record in caplog.records if getattr(record, "page_id", None) == page_id] == []
    assert _left_in(file.parent) == {file.name: b"# source\n"}
    assert _marker(db_uri=db_uri, page_id=page_id) is None
    assert _left_in(factory_home.home / "library" / project / "source") == {}


def _downgrade_here(*, db_uri: str) -> tuple[str, ...]:
    """Roll the Library folder back in this process (``LIBRARY_FOLDER_ROLLBACK``), as the alembic command line does,
    and return the heads it reaches."""
    from alembic import command

    from cowork.factory import lineage
    from cowork.factory.connection_rules import migration_engine

    engine = migration_engine(db_uri=db_uri)
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, LIBRARY_FOLDER_ROLLBACK)
            return lineage.factory_heads(connection=connection)
    finally:
        engine.dispose()


@pytest.mark.parametrize("case", ["name", "kept", "kept-same-size", "copy", "renamed", "twin"])
def test_the_downgrade_gives_back_a_file_a_delete_left_aside_before_any_start_of_this_build(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, case,
):
    """A crash after the delete moved the person's edit aside, then a downgrade to the preceding build before any
    start of this one gives the file back. The preceding build knows no hidden name, so the downgrade puts the file
    back at the page's name, or beside a file that took the name under a kept name, and a volume with no hard link
    gets it by a copy to a file created only where no name is. In a kind folder the person renamed, a walk of the
    Library folder finds the file and gives it back there. When a crash between a give-back's hard link and its
    unlink left the page's name on the very file, only the hidden name goes, and a file of the very same size with
    other bytes at the page's name is never read as the hidden file. Each case ends at the preceding build's head,
    with no marker columns."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    landed = b"# source\n\nA sync's copy that took the name.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    holder = file.parent
    if case == "kept":
        file.write_bytes(landed)
    elif case == "kept-same-size":
        landed = words.replace(b"own", b"OWN")
        file.write_bytes(landed)
    elif case == "copy":
        def no_hard_link(*_arguments, **_keywords):
            raise OSError(errno.ENOTSUP, "Operation not supported")

        monkeypatch.setattr(os, "link", no_hard_link)
    elif case == "renamed":
        holder = file.parent.with_name("Sources")
        file.parent.rename(holder)
    elif case == "twin":
        os.link(file.parent / aside, file)

    heads = _downgrade_here(db_uri=db_uri)

    left = _left_in(holder)
    assert aside not in left
    assert os.stat(holder / file.name).st_nlink == 1
    if case.startswith("kept"):
        beside = [name for name in left if name != file.name]
        assert len(beside) == 1 and beside[0].startswith(f"{file.stem} (kept ") and beside[0].endswith(".md")
        assert (left[file.name], left[beside[0]]) == (landed, words)
    else:
        assert left == {file.name: words}
    assert heads == (LIBRARY_FOLDER_ROLLBACK_HEAD,)
    columns = [row[1] for row in factory_home.rows(sql="PRAGMA table_info(library_pages)")]
    assert not {"set_aside_root", "set_aside_path"} & set(columns)


def test_a_kind_folder_renamed_and_kept_gets_the_edit_back_in_it_at_the_next_start_and_the_page_is_deleted(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """A crash after the delete moved the person's edit aside, then the person renames the page's kind folder and
    keeps the new name. The marker records the hidden file's path in the project's own Library folder, so the next
    start finds no file there, walks the Library folder for the hidden name, and gives the edit back at the page's
    name in the renamed folder, where it stays the person's file. The marker clears, and the next delete reads the
    page's missing kind folder as nothing of the page left and deletes it."""
    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    assert _marker(db_uri=db_uri, page_id=page_id) == _marker_of(own=own, aside=aside)
    renamed = file.parent.with_name("Sources")
    file.parent.rename(renamed)

    library.recover_pending_pages(db_uri=db_uri)

    assert _left_in(renamed) == {file.name: words}
    assert _marker(db_uri=db_uri, page_id=page_id) is None
    assert _row(db_uri=db_uri, page_id=page_id).trashed_at is not None

    assert _delete_archived(db_uri=db_uri) == 1

    assert _left_in(renamed) == {file.name: words}
    assert not file.parent.exists()
    assert _hidden_below(own) == {}
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages WHERE page_id = ?", parameters=(page_id,)) == [
        (0,),
    ]


@pytest.mark.parametrize("remade_by", ["another-page", "restore-file", "save"])
def test_a_kind_folder_cowork_makes_again_under_a_renamed_ones_name_never_strands_the_edit(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, remade_by,
):
    """A crash after the delete moved the person's edit aside, then the person renames the kind folder while the
    sidecar is down. Cowork makes the kind folder again under its old name when it publishes another page of that
    kind, or when the person restores the page and runs Restore file or saves it. Neither the start, the Restore,
    nor the delete after them reads the new folder's missing hidden name as settled: each walk of the Library folder
    finds the edit in the renamed folder, gives it back there at the page's name, and no file stays under a hidden
    name with no row recording it."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    renamed = file.parent.with_name("Old sources")
    file.parent.rename(renamed)

    library.recover_pending_pages(db_uri=db_uri)
    if remade_by == "another-page":
        _store_page(db_uri=db_uri, project_id=project, kind="source")
    else:
        library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
        if remade_by == "restore-file":
            library.restore_page_file(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, confirmed=False)
        else:
            _save(db_uri=db_uri, page_id=page_id, base_version=1, markdown="# source\n\nTyped in Cowork.\n")
    assert file.parent.is_dir()
    library.recover_pending_pages(db_uri=db_uri)
    _delete_archived(db_uri=db_uri)

    assert _hidden_below(own) == {}
    assert _left_in(renamed) == {file.name: words}
    assert _marker(db_uri=db_uri, page_id=page_id) is None


@pytest.mark.parametrize("then", ["save", "archive-again-and-delete"])
def test_a_restore_and_a_save_after_a_kind_folder_rename_leave_no_hidden_file(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, then,
):
    """A crash after the delete moved the person's edit aside, then the person renames the kind folder and keeps the
    new name, restores the page from Archived and saves it from the window, which makes the kind folder again
    under its old name. The Restore's give-back walks the Library folder and gives the edit back in the renamed
    folder, so the save writes a new file in the new folder, and a later trip to Archived and delete settles only
    that file."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    renamed = file.parent.with_name("Sources")
    file.parent.rename(renamed)

    library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    assert _marker(db_uri=db_uri, page_id=page_id) is None
    row = _row(db_uri=db_uri, page_id=page_id)
    _save(db_uri=db_uri, page_id=page_id, base_version=row.head_version, markdown="# source\n\nTyped in the window.\n")
    library.recover_pending_pages(db_uri=db_uri)
    if then == "archive-again-and-delete":
        library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
        assert _delete_archived(db_uri=db_uri) == 1
        assert not file.exists()
    else:
        assert file.read_bytes() == b"# source\n\nTyped in the window.\n"

    assert _hidden_below(own) == {}
    assert _left_in(renamed) == {file.name: words}


@pytest.mark.parametrize("held", ["edit", "version"])
@pytest.mark.parametrize("next_run", ["delete", "start-then-delete"])
def test_a_new_page_of_the_same_kind_after_a_kind_folder_rename_never_strands_the_moved_file(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, next_run, held,
):
    """No action on the page at all: after the person renames the kind folder, an agent's new page of that kind is
    published into a new kind folder under the old name before any start or delete settles the marker, so the page
    lives in the folder its marker names again. That folder lacks the hidden name, so the next start or delete walks
    the Library folder, finds the moved file in the renamed folder, gives it back there as a visible file, even one
    that holds a version of the page, since the renamed folder is the person's, and only then deletes the page."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n" if held == "edit" else b"# source\n"
    if held == "edit":
        _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    renamed = file.parent.with_name("Sources")
    file.parent.rename(renamed)
    other = _store_page(db_uri=db_uri, project_id=project, kind="source")
    assert file.parent.is_dir()

    if next_run == "start-then-delete":
        library.recover_pending_pages(db_uri=db_uri)
        assert _marker(db_uri=db_uri, page_id=page_id) is None
    assert _delete_archived(db_uri=db_uri) == 1

    assert _hidden_below(own) == {}
    assert _left_in(renamed) == {file.name: words}
    assert _left_in(file.parent) == {Path(_row(db_uri=db_uri, page_id=other).path).name: b"# source\n"}


#: Where each row of the walk's test moves the kind folder in the Library folder: a place the Library's own walk
#: leaves out.
LEFT_OUT = {
    "git": ".git",
    "dot-folder-below": "Archive/.old",
    "node_modules": "site/node_modules",
    "worktrees-folder": "_Cowork-Factory",
}


@pytest.mark.parametrize("moved_into", ["link", *LEFT_OUT])
@pytest.mark.parametrize("next_run", ["start-then-delete", "downgrade"])
def test_the_walk_enters_no_link_and_no_folder_the_librarys_own_walk_leaves_out(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, next_run, moved_into,
):
    """A crash after the delete moved the person's edit aside, then the person moves the kind folder out of the
    Library folder and links it back in under another name, or moves it into a folder the Library's own walk
    leaves out: the Library folder's ``.git`` folder, a dot folder further down, ``node_modules``, or the folder
    Factory keeps worktrees in, in another case. The start's walk and the downgrade's leave out the same folders, so
    neither finds the hidden name: the start clears the marker and the Delete then removes the page, or the downgrade
    reaches the preceding build's head, and the file stays where the person put it, under its hidden name, byte for
    byte."""
    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    if moved_into == "link":
        holder = tmp_path / "Elsewhere" / "source"
        holder.parent.mkdir()
        file.parent.rename(holder)
        (own / "Sources").symlink_to(holder, target_is_directory=True)
    else:
        holder = own / LEFT_OUT[moved_into] / "source"
        holder.parent.mkdir(parents=True)
        file.parent.rename(holder)

    if next_run == "downgrade":
        down = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)
        assert down.returncode == 0, down.stdout + down.stderr
        assert _factory_head(home=factory_home) == [(LIBRARY_FOLDER_ROLLBACK_HEAD,)]
    else:
        library.recover_pending_pages(db_uri=db_uri)
        assert _marker(db_uri=db_uri, page_id=page_id) is None
        assert _delete_archived(db_uri=db_uri) == 1
    assert _left_in(holder) == {aside: words}


@pytest.mark.parametrize("next_run", ["start", "downgrade"])
def test_the_start_and_the_downgrade_give_the_file_back_in_the_first_folder_depth_first_in_name_order(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, next_run,
):
    """A crash after the delete moved the person's edit aside, then the person moves the kind folder to
    ``Archive/Sources`` and copies it to ``Notes``, so two folders below the Library folder hold the hidden name,
    two levels down and one level down. The start and the downgrade walk the same way, depth first in name order,
    so each gives the edit back in ``Archive/Sources``, and the copy in ``Notes`` stays under the hidden name where
    the person put it."""
    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    first, copy = own / "Archive" / "Sources", own / "Notes"
    first.parent.mkdir()
    file.parent.rename(first)
    shutil.copytree(first, copy)

    if next_run == "start":
        library.recover_pending_pages(db_uri=db_uri)
        assert _marker(db_uri=db_uri, page_id=page_id) is None
    else:
        down = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)
        assert down.returncode == 0, down.stdout + down.stderr

    assert _left_in(first) == {file.name: words}
    assert _left_in(copy) == {aside: words}


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads a folder it may not read")
@pytest.mark.parametrize("where", ["off-its-path", "kind-folder", "library-folder"])
def test_a_walk_leaves_out_a_folder_it_cant_read_unless_the_folder_is_on_the_markers_path(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog, where,
):
    """A crash after the delete moved the person's edit aside. Off the marker's path, the person moves the kind
    folder into a folder the sidecar may not read: the walk leaves that folder out, as the Library's own walk does,
    so the start finds the hidden name nowhere and clears the marker, the Delete removes the page, and the edit stays
    under its hidden name where the person put it. On the marker's path, the person makes the kind folder itself
    unreadable, or renames the kind folder and makes the Library folder one that can be entered but not listed
    (mode 0333): the start keeps the marker with a warning that names the Library folder and the hidden file's
    recorded path, the delete leaves the page archived, and the downgrade refuses and says to make the folder
    readable. Once the folder can be read, the next start gives the edit back at the page's name."""
    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    locked, holder, mode = {
        "off-its-path": (own / "Locked", own / "Locked" / "source", 0),
        "kind-folder": (file.parent, file.parent, 0),
        "library-folder": (own, own / "Sources", 0o333),
    }[where]
    if where == "off-its-path":
        locked.mkdir()
    if holder != file.parent:
        file.parent.rename(holder)
    locked.chmod(mode)
    try:
        with caplog.at_level(logging.WARNING):
            library.recover_pending_pages(db_uri=db_uri)
            refusal = _delete_refusal(db_uri=db_uri, page_id=page_id)
        refused = None if where == "off-its-path" else _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)
    finally:
        locked.chmod(0o755)

    if where == "off-its-path":
        assert refusal is None
        assert _warned_about(caplog=caplog, page_id=page_id) == []
        assert _row(db_uri=db_uri, page_id=page_id) is None
        assert _left_in(holder) == {aside: words}
        return
    assert refusal == "page_file_unwritable"
    assert [
        (record.event, record.library_folder, record.set_aside_file, record.reason) for record in caplog.records
        if record.name == library_purge.__name__
    ] == [("factory_library_set_aside_unreachable", str(own), str(file.parent / aside), "EACCES")] * 2
    assert _warnings(caplog=caplog, logger_name=library.__name__) == [
        ("factory_library_start_set_aside", page_id, "EACCES"),
    ]
    assert refused.returncode != 0
    assert "EACCES: a folder on its path is there but can't be read or written: make it readable and writable" in (
        refused.stderr
    )
    assert _factory_head(home=factory_home) == [(head,) for head in _factory_heads()]
    assert _marker(db_uri=db_uri, page_id=page_id) == _marker_of(own=own, aside=aside)
    assert _left_in(holder) == {aside: words}

    library.recover_pending_pages(db_uri=db_uri)

    assert _left_in(holder) == {file.name: words}
    assert _marker(db_uri=db_uri, page_id=page_id) is None


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads a folder it may not read")
@pytest.mark.parametrize("mode", [0o333, 0o111], ids=["0333", "0111"])
@pytest.mark.parametrize("next_run", ["start-then-delete", "downgrade"])
def test_the_start_and_the_downgrade_leave_out_a_folder_off_the_markers_path_that_can_be_entered_but_not_listed(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, next_run, mode,
):
    """A crash after the delete moved the person's edit aside, then the person renames the kind folder to ``Sources``
    and makes it a folder that can be entered but not listed (mode 0333 or 0111), off the marker's path. Both walks
    read a folder before they look in it, so the start's walk and the downgrade's leave it out alike: the start
    clears the marker and the Delete then removes the page, or the downgrade reaches the preceding build's head, and
    the edit stays under its hidden name where the person put it."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    holder = file.parent.with_name("Sources")
    file.parent.rename(holder)
    holder.chmod(mode)
    try:
        if next_run == "downgrade":
            down = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)
        else:
            library.recover_pending_pages(db_uri=db_uri)
            marker = _marker(db_uri=db_uri, page_id=page_id)
            deleted = _delete_archived(db_uri=db_uri)
    finally:
        holder.chmod(0o755)

    if next_run == "downgrade":
        assert down.returncode == 0, down.stdout + down.stderr
        assert _factory_head(home=factory_home) == [(LIBRARY_FOLDER_ROLLBACK_HEAD,)]
    else:
        assert marker is None
        assert deleted == 1
        assert _row(db_uri=db_uri, page_id=page_id) is None
    assert _left_in(holder) == {aside: words}


def _warned_about(*, caplog, page_id: str) -> list[str]:
    """The events of each warning logged about the page."""
    return [
        record.event for record in caplog.records
        if record.levelno >= logging.WARNING and getattr(record, "page_id", None) == page_id
    ]


class _Crash(Exception):
    """Stands in for the sidecar's process ending at this point."""


def _crash(**_arguments) -> None:
    raise _Crash


def _mark_with_nothing_aside(*, home, page_id: str, monkeypatch, trigger: str) -> None:
    """One delete that commits the page's marker and leaves no file under its hidden name: another process holds the
    writer when the delete's own write starts (``busy-writer``), so the Delete fails with SQLite's busy error, the
    sidecar ends between the mark and the move (``crash-before-the-move``), or it ends after the delete unlinked the
    file, Cowork's own bytes, and before its write committed (``crash-after-the-unlink``)."""
    db_uri = home.db_uri
    with monkeypatch.context() as patch:
        if trigger == "busy-writer":
            write, writes = library.write_transaction, []

            @contextmanager
            def busy_at_the_deletes_write(*, db_uri: str) -> Iterator:
                writes.append(db_uri)
                other = None
                if len(writes) == 2:
                    other = sqlite3.connect(db_uri.removeprefix("sqlite:///"), timeout=0)
                    other.execute("BEGIN IMMEDIATE")
                try:
                    with write(db_uri=db_uri) as session:
                        yield session
                finally:
                    if other is not None:
                        other.rollback()
                        other.close()

            patch.setattr(library, "write_transaction", busy_at_the_deletes_write)
            with pytest.raises(OperationalError, match="database is locked"):
                library.delete_archived(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, keep_file=False)
        else:
            crashes = "_remove_page_file" if trigger == "crash-before-the-move" else "_sync_folder"
            patch.setattr(library_purge, crashes, _crash)
            with pytest.raises(_Crash):
                library.delete_archived(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, keep_file=False)
    assert _marker(db_uri=db_uri, page_id=page_id) is not None


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads a folder it may not read")
@pytest.mark.parametrize("blocker", [".Trashes", "postgres-data"])
@pytest.mark.parametrize("trigger", ["busy-writer", "crash-before-the-move", "crash-after-the-unlink"])
@pytest.mark.parametrize("next_run", ["start-then-delete", "downgrade"])
def test_a_folder_the_sidecar_may_not_read_beside_the_page_never_keeps_a_marked_page_archived(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog, next_run, trigger, blocker,
):
    """A delete left a page's marker with no file under its hidden name, and the Library folder also holds a folder
    the sidecar may not read, beside the page's kind folder: ``.Trashes`` with the mode Finder gives it at a
    volume's root (01333), or a database's data folder (mode 000). The walk for the hidden name leaves that folder
    out, as the Library's own walk does, so the next start finds the name nowhere and clears the marker, and the
    delete removes the page with Cowork's own bytes; or the downgrade finds nothing to give back and reaches the
    preceding build's head. The folder the sidecar may not read stays as it was."""
    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    blocked = own / blocker
    blocked.mkdir()
    (blocked / "unrelated").write_bytes(b"Not the page's.\n")
    blocked.chmod(0o1333 if blocker == ".Trashes" else 0)
    try:
        _mark_with_nothing_aside(home=factory_home, page_id=page_id, monkeypatch=monkeypatch, trigger=trigger)
        caplog.clear()
        if next_run == "downgrade":
            down = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)
        else:
            with caplog.at_level(logging.WARNING):
                deleted = []
                for _ in range(2):
                    library.recover_pending_pages(db_uri=db_uri)
                    deleted.append(_delete_archived(db_uri=db_uri))
    finally:
        blocked.chmod(0o755)

    if next_run == "downgrade":
        assert down.returncode == 0, down.stdout + down.stderr
        assert _factory_head(home=factory_home) == [(LIBRARY_FOLDER_ROLLBACK_HEAD,)]
        assert file.exists() == (trigger != "crash-after-the-unlink")
    else:
        assert deleted == [1, 0]
        assert _warned_about(caplog=caplog, page_id=page_id) == []
        assert _row(db_uri=db_uri, page_id=page_id) is None
        assert not file.exists()
    assert _hidden_below(own) == {}
    assert _left_in(blocked) == {"unrelated": b"Not the page's.\n"}


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads a folder it may not read")
def test_a_renamed_kind_folders_edit_comes_back_past_a_trashes_folder_the_sidecar_may_not_read(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """A crash after the delete moved the person's edit aside, then the person renames the kind folder, in a Library
    folder that holds ``.Trashes`` as Finder makes it at a volume's root. The walk leaves ``.Trashes`` out, which
    sorts before the renamed folder, so the start gives the edit back at the page's name in the renamed folder, and
    the next Delete removes the page."""
    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    renamed = file.parent.with_name("Sources")
    file.parent.rename(renamed)
    trashes = own / ".Trashes"
    trashes.mkdir()
    trashes.chmod(0o1333)
    try:
        library.recover_pending_pages(db_uri=db_uri)
        assert _marker(db_uri=db_uri, page_id=page_id) is None
        assert _delete_archived(db_uri=db_uri) == 1
    finally:
        trashes.chmod(0o755)

    assert _left_in(renamed) == {file.name: words}
    assert _row(db_uri=db_uri, page_id=page_id) is None


def test_a_second_sidecars_move_under_a_fresh_marker_then_a_kind_folder_rename_never_strands_the_edit(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """Sidecar A's delete commits the page's marker. Before A's delete write, sidecar B on the same store deletes the
    same page: B finds A's marker, so its own mark writes nothing, moves the person's edit under A's hidden name, and
    ends before it settles it. The person then renames the kind folder. A's write finds its own marker unchanged and
    the folder that marker names missing, so it walks the Library folder all the same, gives the edit back at the
    page's name in the renamed folder, and only then deletes the page."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    renamed = file.parent.with_name("Sources")
    write, writes = library.write_transaction, []

    @contextmanager
    def b_runs_between_as_mark_and_as_delete(*, db_uri: str) -> Iterator:
        writes.append(db_uri)
        if len(writes) == 2:
            with monkeypatch.context() as patch:
                patch.setattr(library, "write_transaction", write)
                patch.setattr(library_purge, "_settle_set_aside", _crash)
                with pytest.raises(_Crash):
                    library.delete_archived(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, keep_file=False)
            assert [SET_ASIDE.fullmatch(name) is not None for name in _left_in(file.parent)] == [True]
            file.parent.rename(renamed)
        with write(db_uri=db_uri) as session:
            yield session

    with monkeypatch.context() as patch:
        patch.setattr(library, "write_transaction", b_runs_between_as_mark_and_as_delete)
        assert _delete_refusal(db_uri=db_uri, page_id=page_id, keep_file=False) is None

    assert _left_in(renamed) == {file.name: words}
    assert _row(db_uri=db_uri, page_id=page_id) is None


@pytest.mark.parametrize("then", ["kept-project", "project-deleted"])
def test_a_library_folder_the_person_moved_away_keeps_the_marker_and_the_page_until_it_is_back(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog, then,
):
    """A crash after the delete moved the person's edit aside, then the person moves the whole Library folder
    elsewhere and puts nothing in its place, with the project kept or deleted. A Library folder that isn't there
    reads as a drive that is away, never as a file the person moved: each start and each delete warns with the folder
    and the hidden file's recorded path, and the page stays archived with its marker, its edit under the hidden
    name in the moved folder. Once the folder is back, the next start gives the edit back at the page's name, and
    the Delete removes the page."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    moved = tmp_path / "Archive" / own.name
    moved.parent.mkdir()
    own.rename(moved)
    if then == "project-deleted":
        _delete_project(db_uri=db_uri, project_id=project)

    with caplog.at_level(logging.WARNING):
        deleted = []
        for _ in range(2):
            library.recover_pending_pages(db_uri=db_uri)
            deleted.append(_delete_archived(db_uri=db_uri))

    assert deleted == [0, 0]
    assert [
        (record.event, record.library_folder, record.set_aside_file) for record in caplog.records
        if record.name == library_purge.__name__
    ] == [("factory_library_set_aside_unreachable", str(own), str(file.parent / aside))] * 4
    assert _marker(db_uri=db_uri, page_id=page_id) == _marker_of(own=own, aside=aside)
    assert _left_in(moved / file.parent.name) == {aside: words}

    moved.rename(own)
    library.recover_pending_pages(db_uri=db_uri)
    assert _delete_archived(db_uri=db_uri) == 1

    assert _left_in(file.parent) == {file.name: words}
    assert _row(db_uri=db_uri, page_id=page_id) is None


@pytest.mark.parametrize("held", ["edit", "version"])
@pytest.mark.parametrize("next_run", ["start-then-delete", "delete"])
@pytest.mark.parametrize("gone", ["project", "folder-row"])
def test_a_page_whose_project_went_while_its_file_sits_aside_gives_the_file_back_before_it_goes(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, held, next_run, gone,
):
    """A crash after the delete moved the page's file aside, then the person deletes the project, whose cascade
    takes its Library folder's row, so the page now lives in the store's Library folder. The marker still records
    the project's former Library folder, so the start, or the delete with no start before it, gives the file back
    there at the page's name, as a visible file, never unlinked, since that folder is no longer Cowork's: the
    person's edit and Cowork's own bytes alike. Only then does the delete remove the page."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    body = b"# source\n\nThe person's own notes, in no version.\n" if held == "edit" else b"# source\n"
    if held == "edit":
        _edit(file=file, body=body)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    if gone == "project":
        _delete_project(db_uri=db_uri, project_id=project)
    else:
        with write_transaction(db_uri=db_uri) as session:
            session.delete(session.get(FactoryProjectLibraryFolder, UUID(project)))
    assert factory_home.rows(sql="SELECT COUNT(*) FROM factory_project_library_folders") == [(0,)]

    if next_run == "start-then-delete":
        library.recover_pending_pages(db_uri=db_uri)
        assert _left_in(file.parent) == {file.name: body}
        assert _marker(db_uri=db_uri, page_id=page_id) is None
    assert _delete_archived(db_uri=db_uri) == 1

    assert _left_in(file.parent) == {file.name: body}
    assert _hidden_below(own) == {}
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages WHERE page_id = ?", parameters=(page_id,)) == [
        (0,),
    ]


def test_a_delete_write_that_fails_before_its_move_then_a_deleted_kind_folder_lets_the_page_go(
    factory_home, factory_work_item_project, tmp_path, caplog,
):
    """No crash: the delete's own write fails before its move, as on EACCES or SQLITE_BUSY, so its marker is
    committed and no file moved. The person then deletes the kind folder. The marker's folder isn't there while its
    Library folder is, and a walk finds the hidden name nowhere, so the next delete clears the marker and deletes the
    page, as it does a page with no marker in a deleted kind folder."""
    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    remove = library_purge._remove_page_file

    def refused(**_arguments):
        raise OSError(errno.EACCES, "Permission denied")

    library_purge._remove_page_file = refused
    try:
        assert _delete_archived(db_uri=db_uri) == 0
    finally:
        library_purge._remove_page_file = remove
    assert _marker(db_uri=db_uri, page_id=page_id) is not None
    assert _left_in(file.parent) == {file.name: b"# source\n"}
    shutil.rmtree(file.parent)

    assert _delete_archived(db_uri=db_uri) == 1

    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages WHERE page_id = ?", parameters=(page_id,)) == [
        (0,),
    ]
    assert _hidden_below(own) == {}


@pytest.mark.parametrize("length", ["short", "over-the-read-limit"])
@pytest.mark.parametrize("next_run", ["start", "restore", "delete", "downgrade"])
def test_a_file_of_the_same_size_that_took_the_pages_name_never_reads_as_the_hidden_file(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, next_run, length,
):
    """A crash after the delete moved the person's edit aside, then a file with other bytes of the very same size
    takes the page's name, as a sync's copy can, also an edit over the 2 MiB that a page's file may hold
    (``LIBRARY_MAX_BODY_BYTES``) with a copy whose bytes differ only at its end. Only the very same bytes, compared
    to the end, make a visible name hold the hidden file, so the next start, Restore, delete or downgrade puts the
    edit back beside that file under a kept name, and both stay."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    if length == "over-the-read-limit":
        words *= LIBRARY_MAX_BODY_BYTES // len(words) + 1
    landed = words[:-4] + b"OWN\n"
    _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    file.write_bytes(landed)

    if next_run == "start":
        library.recover_pending_pages(db_uri=db_uri)
    elif next_run == "restore":
        library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    elif next_run == "delete":
        assert _delete_archived(db_uri=db_uri) == 1
    else:
        assert _downgrade_here(db_uri=db_uri) == (LIBRARY_FOLDER_ROLLBACK_HEAD,)

    left = _left_in(file.parent)
    [kept] = set(left) - {file.name}
    assert (left[file.name], left[kept]) == (landed, words)


class _OneInodeNumber:
    """A stat result as a volume that reports one inode number for every file gives it, as some network drives on
    Windows do: ``st_ino`` 0."""

    def __init__(self, result: os.stat_result) -> None:
        self._result = result

    def __getattr__(self, name: str):
        return 0 if name == "st_ino" else getattr(self._result, name)


@pytest.mark.parametrize("hidden_links", ["one-link", "second-link-elsewhere"])
@pytest.mark.parametrize("next_run", ["start", "restore", "delete", "downgrade"])
def test_a_volume_that_reports_one_inode_number_for_every_file_never_reads_another_file_as_the_hidden_one(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, next_run, hidden_links,
):
    """A crash after the delete moved the person's edit aside, then a sync's copy with other bytes and another size
    takes the page's name, on a volume that reports one inode number for every file. The delete's lstat reports
    ``st_ino`` 0 for every file, and for the downgrade, run in this process, ``os.path.samestat`` reads any two files
    on the device as one. The hidden file may also have a second link the person made outside the Library folder, as
    a backup by ``cp -al`` makes. The very file counts only while the hidden file and the file at the page's name
    each have a second link, so the next start, Restore, delete or downgrade puts the edit back beside the copy under
    a kept name, in the Library folder, and both stay, and so does the person's own link."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    landed = b"# source\n\nA sync's copy that took the name, other bytes.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    backup = tmp_path / "backup.md"
    if hidden_links == "second-link-elsewhere":
        os.link(file.parent / aside, backup)
    file.write_bytes(landed)
    assert _left_in(file.parent) == {aside: words, file.name: landed}
    lstat = library_purge.dir_lstat

    with monkeypatch.context() as patch:
        if next_run == "downgrade":
            patch.setattr(os.path, "samestat", lambda first, second: first.st_dev == second.st_dev)
            assert _downgrade_here(db_uri=db_uri) == (LIBRARY_FOLDER_ROLLBACK_HEAD,)
        else:
            patch.setattr(library_purge, "dir_lstat", lambda folder, name: _OneInodeNumber(lstat(folder, name)))
            if next_run == "start":
                library.recover_pending_pages(db_uri=db_uri)
            elif next_run == "restore":
                library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
            else:
                assert _delete_archived(db_uri=db_uri) == 1

    left = _left_in(file.parent)
    assert words in left.values(), "the person's edit left the Library folder"
    [kept] = set(left) - {file.name}
    assert (left[file.name], left[kept]) == (landed, words)
    if hidden_links == "second-link-elsewhere":
        assert backup.read_bytes() == words


@pytest.mark.parametrize("next_run", ["start-then-delete", "downgrade"])
def test_a_walk_that_meets_any_other_error_below_the_library_folder_keeps_the_marker(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog, next_run,
):
    """A crash after the delete moved the person's edit aside, then the person renames the kind folder, and reading
    another folder of the Library folder fails with an error other than a refused read, as EIO from a failing disk.
    The walk can't tell whether that folder holds the edit, so the start keeps the marker with a warning that gives
    the reason, and the delete leaves the page archived; or the downgrade refuses and names the reason."""
    from alembic.util import CommandError

    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    renamed = file.parent.with_name("Sources")
    file.parent.rename(renamed)
    flaky = own / "Flaky"
    flaky.mkdir()
    open_child, scan = library_purge.open_pinned_child, os.scandir

    def failing_open(folder, name, *arguments, **keywords):
        if name == flaky.name:
            raise OSError(errno.EIO, "Input/output error")
        return open_child(folder, name, *arguments, **keywords)

    def failing_scan(path=".", *arguments):
        if Path(os.fsdecode(path)) == flaky:
            raise OSError(errno.EIO, "Input/output error")
        return scan(path, *arguments)

    if next_run == "downgrade":
        monkeypatch.setattr(os, "scandir", failing_scan)
        with pytest.raises(CommandError) as refused:
            _downgrade_here(db_uri=db_uri)
        monkeypatch.setattr(os, "scandir", scan)

        assert f"(page {page_id}, EIO: fix that error)" in str(refused.value)
    else:
        monkeypatch.setattr(library_purge, "open_pinned_child", failing_open)
        with caplog.at_level(logging.WARNING):
            library.recover_pending_pages(db_uri=db_uri)
            assert _delete_refusal(db_uri=db_uri, page_id=page_id) == "page_file_unwritable"

        assert _warnings(caplog=caplog, logger_name=library.__name__) == [
            ("factory_library_start_set_aside", page_id, "EIO"),
        ]
    assert _marker(db_uri=db_uri, page_id=page_id) == _marker_of(own=own, aside=aside)
    assert _left_in(renamed) == {aside: words}


def _links_files(place: Path) -> bool:
    """Whether the volume ``place`` is on gives a file a second name by a hard link."""
    probe = place / f"link-{uuid4().hex[:8]}"
    probe.write_bytes(b"")
    try:
        os.link(probe, probe.with_name(f"{probe.name}-2"))
    except OSError as error:
        if error.errno not in paths.NO_EXCLUSIVE_PUBLISH_ERRNOS:
            raise
        return False
    else:
        probe.with_name(f"{probe.name}-2").unlink()
        return True
    finally:
        probe.unlink()


def _files_in(folder: Path) -> dict[str, bytes]:
    """``_left_in`` without the ``._`` files macOS's exFAT and FAT32 keep a file's metadata in."""
    return {name: body for name, body in _left_in(folder).items() if not name.startswith("._")}


def _no_exclusive_publish(**_arguments) -> None:
    raise OSError(errno.ENOTSUP, "Operation not supported")


@pytest.fixture
def no_link_place(tmp_path, monkeypatch, request, record_property) -> Path:
    """A place for a project's Library folder on a volume with no hard link and no exclusive rename, where the delete
    puts a file back by a copy: a new folder on the first folder ``FOLDING_VOLUMES_VAR`` names whose volume links no
    file, such as a mounted exFAT or FAT32 disk image on a Mac, else ``tmp_path``, with the delete's exclusive publish
    refused as such a volume refuses it. The test's ``no_link_place`` property says which."""
    for place in filter(None, os.environ.get(FOLDING_VOLUMES_VAR, "").split(os.pathsep)):
        if not _links_files(rejoined_path(place)):
            folder = rejoined_path(place) / f"notes-{uuid4().hex[:8]}"
            folder.mkdir()
            request.addfinalizer(lambda: shutil.rmtree(folder, ignore_errors=True))
            record_property("no_link_place", place)
            return folder
    record_property("no_link_place", "tmp_path, with the exclusive publish refused")
    monkeypatch.setattr(library_purge, "dir_publish_exclusively", _no_exclusive_publish)
    return tmp_path


@pytest.mark.parametrize("publish", ["link", "copy"])
@pytest.mark.parametrize("taken", ["name", "kept-name"])
@pytest.mark.parametrize("next_run", ["start", "restore", "delete", "downgrade"])
def test_a_crash_between_a_put_backs_link_or_copy_and_its_unlink_leaves_one_visible_name(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, request, taken, next_run, publish,
):
    """The person edits the file after the window's list was read, so the Delete dialog said the file goes. The
    delete puts the person's edit back by a hard link, or by a copy on a volume with no hard link, such as exFAT,
    then unlinks the hidden name. A crash between the two leaves the hidden name and a visible name on one
    file, or on two files with the same bytes, at the page's name or, when a file took that name meanwhile, at a
    kept name. The next start, Restore, delete or downgrade finds that the visible name holds the hidden file, so it
    unlinks only the hidden name and makes no second kept name of the same bytes."""
    db_uri = factory_home.db_uri
    place = request.getfixturevalue("no_link_place") if publish == "copy" else tmp_path
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=place)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    landed = b"# source\n\nA sync's copy that landed during the delete.\n"
    _edit(file=file, body=words)

    class Crash(Exception):
        pass

    unlink, check = library_purge._unlink_unless_gone, library_purge._holds_a_stored_version

    def crash_on_the_hidden_name(*, folder, name):
        if SET_ASIDE.fullmatch(name):
            raise Crash
        unlink(folder=folder, name=name)

    def landed_meanwhile(**arguments):
        file.write_bytes(landed)
        return check(**arguments)

    with monkeypatch.context() as patch:
        patch.setattr(library_purge, "_unlink_unless_gone", crash_on_the_hidden_name)
        if taken == "kept-name":
            patch.setattr(library_purge, "_holds_a_stored_version", landed_meanwhile)
        with pytest.raises(Crash):
            library.delete_archived(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, keep_file=False)
    left = _files_in(file.parent)
    [aside] = [name for name in left if SET_ASIDE.fullmatch(name)]
    visible = set(left) - {aside}
    [twin] = [name for name in visible if left[name] == words == left[aside]]
    assert os.path.samefile(file.parent / aside, file.parent / twin) == (publish == "link")

    if next_run == "start":
        library.recover_pending_pages(db_uri=db_uri)
    elif next_run == "restore":
        library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    elif next_run == "delete":
        assert _delete_archived(db_uri=db_uri) == 1
    else:
        down = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)
        assert down.returncode == 0, down.stdout + down.stderr

    left = _files_in(file.parent)
    assert set(left) == visible
    assert all(os.stat(file.parent / name).st_nlink == 1 for name in left)
    if taken == "name":
        assert left == {file.name: words}
    else:
        [kept] = visible - {file.name}
        assert (left[file.name], left[kept]) == (landed, words)


@pytest.mark.parametrize("next_run", ["start", "downgrade"])
def test_a_crash_between_a_put_backs_copy_and_its_unlink_leaves_one_visible_name_for_a_file_over_the_read_limit(
    factory_home, factory_work_item_project, no_link_place, monkeypatch, next_run,
):
    """The person's edit is over the 2 MiB that a page's file may hold (``LIBRARY_MAX_BODY_BYTES``), made after the
    window's list was read, so the Delete dialog said the file goes. The delete puts it back by a copy on a volume with no hard link, such as exFAT, and a crash comes before it unlinks the hidden
    name. The twin check compares the two files whatever their size, so the next start or downgrade unlinks only
    the hidden name, and no kept name of the same bytes appears."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(
        db_uri=db_uri, project_id=factory_work_item_project, tmp_path=no_link_place,
    )
    words = b"# source\n\n" + b"The person's long notes.\n" * (LIBRARY_MAX_BODY_BYTES // 24 + 10)
    assert len(words) > LIBRARY_MAX_BODY_BYTES
    _edit(file=file, body=words)
    unlink = library_purge._unlink_unless_gone

    def crash_on_the_hidden_name(*, folder, name):
        if SET_ASIDE.fullmatch(name):
            raise _Crash
        unlink(folder=folder, name=name)

    with monkeypatch.context() as patch:
        patch.setattr(library_purge, "_unlink_unless_gone", crash_on_the_hidden_name)
        with pytest.raises(_Crash):
            library.delete_archived(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, keep_file=False)
    left = _files_in(file.parent)
    [aside] = [name for name in left if SET_ASIDE.fullmatch(name)]
    assert left == {aside: words, file.name: words}

    if next_run == "start":
        library.recover_pending_pages(db_uri=db_uri)
    else:
        down = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)
        assert down.returncode == 0, down.stdout + down.stderr

    assert _files_in(file.parent) == {file.name: words}


def _no_hard_link(*_arguments, **_keywords) -> None:
    raise OSError(errno.ENOTSUP, "Operation not supported")


def _settle_by_copy(*, db_uri: str, page_id: str, next_run: str) -> None:
    """Run the next start, Restore, delete or downgrade in this process, where a put-back goes by a copy: the
    downgrade's hard link is refused, as a volume with no hard link refuses it, and the delete's is refused too where
    the test's place has links (``no_link_place``)."""
    if next_run == "start":
        library.recover_pending_pages(db_uri=db_uri)
    elif next_run == "restore":
        library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    elif next_run == "delete":
        _delete_archived(db_uri=db_uri)
    else:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(os, "link", _no_hard_link)
            _downgrade_here(db_uri=db_uri)


#: How large an edit the memory test puts back by a copy.
LARGE_EDIT_BYTES = 32 << 20


@pytest.mark.parametrize("next_run", ["start", "restore", "delete", "downgrade"])
def test_a_put_back_by_copy_holds_a_chunk_in_memory_whatever_the_files_size(
    factory_home, factory_work_item_project, no_link_place, monkeypatch, record_property, next_run,
):
    """A crash after the delete moved the person's 32 MiB edit aside, then a sync's copy takes the page's name. On a
    volume with no hard link, such as exFAT, the next start, Restore, delete or downgrade puts the edit back beside
    the copy under a kept name by a copy. Each copy creates its file with ``O_EXCL`` before it reads a byte, so the
    taken name costs no read, and it goes a chunk at a time, so what the run holds in memory at its peak stays far
    below the file's size, where a copy of the whole file at once held it twice."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(
        db_uri=db_uri, project_id=factory_work_item_project, tmp_path=no_link_place,
    )
    line = b"The person's long notes.\n"
    words = b"# source\n\n" + line * (LARGE_EDIT_BYTES // len(line))
    landed = b"# source\n\nA sync's copy that took the name, other bytes.\n"
    _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    file.write_bytes(landed)

    tracemalloc.start()
    try:
        _settle_by_copy(db_uri=db_uri, page_id=page_id, next_run=next_run)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    record_property("peak_bytes", peak)

    left = _files_in(file.parent)
    [kept] = set(left) - {file.name}
    assert (left[file.name], left[kept]) == (landed, words)
    assert peak < LARGE_EDIT_BYTES // 4, f"the run held {peak >> 20} MiB at its peak"


@pytest.mark.parametrize("meanwhile", ["write-fails", "edit-changes", "sync-takes-the-name"])
@pytest.mark.parametrize("next_run", ["start", "restore", "delete", "downgrade"])
def test_a_put_back_copy_that_stops_between_its_chunks_leaves_the_whole_edit_under_its_hidden_name(
    factory_home, factory_work_item_project, no_link_place, monkeypatch, next_run, meanwhile,
):
    """A crash after the delete moved the person's edit of four chunks aside. On a volume with no hard link, such as
    exFAT, the next start, Restore, delete or downgrade puts it back at the page's name by a copy, and between the
    copy's chunks its write fails, as a disk error or a crash there makes it, or the person's editor writes to the
    moved file, or a sync renames its own file over the part-written copy and then the write fails, on a volume that
    reports one inode number for every file. While the copy is part-written, the whole edit is still under its hidden
    name. A copy that fails or whose source changed removes the file it made, and only that file, compared as it is
    when the copy stops: a new file on exFAT and FAT32 takes another inode number once its first bytes are written.
    The page's marker still records the hidden file, or the downgrade refuses and names it, so the next start or
    downgrade puts the whole edit back, at the page's name or beside the sync's file under a kept name."""
    from alembic.util import CommandError

    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(
        db_uri=db_uri, project_id=factory_work_item_project, tmp_path=no_link_place,
    )
    line = b"The person's long notes.\n"
    words = b"# source\n\n" + line * (4 * 65536 // len(line))
    later = b"\nA line the person's editor wrote meanwhile.\n"
    landed = b"# source\n\nA sync's copy that took the name, other bytes.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    marker = _marker(db_uri=db_uri, page_id=page_id)
    during: list[dict[str, bytes]] = []
    fdopen, lstat, fstat = os.fdopen, os.lstat, os.fstat

    class StopsAtItsSecondWrite:
        """A new file's stream whose second write first notes what the folder holds, then fails, lets the person's
        editor write to the moved file, or lets a sync take the name and then fails."""

        def __init__(self, stream) -> None:
            self._stream, self._writes = stream, 0

        def __getattr__(self, name: str):
            return getattr(self._stream, name)

        def __enter__(self):
            return self

        def __exit__(self, *raised) -> None:
            self._stream.__exit__(*raised)

        def write(self, data: bytes) -> int:
            self._writes += 1
            if self._writes == 2:
                during.append(_files_in(file.parent))
                if meanwhile == "edit-changes":
                    with open(file.parent / aside, "ab") as editor:
                        editor.write(later)
                else:
                    if meanwhile == "sync-takes-the-name":
                        synced = file.with_name(".sync-download")
                        synced.write_bytes(landed)
                        synced.replace(file)
                    raise OSError(errno.EIO, "Input/output error")
            return self._stream.write(data)

    def stopping_fdopen(fd, mode="r", *arguments, **keywords):
        stream = fdopen(fd, mode, *arguments, **keywords)
        return StopsAtItsSecondWrite(stream) if "w" in mode else stream

    with monkeypatch.context() as patch:
        patch.setattr(os, "fdopen", stopping_fdopen)
        if meanwhile == "sync-takes-the-name":
            patch.setattr(os, "lstat", lambda *arguments, **keywords: _OneInodeNumber(lstat(*arguments, **keywords)))
            patch.setattr(os, "fstat", lambda fd: _OneInodeNumber(fstat(fd)))
        if next_run == "downgrade":
            with pytest.raises(CommandError) as refused:
                _settle_by_copy(db_uri=db_uri, page_id=page_id, next_run=next_run)
        else:
            _settle_by_copy(db_uri=db_uri, page_id=page_id, next_run=next_run)

    [seen] = during
    assert seen[aside] == words
    assert words.startswith(seen[file.name]) and len(seen[file.name]) < len(words)
    edit = words + later if meanwhile == "edit-changes" else words
    taken = {file.name: landed} if meanwhile == "sync-takes-the-name" else {}
    assert _files_in(file.parent) == {aside: edit, **taken}
    assert _marker(db_uri=db_uri, page_id=page_id) == marker
    if next_run == "downgrade":
        reason = (
            "EAGAIN: it changed while the downgrade copied it: run the downgrade again" if meanwhile == "edit-changes"
            else "EIO: fix that error"
        )
        assert f"(page {page_id}, {reason})" in str(refused.value)

    _settle_by_copy(db_uri=db_uri, page_id=page_id, next_run="downgrade" if next_run == "downgrade" else "start")

    left = _files_in(file.parent)
    if taken:
        [kept] = set(left) - {file.name}
        assert (left[file.name], left[kept]) == (landed, edit)
    else:
        assert left == {file.name: edit}
    if next_run != "downgrade":
        assert _marker(db_uri=db_uri, page_id=page_id) is None


@pytest.mark.parametrize("sync", ["renames-its-file-over-it", "removes-it"])
@pytest.mark.parametrize("where", ["name", "kept-name"])
@pytest.mark.parametrize("next_run", ["start", "restore", "delete", "downgrade"])
def test_a_sync_that_takes_a_put_back_copys_name_while_the_copy_runs_never_costs_the_edit(
    factory_home, factory_work_item_project, no_link_place, monkeypatch, next_run, where, sync,
):
    """A crash after the delete moved the person's edit of four chunks aside. On a volume with no hard link, such as
    exFAT, the next start, Restore, delete or downgrade puts it back by a copy: at the page's name (``name``), or under
    a kept name beside a sync's file that already holds the page's name (``kept-name``). Between the copy's chunks, a
    sync renames its own file over the name the copy is writing, or removes it, so the copy's writes go on into a
    file no name holds. Each copy counts only while its name still holds the file it wrote, compared after its last
    write, since a new file on exFAT and FAT32 takes another inode number once its first bytes are written. So the
    hidden name stays, and the put-back goes on as for a name taken before the copy. From the page's name, the edit
    goes back under a kept name beside the sync's file. Where the sync removed its file instead, the start and a
    Restore settle the hidden file as for a taken name, so the edit gets the free page's name, and the delete and the
    downgrade give it a kept name. From a kept name, the edit stays under its hidden name, which the page's marker
    still records, or the downgrade refuses and names it, as when files have both names. The next start or
    downgrade then puts it back under another kept name."""
    from alembic.util import CommandError

    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(
        db_uri=db_uri, project_id=factory_work_item_project, tmp_path=no_link_place,
    )
    line = b"The person's long notes.\n"
    words = b"# source\n\n" + line * (4 * 65536 // len(line))
    landed = b"# source\n\nA sync's copy that took the name, other bytes.\n"
    synced = b"# source\n\nThe sync's next copy, which it renamed over the put-back.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    marker = _marker(db_uri=db_uri, page_id=page_id)
    before = {file.name: landed} if where == "kept-name" else {}
    if before:
        file.write_bytes(landed)
    took: list[str] = []
    fdopen = os.fdopen

    class TakenAtItsSecondWrite:
        """A new file's stream whose second write first lets a sync take the name the copy writes, once."""

        def __init__(self, stream) -> None:
            self._stream, self._writes = stream, 0

        def __getattr__(self, name: str):
            return getattr(self._stream, name)

        def __enter__(self):
            return self

        def __exit__(self, *raised) -> None:
            self._stream.__exit__(*raised)

        def write(self, data: bytes) -> int:
            self._writes += 1
            if self._writes == 2 and not took:
                [writing] = set(_files_in(file.parent)) - {aside, *before}
                if sync == "removes-it":
                    file.with_name(writing).unlink()
                else:
                    download = file.with_name(".sync-download")
                    download.write_bytes(synced)
                    download.replace(file.with_name(writing))
                took.append(writing)
            return self._stream.write(data)

    def taking_fdopen(fd, mode="r", *arguments, **keywords):
        stream = fdopen(fd, mode, *arguments, **keywords)
        return TakenAtItsSecondWrite(stream) if "w" in mode else stream

    with monkeypatch.context() as patch:
        patch.setattr(os, "fdopen", taking_fdopen)
        if where == "kept-name" and next_run == "downgrade":
            with pytest.raises(CommandError) as refused:
                _settle_by_copy(db_uri=db_uri, page_id=page_id, next_run=next_run)
        else:
            _settle_by_copy(db_uri=db_uri, page_id=page_id, next_run=next_run)

    [writing] = took
    assert (writing == file.name) if where == "name" else (writing != file.name)
    left = _files_in(file.parent)
    assert words in left.values(), "the edit is gone: its hidden name went while no name held the copy"
    theirs = {writing: synced} if sync == "renames-its-file-over-it" else {}
    if where == "name":
        # The put-back went on past the taken name and gave the edit a visible name.
        [kept] = set(left) - {*theirs, aside}
        assert left == {**theirs, kept: words}
        page_name_again = sync == "removes-it" and next_run in ("start", "restore")
        assert (kept == file.name) if page_name_again else (kept != file.name)
        if next_run != "downgrade":
            assert _marker(db_uri=db_uri, page_id=page_id) is None
        return
    # Files took both names, so the edit stays under its hidden name for the next run.
    assert left == {**before, **theirs, aside: words}
    if next_run == "downgrade":
        assert f"(page {page_id}, EEXIST: fix that error)" in str(refused.value)
    else:
        assert _marker(db_uri=db_uri, page_id=page_id) == marker

    _settle_by_copy(db_uri=db_uri, page_id=page_id, next_run="downgrade" if next_run == "downgrade" else "start")

    left = _files_in(file.parent)
    [kept] = set(left) - {*before, *theirs}
    assert left == {**before, **theirs, kept: words}
    if next_run != "downgrade":
        assert _marker(db_uri=db_uri, page_id=page_id) is None


def _factory_alembic(*arguments: str, db_uri: str) -> subprocess.CompletedProcess[str]:
    """The factory lineage's alembic command line on the database ``DATABASE_URI`` names, as FACTORY.md has a
    person run the rollback: ``alembic -c cowork/factory/alembic.ini <arguments>``, from the repository's root."""
    write_path.dispose_engines()
    return subprocess.run(
        [sys.executable, "-m", "alembic", "-c", "cowork/factory/alembic.ini", *arguments],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, check=False,
        env={**os.environ, "DATABASE_URI": db_uri},
    )


def _factory_head(*, home) -> list[tuple[str]]:
    return home.rows(sql="SELECT version_num FROM alembic_version_factory")


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes a read-only folder")
@pytest.mark.parametrize("why", ["folder-away", "read-only-kind-folder"])
def test_the_downgrade_refuses_while_it_cant_give_a_file_back_and_names_the_file(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, why,
):
    """A crash after the delete moved the person's edit aside, then the person runs the documented downgrade while
    the project's own Library folder is away, or while the kind folder is read-only. The downgrade can't give the
    file back, so it refuses before it changes anything: the alembic command line fails with a message that names
    the hidden file's path and the name it should take, the reason and what to do for that reason, says to run the
    downgrade again, and gives the whole command that runs it with the override, on the same database and to the
    same revision. The schema and the marker stay. Once the folder is back, the same command gives the edit back at
    the page's name and reaches the preceding build's head."""
    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    away = own.with_name("Team notes (drive away)")
    if why == "folder-away":
        own.rename(away)
    else:
        file.parent.chmod(0o555)
    try:
        refused = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)
    finally:
        if why == "folder-away":
            away.rename(own)
        else:
            file.parent.chmod(0o755)

    hint = {
        "folder-away": "ENOENT: its Library folder isn't there: bring it back where it was",
        "read-only-kind-folder": (
            "EACCES: a folder on its path is there but can't be read or written: make it readable and writable"
        ),
    }[why]
    command = (
        f"DATABASE_URI={shlex.quote(db_uri)} uv run alembic -c cowork/factory/alembic.ini -x set_aside=leave "
        f"downgrade {LIBRARY_FOLDER_ROLLBACK}"
    )
    assert refused.returncode != 0
    assert (
        f"  {file.parent / aside}\n    should be {file} (page {page_id}, {hint})\n"
        "Do what each file's line says, and run the downgrade again. To downgrade now and leave each of these files "
        f"under its hidden name, run it with -x set_aside=leave before downgrade:\n  {command}\n"
    ) in refused.stderr
    assert _factory_head(home=factory_home) == [(head,) for head in _factory_heads()]
    assert _marker(db_uri=db_uri, page_id=page_id) == _marker_of(own=own, aside=aside)
    assert _left_in(file.parent) == {aside: words}

    again = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)

    assert again.returncode == 0, again.stdout + again.stderr
    assert _factory_head(home=factory_home) == [(LIBRARY_FOLDER_ROLLBACK_HEAD,)]
    assert _left_in(file.parent) == {file.name: words}


def test_the_downgrade_with_the_override_prints_each_file_it_leaves_and_goes_on(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """With ``-x set_aside=leave``, a downgrade that can't give a file back goes on: it prints to stderr each file's
    hidden path and the name it should take, so the person sees every path under the command line, and it reaches
    the preceding build's head with no marker columns. The file stays under its hidden name."""
    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    away = own.with_name("Team notes (drive away)")
    own.rename(away)

    left = _factory_alembic("-x", "set_aside=leave", "downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)

    assert left.returncode == 0, left.stdout + left.stderr
    assert str(file.parent / aside) in left.stderr and str(file) in left.stderr
    assert _factory_head(home=factory_home) == [(LIBRARY_FOLDER_ROLLBACK_HEAD,)]
    columns = [row[1] for row in factory_home.rows(sql="PRAGMA table_info(library_pages)")]
    assert not {"set_aside_root", "set_aside_path"} & set(columns)
    assert _left_in(away / file.parent.name) == {aside: words}


@pytest.mark.parametrize("library", ["beside-the-database", "COWORK_LIBRARY_DIR"])
def test_the_downgrade_copies_each_pasted_image_back_where_the_preceding_build_reads_it(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, library,
):
    """A pasted image lands in a project's own Library folder, and the preceding build, which places every page of
    the project in the store's Library folder once the folder row is gone, reads a page's images in ``images/``
    there: ``library`` beside the database, or the folder ``COWORK_LIBRARY_DIR`` names when the sidecar and the
    downgrade run with it. So the documented downgrade copies each pasted image from the folder's ``images/`` to the
    store's, private as that build's paste makes one, and the image stays in the person's folder too. A file the
    person keeps in ``images/`` is not copied, and an image the store already has under that name, as a paste before
    the Save stored it with the same bytes, counts as copied. An image whose name the store gives another file, such
    as a copy the person changed in their folder since, leaves the store's file as it is, and the downgrade prints
    the image and where it goes."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    store_library = factory_home.home / "library"
    if library == "COWORK_LIBRARY_DIR":
        store_library = tmp_path / "Pages kept elsewhere"
        monkeypatch.setenv("COWORK_LIBRARY_DIR", str(store_library))
        get_app_settings.cache_clear()
    own = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="plan")
    pasted = library_files.store_pasted_image(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, data=PNG)
    store_images = store_library / project / "images"
    earlier, changed = f"{uuid4().hex}.png", f"{uuid4().hex}.png"
    _put(folder=store_images, path=earlier, body=b"A paste before the Save, which the Save copied.")
    _put(folder=own, path=f"images/{earlier}", body=b"A paste before the Save, which the Save copied.")
    _put(folder=store_images, path=changed, body=b"The store's copy, from a paste before the Save.")
    _put(folder=own, path=f"images/{changed}", body=b"The folder's copy, which the person changed since.")
    _put(folder=own, path="images/mine.png", body=b"The person's own image.")
    in_the_folder = _left_in(own / "images")

    rolled_back = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)

    assert rolled_back.returncode == 0, rolled_back.stdout + rolled_back.stderr
    assert _factory_head(home=factory_home) == [(LIBRARY_FOLDER_ROLLBACK_HEAD,)]
    image = store_images / Path(pasted.path).name
    assert _left_in(store_images) == {
        image.name: PNG, earlier: b"A paste before the Save, which the Save copied.",
        changed: b"The store's copy, from a paste before the Save.",
    }
    assert sorted(entry.name for entry in store_images.iterdir()) == sorted([image.name, earlier, changed])
    if sys.platform != "win32":
        assert stat.S_IMODE(image.stat().st_mode) == 0o600
    assert _left_in(own / "images") == in_the_folder
    assert "could not copy" not in rolled_back.stderr
    assert f"  {own / 'images' / changed}\n    goes to {store_images / changed}\n" in rolled_back.stderr + "\n"
    assert earlier not in rolled_back.stderr


#: A pasted screenshot of about 256 KiB, a PNG by its first bytes, whose copy a test cuts short.
LARGE_SHOT = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 1024

#: The documented downgrade, killed (SIGKILL, as a crash or a closed terminal ends it) once it has written half of a
#: pasted image it copies back: the sync of a file of the image's size cuts the file to half its bytes, syncs that,
#: and kills the process.
DOWNGRADE_KILLED_MID_IMAGE_COPY = """
import os, signal, stat, sys

size, real_fsync = int(sys.argv[1]), os.fsync


def cut_then_killed(fd):
    info = os.fstat(fd)
    if stat.S_ISREG(info.st_mode) and info.st_size == size:
        os.ftruncate(fd, size // 2)
        real_fsync(fd)
        os.kill(os.getpid(), signal.SIGKILL)
    real_fsync(fd)


os.fsync = cut_then_killed
from alembic.config import main

main(argv=["-c", "cowork/factory/alembic.ini", *sys.argv[2:]], prog="alembic")
"""


@pytest.mark.skipif(os.name != "posix", reason="SIGKILL is a POSIX process exit")
def test_a_downgrade_killed_while_it_copies_an_image_back_leaves_no_part_of_it_and_the_next_one_copies_it_whole(
    factory_home, factory_work_item_project, tmp_path,
):
    """The documented downgrade, killed while it writes a pasted image's copy in the store's Library folder, leaves no
    part of the image under the image's name there, since the copy takes the name only once it is whole. The same
    downgrade run again copies the whole image, so its page shows it in the preceding build."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="plan")
    pasted = library_files.store_pasted_image(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, data=LARGE_SHOT)
    store_image = factory_home.home / "library" / project / pasted.path
    write_path.dispose_engines()

    killed = subprocess.run(
        [sys.executable, "-c", DOWNGRADE_KILLED_MID_IMAGE_COPY, str(len(LARGE_SHOT)), "downgrade",
         LIBRARY_FOLDER_ROLLBACK],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=120, check=False,
        env={**os.environ, "DATABASE_URI": db_uri},
    )

    assert killed.returncode == -signal.SIGKILL, killed.stdout + killed.stderr
    assert not store_image.exists()
    rolled_back = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)
    assert rolled_back.returncode == 0, rolled_back.stdout + rolled_back.stderr
    assert _factory_head(home=factory_home) == [(LIBRARY_FOLDER_ROLLBACK_HEAD,)]
    assert _left_in(store_image.parent) == {store_image.name: LARGE_SHOT}
    assert sorted(entry.name for entry in store_image.parent.iterdir()) == [store_image.name]


#: The documented downgrade, killed (SIGKILL) right after it gave a pasted image's copy back its name by a hard link
#: to the staged copy, before it unlinked the staged name: the image then has two names in the store's ``images/``.
DOWNGRADE_KILLED_BETWEEN_AN_IMAGES_LINK_AND_ITS_UNLINK = """
import os, signal, sys

real_unlink = os.unlink


def killed_before_the_staged_name_goes(path, *args, **kwargs):
    name = os.path.basename(os.fspath(path))
    if name.endswith(".copy-back") and os.path.lexists(os.path.join(os.path.dirname(path), name[1:-10])):
        os.kill(os.getpid(), signal.SIGKILL)
    real_unlink(path, *args, **kwargs)


os.unlink = killed_before_the_staged_name_goes
from alembic.config import main

main(argv=["-c", "cowork/factory/alembic.ini", *sys.argv[1:]], prog="alembic")
"""


@pytest.mark.skipif(os.name != "posix", reason="SIGKILL and hard links on a POSIX volume")
def test_a_downgrade_killed_between_an_images_link_and_the_unlink_of_its_staged_name_leaves_the_next_one_name(
    factory_home, factory_work_item_project, tmp_path,
):
    """The documented downgrade, killed right after it gave a pasted image's copy its name in the store's Library
    folder by a hard link, and before it unlinked the staged name, leaves the image with a second, hidden name, which
    the preceding build's image route refuses as a hard link. The same downgrade run again unlinks that staged name, so
    the image has one name there, and its page shows it in the preceding build."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="plan")
    pasted = library_files.store_pasted_image(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, data=LARGE_SHOT)
    store_image = factory_home.home / "library" / project / pasted.path
    write_path.dispose_engines()

    killed = subprocess.run(
        [sys.executable, "-c", DOWNGRADE_KILLED_BETWEEN_AN_IMAGES_LINK_AND_ITS_UNLINK, "downgrade",
         LIBRARY_FOLDER_ROLLBACK],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=120, check=False,
        env={**os.environ, "DATABASE_URI": db_uri},
    )

    assert killed.returncode == -signal.SIGKILL, killed.stdout + killed.stderr
    assert (store_image.read_bytes(), store_image.stat().st_nlink) == (LARGE_SHOT, 2)
    rolled_back = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)
    assert rolled_back.returncode == 0, rolled_back.stdout + rolled_back.stderr
    assert _factory_head(home=factory_home) == [(LIBRARY_FOLDER_ROLLBACK_HEAD,)]
    assert sorted(entry.name for entry in store_image.parent.iterdir()) == [store_image.name]
    assert (store_image.read_bytes(), store_image.stat().st_nlink) == (LARGE_SHOT, 1)


def test_the_downgrade_names_each_pasted_image_it_cant_copy_back_and_goes_on(
    factory_home, factory_work_item_project, tmp_path,
):
    """While the project's own Library folder is away, the downgrade can't read its pasted images, so it prints the
    folder's ``images/`` and where its pasted images go, and goes on to the preceding build's head. The images stay
    in the person's folder."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    own = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="plan")
    pasted = library_files.store_pasted_image(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, data=PNG)
    away = own.with_name("Team notes (drive away)")
    own.rename(away)

    rolled_back = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)

    assert rolled_back.returncode == 0, rolled_back.stdout + rolled_back.stderr
    assert _factory_head(home=factory_home) == [(LIBRARY_FOLDER_ROLLBACK_HEAD,)]
    store_images = factory_home.home / "library" / project / "images"
    assert f"  {own / 'images'}/<each pasted image>\n    goes to {store_images} (ENOENT)" in rolled_back.stderr
    assert not store_images.exists()
    assert _left_in(away / "images") == {Path(pasted.path).name: PNG}


def test_the_rollback_puts_a_kept_pages_pasted_images_where_its_links_read_them_from_its_new_path(
    factory_home, factory_work_item_project, tmp_path,
):
    """Three files in the project's own Library folder, at the top, one folder deep and two folders deep, each get a
    pasted screenshot from the window, whose save links it relative to the file's own folder, and then an edit in
    the person's editor, so the rollback keeps each page as a page of the store's Library folder at
    ``<kind>/<name>``, one folder deep. There the top-level page's ``images/<name>`` reads ``<kind>/images/<name>``,
    so the rollback copies the screenshot there too, private as a paste in the preceding build makes one. The page
    one folder deep reads the project's ``images/``, where the copy-back put its screenshot. The page two folders
    deep links above the project's folder from its new path, which no copy can reach, so the rollback names it and
    the link to change, and goes on."""
    import posixpath

    db_uri, project = factory_home.db_uri, factory_work_item_project
    own = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    pages = {}
    for path in ("plan.md", "reports/flake.md", "notes/2026/plan.md"):
        page_id, file = _listed(db_uri=db_uri, project_id=project, folder=own, path=path, body=b"# Plan\n")
        pasted = library_files.store_pasted_image(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, data=PNG)
        _save(db_uri=db_uri, page_id=page_id, base_version=1, markdown=f"# Plan\n\n![Pasted]({pasted.link})\n")
        _edit(file=file, body=file.read_bytes() + b"\nA line from the person's own editor.\n")
        library.check_page_file(db_uri=db_uri, page_id=page_id)
        pages[path] = (page_id, pasted)

    rolled_back = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)

    assert rolled_back.returncode == 0, rolled_back.stdout + rolled_back.stderr
    store_project = factory_home.home / "library" / project
    read_at = {}
    for path, (page_id, pasted) in pages.items():
        [(kept_path,)] = factory_home.rows(sql="SELECT path FROM library_pages WHERE page_id = ?", parameters=(page_id,))
        assert kept_path.startswith("source/") and kept_path.count("/") == 1
        read_at[path] = (kept_path, posixpath.normpath(posixpath.join(posixpath.dirname(kept_path), pasted.link)))
    top = store_project / read_at["plan.md"][1]
    assert read_at["plan.md"][1] == f"source/{pages['plan.md'][1].path}"
    assert top.read_bytes() == PNG
    if sys.platform != "win32":
        assert stat.S_IMODE(top.stat().st_mode) == 0o600
    assert read_at["reports/flake.md"][1] == pages["reports/flake.md"][1].path
    assert (store_project / read_at["reports/flake.md"][1]).read_bytes() == PNG
    assert read_at["notes/2026/plan.md"][1].startswith("../")
    deep_link = pages["notes/2026/plan.md"][1].link
    assert f"  {store_project / read_at['notes/2026/plan.md'][0]}\n    was notes/2026/plan.md, and links {deep_link}" in (
        rolled_back.stderr
    )
    assert "could not copy these images a page it kept links" not in rolled_back.stderr
    assert sorted(entry.name for entry in (store_project / "source" / "images").iterdir()) == [
        Path(pages["plan.md"][1].path).name,
    ]


@pytest.fixture
def volume_root(tmp_path, record_property) -> Iterator[Path]:
    """A volume's root to pick as a project's Library folder, beside ``.Trashes`` with the mode Finder gives it at a
    volume's root (01333), which lets no one list it: the root ``VOLUME_ROOT_VAR`` names, held under a lock while
    the test runs, else a folder in ``tmp_path``. The test's ``volume_root`` property says which. Everything the
    test makes there goes afterwards."""
    import fcntl  # POSIX only, as the tests that use the root are

    named = os.environ.get(VOLUME_ROOT_VAR)
    root = rejoined_path(os.path.realpath(named)) if named else tmp_path / "Volume"
    if named:
        assert os.path.ismount(root), f"{VOLUME_ROOT_VAR} names a folder that is no volume's root"
    else:
        root.mkdir()
    record_property("volume_root", str(root) if named else "a folder in tmp_path")
    with open(root / ".cowork-test-lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        before = set(os.listdir(root))
        assert all(name.startswith(".") for name in before), f"{root} holds entries no test made"
        trashes = root / ".Trashes"
        made = not trashes.exists()
        if made:
            trashes.mkdir()
        mode = stat.S_IMODE(trashes.stat().st_mode)
        trashes.chmod(0o1333)
        try:
            yield root
        finally:
            trashes.chmod(0o755 if made else mode)
            for name in set(os.listdir(root)) - before:
                entry = root / name
                shutil.rmtree(entry) if entry.is_dir() and not entry.is_symlink() else entry.unlink()


@POSIX_ONLY
@pytest.mark.parametrize("next_run", ["start-then-delete", "downgrade"])
def test_a_marker_in_a_library_folder_at_a_volumes_root_settles_past_its_trashes_folder(
    factory_home, factory_work_item_project, volume_root, monkeypatch, caplog, next_run,
):
    """A project's own Library folder is a volume's root, beside Finder's ``.Trashes``, and the Save accepts it,
    since the Library's own walk leaves dot folders out. A delete's write fails after its mark and before its move,
    as when another process holds the store's writer, so the page's marker names a hidden file no delete made. The
    walk for that name leaves ``.Trashes`` out as well, so the next start clears the marker and the delete after it
    removes the page's file, Cowork's own bytes; or the documented downgrade finds nothing to give back and reaches
    the preceding build's head."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    save_library_folder(db_uri=db_uri, owner_user_id=OWNER, project_id=UUID(project), picked=str(volume_root))
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="source")
    file = volume_root / _row(db_uri=db_uri, page_id=page_id).path
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    _mark_with_nothing_aside(home=factory_home, page_id=page_id, monkeypatch=monkeypatch, trigger="busy-writer")
    caplog.clear()

    if next_run == "downgrade":
        down = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)

        assert down.returncode == 0, down.stdout + down.stderr
        assert _factory_head(home=factory_home) == [(LIBRARY_FOLDER_ROLLBACK_HEAD,)]
        assert _left_in(file.parent) == {file.name: b"# source\n"}
        return
    with caplog.at_level(logging.WARNING):
        library.recover_pending_pages(db_uri=db_uri)
        deleted = _delete_archived(db_uri=db_uri)

    assert deleted == 1
    assert _warned_about(caplog=caplog, page_id=page_id) == []
    assert _row(db_uri=db_uri, page_id=page_id) is None
    assert not file.exists()


@POSIX_ONLY
@pytest.mark.parametrize("then", ["downgrade-again", "start"])
def test_a_refused_downgrade_run_again_or_a_start_settles_the_marker_of_a_file_it_gave_back_at_a_volumes_root(
    factory_home, factory_work_item_project, add_factory_project, volume_root, tmp_path, monkeypatch, caplog, then,
):
    """Two projects each have a page whose file a crashed delete left aside: alpha's Library folder is a volume's
    root, beside Finder's ``.Trashes``, and beta's is away. The downgrade gives alpha's edit back at its page's name
    and refuses for beta's file, before it changes the schema, so both markers stay. For beta's file, its message
    gives the reason, what to do, and the whole command that runs the downgrade again with the override. Once
    beta's folder is back, the same downgrade, or the sidecar's next start, finds alpha's hidden name nowhere, since
    each walk leaves ``.Trashes`` out, so neither refuses for alpha's file nor keeps its marker, and beta's edit
    comes back at its page's name."""
    db_uri = factory_home.db_uri
    alpha, beta = factory_work_item_project, add_factory_project(name="beta")
    save_library_folder(db_uri=db_uri, owner_user_id=OWNER, project_id=UUID(alpha), picked=str(volume_root))
    beta_notes = tmp_path / "Beta notes"
    beta_notes.mkdir()
    _set_folder(db_uri=db_uri, project_id=beta, folder=beta_notes)
    pages = {}
    for project, root in ((alpha, volume_root), (beta, beta_notes)):
        page_id = _store_page(db_uri=db_uri, project_id=project, kind="source")
        file = root / _row(db_uri=db_uri, page_id=page_id).path
        library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
        words = f"# source\n\n{project}'s own notes, in no version.\n".encode()
        _edit(file=file, body=words)
        aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
        pages[project] = (page_id, file, words, aside)
    (alpha_id, alpha_file, alpha_words, _), (beta_id, beta_file, beta_words, beta_aside) = pages[alpha], pages[beta]
    away = beta_notes.with_name("Beta notes (drive away)")
    beta_notes.rename(away)

    refused = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)

    command = (
        f"DATABASE_URI={shlex.quote(db_uri)} uv run alembic -c cowork/factory/alembic.ini -x set_aside=leave "
        f"downgrade {LIBRARY_FOLDER_ROLLBACK}"
    )
    assert refused.returncode != 0
    assert (
        f":\n  {beta_file.parent / beta_aside}\n    should be {beta_file} "
        f"(page {beta_id}, ENOENT: its Library folder isn't there: bring it back where it was)\n"
        "Do what each file's line says, and run the downgrade again. To downgrade now and leave each of these files "
        f"under its hidden name, run it with -x set_aside=leave before downgrade:\n  {command}\n"
    ) in refused.stderr
    assert str(alpha_file) not in refused.stderr
    assert _factory_head(home=factory_home) == [(head,) for head in _factory_heads()]
    assert None not in (_marker(db_uri=db_uri, page_id=alpha_id), _marker(db_uri=db_uri, page_id=beta_id))
    assert _left_in(alpha_file.parent) == {alpha_file.name: alpha_words}
    away.rename(beta_notes)

    if then == "downgrade-again":
        again = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)

        assert again.returncode == 0, again.stdout + again.stderr
        assert _factory_head(home=factory_home) == [(LIBRARY_FOLDER_ROLLBACK_HEAD,)]
    else:
        with caplog.at_level(logging.WARNING):
            library.recover_pending_pages(db_uri=db_uri)

        assert _warned_about(caplog=caplog, page_id=alpha_id) == _warned_about(caplog=caplog, page_id=beta_id) == []
        assert _marker(db_uri=db_uri, page_id=alpha_id) is _marker(db_uri=db_uri, page_id=beta_id) is None
    assert _left_in(alpha_file.parent) == {alpha_file.name: alpha_words}
    assert _left_in(beta_file.parent) == {beta_file.name: beta_words}


def test_the_downgrade_gives_back_the_file_of_a_page_whose_project_was_deleted(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """A crash after the delete moved the person's edit aside, then the person deletes the project, whose cascade
    takes its Library folder's row, and runs the documented downgrade before any start of this build. The marker
    records the former Library folder, so the downgrade finds the file there with no folder row and gives the edit
    back at the page's name."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    _delete_project(db_uri=db_uri, project_id=project)

    down = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)

    assert down.returncode == 0, down.stdout + down.stderr
    assert _factory_head(home=factory_home) == [(LIBRARY_FOLDER_ROLLBACK_HEAD,)]
    assert _left_in(file.parent) == {file.name: words}


def test_the_delete_removes_a_page_cowork_made_in_the_folder_while_its_file_holds_an_earlier_version(
    factory_home, factory_work_item_project, tmp_path,
):
    """A save that never reached the file, kept pending while the page went to Archived, leaves the file at an
    earlier version of the page. Those bytes are Cowork's own, so the delete removes the file."""
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="source")
    file = folder / _row(db_uri=db_uri, page_id=page_id).path
    _pending(db_uri=db_uri, page_id=page_id, body=b"# source\n\nThe second version.\n")
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    assert file.read_bytes() == b"# source\n"

    assert _delete_archived(db_uri=db_uri) == 1

    assert not file.exists()
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_unlisted_files") == [(0,)]


def test_the_delete_removes_a_pages_file_in_the_stores_library_folder_whatever_it_holds(
    factory_home, factory_work_item_project,
):
    """The store's Library folder is Cowork's own, so the delete removes a page's file there even when someone
    edited it while the page sat archived."""
    db_uri = factory_home.db_uri
    page_id = _store_page(db_uri=db_uri, project_id=factory_work_item_project, kind="source")
    file = factory_home.home / "library" / factory_work_item_project / _row(db_uri=db_uri, page_id=page_id).path
    assert file.read_bytes() == b"# source\n"
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    _edit(file=file, body=b"# source\n\nAn edit in the store's folder.\n")

    assert _delete_archived(db_uri=db_uri) == 1

    assert not file.exists()
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_unlisted_files") == [(0,)]


def test_archived_alone_leaves_every_file_in_the_folder(factory_home, factory_work_item_project, tmp_path):
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    listed_id, listed_file = _listed(db_uri=db_uri, project_id=project, folder=folder, path=LISTED, body=b"mine")
    made_id = _store_page(db_uri=db_uri, project_id=project, kind="source")
    made_file = folder / _row(db_uri=db_uri, page_id=made_id).path
    before = {file: _fingerprint(file=file) for file in (listed_file, made_file)}

    for page_id in (listed_id, made_id):
        library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    # Nothing removes an archived page on a timer: a start leaves both pages and both files.
    write_path.dispose_engines()
    start.after_public_migrations(db_uri=db_uri)

    assert {file: _fingerprint(file=file) for file in before} == before
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages WHERE trashed_at IS NOT NULL") == [(2,)]
    assert library.page_watch_targets(db_uri=db_uri).pages == {}


# --- Images and Restore file -------------------------------------------------


@pytest.mark.usefixtures("handoff_held")
def test_a_listed_page_at_depth_shows_the_image_beside_it(factory_home, factory_work_item_project, tmp_path, library_api):
    db_uri = factory_home.db_uri
    folder = _own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    page_id, file = _listed(
        db_uri=db_uri, project_id=factory_work_item_project, folder=folder, path=LISTED, body=b"![chart](chart.png)\n",
    )
    (file.parent / "chart.png").write_bytes(PNG)

    # The window resolves ``chart.png`` against the page's own folder in the project's folder.
    image = f"{Path(LISTED).parent.as_posix()}/chart.png"
    response = library_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/files/{quote(image)}")

    assert (response.status_code, response.headers["content-type"], response.content) == (200, "image/png", PNG)
    beside_the_folder = library_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/files/chart.png")
    assert (beside_the_folder.status_code, beside_the_folder.json()) == (404, {"detail": "not_found"})


def test_a_missing_listed_file_reads_as_missing_and_restore_file_writes_the_head_back(
    factory_home, factory_work_item_project, tmp_path,
):
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path=LISTED, body=b"# Kept\n")
    # The user removes the file's folder, and the folder above it.
    (file.parent / file.name).unlink()
    file.parent.rmdir()
    file.parent.parent.rmdir()

    listed = library.list_pages(db_uri=db_uri, owner_user_id=OWNER, project_id=project)
    assert [(item.page_id, item.file_missing) for item in listed] == [(page_id, True)]
    detail = library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    assert (detail.file_state, detail.body_markdown) == ("missing", "# Kept\n")

    library.restore_page_file(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, confirmed=False)

    assert file.read_bytes() == b"# Kept\n"
    assert library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id).file_state == "ok"
    assert _versions(home=factory_home, page_id=page_id) == [(1, "external")]


def test_restore_file_never_replaces_a_file_that_lands_after_the_check(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """Restore file writes a missing file only where no name is by the
    rename, so a file the user's editor or a git checkout puts there after
    the check stays as it is."""
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path=LISTED, body=b"# Kept\n")
    file.unlink()
    check = library._capture_outside_edit

    def lands_after_the_check(**arguments):
        outside = check(**arguments)
        file.write_bytes(b"# The user's own words\n")
        return outside

    monkeypatch.setattr(library, "_capture_outside_edit", lands_after_the_check)
    with pytest.raises(LibraryError) as refused:
        library.restore_page_file(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, confirmed=False)

    assert refused.value.code == "page_file_unwritable"
    assert file.read_bytes() == b"# The user's own words\n"
    assert sorted(entry.name for entry in file.parent.iterdir()) == [file.name]


def _pending(*, db_uri: str, page_id: str, body: bytes) -> None:
    """Save the coordinator's next version of a page and leave it unpublished."""
    with write_transaction(db_uri=db_uri) as session:
        page = session.get(LibraryPageRow, page_id)
        library._save_version(
            session=session, page=page, body=body, actor=PageActor(kind="user", id=OWNER),
            base_version=page.head_version, at=datetime.now(UTC),
        )


def _lands_after_the_check(*, monkeypatch, file: Path, body: bytes) -> None:
    """Write ``body`` to ``file`` as an editor's save, right after the outside-change check under the writer lock."""
    check = library._capture_outside_edit

    def lands(**arguments):
        outside = check(**arguments)
        _edit(file=file, body=body)
        return outside

    monkeypatch.setattr(library, "_capture_outside_edit", lands)


@pytest.mark.parametrize("before", ["missing", "unchanged"])
def test_a_pending_publish_never_replaces_a_file_that_lands_or_changes_after_its_check(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, before,
):
    """A missing file is written only where no name is by the rename, and a
    file that held a stored version is read again right before the rename.
    Either way the user's words stay, the write waits, and the next check
    keeps them as an ``external`` version."""
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path="context.md", body=b"# Context\n")
    if before == "missing":
        file.unlink()
    _pending(db_uri=db_uri, page_id=page_id, body=b"# Context\n\nThe coordinator's line.\n")
    words = b"# Context\n\nThe user's own words.\n"
    with monkeypatch.context() as patch:
        _lands_after_the_check(monkeypatch=patch, file=file, body=words)
        library.publish_pending_page(db_uri=db_uri, page_id=page_id)

    assert file.read_bytes() == words
    assert _row(db_uri=db_uri, page_id=page_id).pending_version is not None
    assert library.check_page_file(db_uri=db_uri, page_id=page_id) == "kept"
    assert _versions(home=factory_home, page_id=page_id) == [(1, "external"), (2, "user"), (3, "external")]
    assert file.read_bytes() == words
    assert _row(db_uri=db_uri, page_id=page_id).pending_version is None


def test_restore_file_never_replaces_a_file_that_changes_after_the_check(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """With a pending write, Restore file writes the head over a file that
    holds a stored version, only while it still holds one right before the
    rename."""
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path=LISTED, body=b"# Kept\n")
    _pending(db_uri=db_uri, page_id=page_id, body=b"# Kept\n\nThe coordinator's line.\n")
    _lands_after_the_check(monkeypatch=monkeypatch, file=file, body=b"# The user's own words\n")

    with pytest.raises(LibraryError) as refused:
        library.restore_page_file(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, confirmed=False)

    assert refused.value.code == "page_file_unwritable"
    assert file.read_bytes() == b"# The user's own words\n"


def test_restore_file_never_makes_the_projects_folder_again(factory_home, factory_work_item_project, tmp_path):
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path=LISTED, body=b"# Kept\n")
    moved = folder.rename(tmp_path / "Moved notes")

    with pytest.raises(LibraryError) as refused:
        library.restore_page_file(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, confirmed=True)

    assert refused.value.code == "page_file_unwritable"
    assert not folder.exists()
    assert (moved / LISTED).read_bytes() == b"# Kept\n"


# --- The editor's save and the tray's joins ----------------------------------

#: A listed file below two folders of the project's own Library folder, which
#: no path in the store's Library folder (``<kind>/<name>``) can name.
AT_DEPTH = "reports/2026/x.md"


def _save(*, db_uri: str, page_id: str, base_version: int, markdown: str):
    """A save from the window's editor."""
    return library.save_page_version(
        db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, base_version=base_version, markdown=markdown,
        summary=None, save_id=str(uuid4()),
    )


@pytest.mark.parametrize("write", ["save", "restore"])
def test_a_save_or_a_restore_from_the_window_writes_a_listed_page_at_depth_in_the_projects_own_folder(
    factory_home, factory_work_item_project, tmp_path, write,
):
    """The editor's save and a version's restore check the page's file where
    every read and publish places it, in the project's own Library folder at
    the page's path, and the publish writes it there."""
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path=AT_DEPTH, body=b"# First\n")

    saved = _save(db_uri=db_uri, page_id=page_id, base_version=1, markdown="# Second\n")
    if write == "restore":
        saved = library.restore_page_version(
            db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, version=1, base_version=2, restore_id=str(uuid4()),
        )

    assert saved.version == (2 if write == "save" else 3)
    assert file.read_bytes() == (b"# Second\n" if write == "save" else b"# First\n")
    assert _row(db_uri=db_uri, page_id=page_id).pending_version is None
    assert not (library.store_library_folder(db_uri=db_uri) / project).exists()


@POSIX_ONLY
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes a read-only folder")
def test_a_save_from_the_window_refuses_a_read_only_folder_at_depth_in_the_projects_own_folder(
    factory_home, factory_work_item_project, tmp_path,
):
    """The editor's save checks the folder that holds the page's file in the
    project's own Library folder, so a folder the publish can't rename in
    refuses before any version is added."""
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path=AT_DEPTH, body=b"# First\n")
    file.parent.chmod(0o555)
    try:
        with pytest.raises(LibraryError) as refused:
            _save(db_uri=db_uri, page_id=page_id, base_version=1, markdown="# Second\n")
    finally:
        file.parent.chmod(0o755)

    assert refused.value.code == "page_file_read_only"
    assert _versions(home=factory_home, page_id=page_id) == [(1, "external")]
    assert file.read_bytes() == b"# First\n"


async def _publish_when_the_folder_returns(*, home, page_id: str, project: str, by: str) -> None:
    """Let ``by`` publish a page's pending write after its project's own
    Library folder came back: the running watch, an open, a list or the
    next start."""
    if by == "open":
        library.get_page(db_uri=home.db_uri, owner_user_id=OWNER, page_id=page_id)
    elif by == "list":
        library.list_pages(db_uri=home.db_uri, owner_user_id=OWNER, project_id=project)
    elif by == "start":
        library.recover_pending_pages(db_uri=home.db_uri)
    else:
        await _until(lambda: _row(db_uri=home.db_uri, page_id=page_id).pending_version is None, timeout=30)


@pytest.mark.asyncio
@pytest.mark.parametrize("by", ["watch", "open", "list", "start"])
async def test_a_save_while_the_projects_own_folder_is_unplugged_waits_and_publishes_once_it_is_back(
    watched_home, factory_work_item_project, tmp_path, by,
):
    """The project's own Library folder sits on a drive the user unplugged,
    so the folder and the drive's folder above it are gone. A save from the
    window keeps its version, which waits behind its pending marker, and
    neither the save nor an open while the drive is away makes a folder where
    the drive was. Once the drive is back, the running watch publishes the
    version, and so do an open, a list and the next start, over the file
    that still holds the version before it."""
    db_uri = watched_home.db_uri
    project = factory_work_item_project
    drive = tmp_path / "Work SSD"
    folder = drive / "Team notes"
    folder.mkdir(parents=True)
    _set_folder(db_uri=db_uri, project_id=project, folder=folder)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path=AT_DEPTH, body=b"# First\n")
    unplugged = drive.rename(tmp_path / "Work SSD, unplugged")
    watch = asyncio.create_task(library_watcher.watch_library(db_uri=db_uri)) if by == "watch" else None
    try:
        if watch is not None:
            await _until(lambda: db_uri in library_watcher._active, timeout=30)
            watcher = library_watcher._active[db_uri]
            await _until(lambda: file.parent in watcher.missing_page_folders, timeout=30)

        saved = _save(db_uri=db_uri, page_id=page_id, base_version=1, markdown="# Second\n")
        away = library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)

        assert (saved.version, away.version, away.body_markdown) == (2, 2, "# Second\n")
        assert _row(db_uri=db_uri, page_id=page_id).pending_version == 2
        assert not drive.exists()
        assert (unplugged / "Team notes" / AT_DEPTH).read_bytes() == b"# First\n"

        unplugged.rename(drive)
        await _publish_when_the_folder_returns(home=watched_home, page_id=page_id, project=project, by=by)
    finally:
        if watch is not None:
            watch.cancel()
            with suppress(asyncio.CancelledError):
                await watch

    assert file.read_bytes() == b"# Second\n"
    assert _row(db_uri=db_uri, page_id=page_id).pending_version is None
    assert _versions(home=watched_home, page_id=page_id) == [(1, "external"), (2, "user")]


@POSIX_ONLY
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes a read-only folder")
@pytest.mark.parametrize("write", ["save", "restore"])
@pytest.mark.parametrize("disk", ["read_only_mount_folder", "room_for_one_copy"])
def test_a_save_while_the_projects_own_folder_is_unplugged_checks_no_folder_above_it(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, write, disk,
):
    """The project's own Library folder sits on a drive the user unplugged,
    and the system removed the drive's mount point, so the nearest folder
    that exists is the one that held the mount, as ``/Volumes``. The publish
    never writes there, since Cowork never makes the project's own folder,
    so the window's save and restore keep their version as a pending write,
    as an agent's save does. They do so when that folder is read-only, as
    ``/Volumes`` is to the user, and when its disk, the store's, holds room
    for the store's copy of the body but not for a second one."""
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    mounts = tmp_path / "Volumes"
    drive = mounts / "Work SSD"
    folder = drive / "Team notes"
    folder.mkdir(parents=True)
    _set_folder(db_uri=db_uri, project_id=project, folder=folder)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path=AT_DEPTH, body=b"# First\n")
    if write == "restore":
        _save(db_uri=db_uri, page_id=page_id, base_version=1, markdown="# Second\n")
    body = b"# Second\n" if write == "save" else b"# First\n"
    real_usage = library.shutil.disk_usage

    def one_copy_free(path):
        return real_usage(path)._replace(free=len(body) + library._SAVE_DISK_MARGIN_BYTES + len(body) // 2)

    unplugged = drive.rename(tmp_path / "Work SSD, unplugged")
    if disk == "read_only_mount_folder":
        mounts.chmod(0o555)
    try:
        with monkeypatch.context() as patch:
            if disk == "room_for_one_copy":
                patch.setattr(library.shutil, "disk_usage", one_copy_free)
            if write == "save":
                saved = _save(db_uri=db_uri, page_id=page_id, base_version=1, markdown="# Second\n")
            else:
                saved = library.restore_page_version(
                    db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, version=1, base_version=2,
                    restore_id=str(uuid4()),
                )
    finally:
        mounts.chmod(0o755)

    assert saved.version == (2 if write == "save" else 3)
    assert _row(db_uri=db_uri, page_id=page_id).pending_version == saved.version
    assert not drive.exists()

    unplugged.rename(drive)
    library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)

    assert file.read_bytes() == body
    assert _row(db_uri=db_uri, page_id=page_id).pending_version is None


def test_the_tray_edit_step_join_finds_a_listed_page_at_depth_in_the_projects_own_folder(
    factory_home, factory_work_item_project, tmp_path,
):
    """The join at a recipient's Edit step names the page's file, and reads
    its digest, where the Library publishes it: in the project's own Library
    folder at the page's path."""
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path=AT_DEPTH, body=b"# First\n")

    with read_transaction(db_uri=db_uri) as session:
        page = session.get(LibraryPageRow, page_id)
        assert library.page_file_path(session=session, page=page) == file
        assert library.page_file_sha256(session=session, page=page) == hashlib.sha256(b"# First\n").hexdigest()


def test_an_outside_edit_of_a_listed_page_at_depth_joins_the_tray_by_its_file_in_the_projects_own_folder(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """The kept edit's tray join matches the recipient's Edit steps by the
    file the edit landed in, in the project's own Library folder at the
    page's path."""
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path=AT_DEPTH, body=b"# First\n")
    joined: list[Path] = []
    monkeypatch.setattr(
        library, "answer_sends_with_outside_edit", lambda **arguments: joined.append(arguments["file"]),
    )

    _edit(file=file, body=b"# First\n\nThe writer's line.\n")

    assert library.check_page_file(db_uri=db_uri, page_id=page_id) == "kept"
    assert joined == [file]
