"""A project's own Library folder after the listing: the watcher watches each
folder that holds a page, at any depth; the purge keeps a listed file byte for
byte; and images and Restore file resolve against the folder."""

import asyncio
import hashlib
import logging
import os
import sys
import unicodedata
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import quote
from uuid import UUID, uuid4

import pytest

from cowork.common import paths
from cowork.factory import library, library_purge, library_watcher
from cowork.factory.contract import FACTORY_LIBRARY_PAGES_PATH
from cowork.factory.library import LibraryError
from cowork.factory.library_contracts import TRASH_RETENTION, PageActor, path_key
from cowork.factory.library_folder import list_library_folder
from cowork.factory.models import LibraryPageRow
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_library_project_folder import (
    LISTED,
    OWNER,
    PNG,
    _list_file,
    _put,
    _row,
    _set_folder,
    _store_page,
)
from tests.factory.test_library_watcher import _configured, _running, _until

Change = library_watcher.Change
POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="links and permission bits on POSIX")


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
    """What a purge that rewrote or replaced the file would change: its bytes' sha256, its inode and its mtime."""
    info = os.lstat(file)
    return hashlib.sha256(file.read_bytes()).hexdigest(), info.st_ino, info.st_mtime_ns


def _past_retention() -> datetime:
    return datetime.now(UTC) + TRASH_RETENTION + timedelta(days=1)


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


# --- The purge and the Trash -------------------------------------------------


def test_the_purge_keeps_a_listed_file_byte_for_byte_and_no_later_listing_lists_it_again(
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

    assert library_purge.purge_trash(db_uri=db_uri, now=_past_retention()) == 1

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
def test_the_purge_of_a_listed_page_whose_folder_it_cant_read_still_purges_it_and_keeps_the_file(
    factory_home, factory_work_item_project, tmp_path, caplog, broken,
):
    """A listed page's purge removes nothing of the user's, so a folder it
    can't open, now behind a link or one the sidecar may not read, holds no
    temporary copy it can reach. A page Cowork made in such a folder still
    waits for the next purge, since its file is Cowork's to remove."""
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
            purged = library_purge.purge_trash(db_uri=db_uri, now=_past_retention())
    finally:
        if broken == "unreadable":
            for broken_folder in broken_folders:
                broken_folder.chmod(0o755)

    assert purged == 1
    assert factory_home.rows(sql="SELECT page_id FROM library_pages") == [(made_id,)]
    assert factory_home.rows(sql="SELECT path FROM library_unlisted_files") == [("reports/a.md",)]
    assert kept.read_bytes() == b"# A\n"
    assert [
        (record.event, record.page_id) for record in caplog.records
        if record.name == library_purge.__name__ and record.event == "factory_library_purge_copies_unreachable"
    ] == [("factory_library_purge_copies_unreachable", listed_id)]


def test_the_purge_of_a_page_cowork_made_in_the_folder_removes_its_file(
    factory_home, factory_work_item_project, tmp_path,
):
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="source")
    file = folder / _row(db_uri=db_uri, page_id=page_id).path
    assert file.read_bytes() == b"# source\n"
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)

    assert library_purge.purge_trash(db_uri=db_uri, now=_past_retention()) == 1

    assert not file.exists()
    assert file.parent.is_dir()
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_unlisted_files") == [(0,)]


def test_the_trash_alone_leaves_every_file_in_the_folder(factory_home, factory_work_item_project, tmp_path):
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    listed_id, listed_file = _listed(db_uri=db_uri, project_id=project, folder=folder, path=LISTED, body=b"mine")
    made_id = _store_page(db_uri=db_uri, project_id=project, kind="source")
    made_file = folder / _row(db_uri=db_uri, page_id=made_id).path
    before = {file: _fingerprint(file=file) for file in (listed_file, made_file)}

    for page_id in (listed_id, made_id):
        library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    # Not yet due: the purge leaves both.
    assert library_purge.purge_trash(db_uri=db_uri) == 0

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
