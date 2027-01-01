"""Archive and Delete for good in a project's own Library folder."""

import errno
import logging
import os
import shutil
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest

from cowork.common import paths
from cowork.factory import library, library_purge, start, write_path
from cowork.factory.contract import FACTORY_LIBRARY_PAGES_PATH
from cowork.factory.library_contracts import PageActor, path_key
from cowork.factory.library_folder import list_library_folder
from cowork.factory.models import LibraryPageRow
from cowork.factory.write_path import write_transaction
from tests.factory.conftest import _set_folder
from tests.factory.library_own_folder_deletes import (
    _archived_page_in_own_folder,
    _delete_refusal,
    _fingerprint,
    _left_in,
    _logged,
    _marker,
)
from tests.factory.test_library_own_folder_files import POSIX_ONLY, _edit, _listed, _own_folder, _pending, _save, _versions
from tests.factory.test_library_project_folder import LISTED, OWNER, _delete_archived, _keeps_file, _row, _store_page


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
    assert list_library_folder(db_uri=db_uri, project_id=UUID(project), owner_user_id=OWNER).listed == 0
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
    assert list_library_folder(db_uri=db_uri, project_id=UUID(project), owner_user_id=OWNER).listed == 0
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
    assert list_library_folder(db_uri=db_uri, project_id=UUID(project), owner_user_id=OWNER).listed == 0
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


@pytest.mark.parametrize("saved", [False, True])
def test_the_delete_keeps_a_listed_file_byte_for_byte_and_no_later_listing_lists_it_again(
    factory_home, factory_work_item_project, tmp_path, saved,
):
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path=LISTED, body=b"# Committed\n")
    leftover = file.with_name(f"{paths._staged_copy_prefix(file.name)}{uuid4().hex[:16]}.tmp")
    if saved:
        # Only a user or session version identifies a staged copy as Cowork's.
        _save(db_uri=db_uri, page_id=page_id, base_version=1, markdown="# Saved in the window\n")
        leftover.write_bytes(file.read_bytes())
    before = _fingerprint(file=file)
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)

    assert _delete_archived(db_uri=db_uri) == 1

    assert _fingerprint(file=file) == before
    assert not leftover.exists()
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages") == [(0,)]
    assert factory_home.rows(sql="SELECT project_id, path_key, path FROM library_unlisted_files") == [
        (project, path_key(path=LISTED), LISTED),
    ]
    assert list_library_folder(db_uri=db_uri, project_id=UUID(project), owner_user_id=OWNER).listed == 0
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages") == [(0,)]
    assert _fingerprint(file=file) == before


@POSIX_ONLY
@pytest.mark.parametrize("broken", ["link", "unreadable"])
def test_the_delete_of_a_listed_page_whose_folder_it_cant_read_still_deletes_it_and_keeps_the_file(
    factory_home, factory_work_item_project, tmp_path, caplog, broken,
):
    """A listed page's delete removes nothing of the user's, so a folder it
    can't open, now behind a link or one the sidecar may not read, holds no
    temporary copy it can reach. A page Cowork made in such a folder goes the
    same way: the list can't tell what its file holds, so its dialog says
    the file stays, and the delete keeps it and records its path."""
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
        made_kept = tmp_path / "moved 1" / made_file.name
    else:
        for broken_folder in broken_folders:
            broken_folder.chmod(0o000)
        kept = file
        made_kept = made_file
    made_body = None if broken == "unreadable" else made_kept.read_bytes()
    try:
        with caplog.at_level(logging.WARNING, logger=library_purge.__name__):
            assert _keeps_file(db_uri=db_uri, page_id=made_id) is True
            deleted = _delete_archived(db_uri=db_uri)
    finally:
        if broken == "unreadable":
            for broken_folder in broken_folders:
                broken_folder.chmod(0o755)

    assert deleted == 2
    assert factory_home.rows(sql="SELECT page_id FROM library_pages") == []
    assert sorted(factory_home.rows(sql="SELECT path FROM library_unlisted_files")) == sorted(
        [("reports/a.md",), (made_file.relative_to(folder).as_posix(),)]
    )
    assert kept.read_bytes() == b"# A\n"
    assert made_kept.is_file()
    if made_body is not None:
        assert made_kept.read_bytes() == made_body
    assert sorted(
        (record.event, record.page_id) for record in caplog.records
        if record.name == library_purge.__name__ and record.event == "factory_library_delete_copies_unreachable"
    ) == sorted([
        ("factory_library_delete_copies_unreachable", listed_id), ("factory_library_delete_copies_unreachable", made_id),
    ])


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
    # Force the check to run with a stale dialog. A fresh list would see the edit and skip the move entirely.
    hooked = "_remove_if_stored" if when == "after-the-scan" else "_settle_set_aside"
    original = getattr(library_purge, hooked)

    def renamed_meanwhile(**kwargs):
        assert file.exists() == (when == "after-the-scan")
        file.parent.rename(renamed)
        return original(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(library_purge, hooked, renamed_meanwhile)
        assert _delete_refusal(db_uri=db_uri, page_id=page_id, keep_file=False) == "page_file_kept"

    assert _left_in(renamed) == {file.name: words}
    # Only startup may search a renamed folder for the marker's file before the next delete.
    library.recover_pending_pages(db_uri=db_uri)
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


# --- Which files the delete may remove ----------------------------------------


def _save_as(*, db_uri: str, page_id: str, body: bytes, actor: PageActor) -> None:
    """Store ``body`` as the page's new head by ``actor`` and publish its file, as that writer's save does."""
    with write_transaction(db_uri=db_uri) as session:
        page = session.get(LibraryPageRow, page_id)
        library._save_version(
            session=session, page=page, body=body, actor=actor, base_version=page.head_version, at=datetime.now(UTC),
        )
    library.publish_pending_page(db_uri=db_uri, page_id=page_id)


@pytest.mark.parametrize("writer", ["external", "auto", "session", "user"])
def test_a_file_that_holds_only_an_outside_edit_cowork_kept_stays_after_the_delete(
    factory_home, factory_work_item_project, tmp_path, writer,
):
    """A page Cowork made in the project's own Library folder, whose file holds its newest version. An outside edit
    the person made while the page was listed, which reading the page kept as an ``external`` version, is text
    Cowork never wrote: the Delete dialog says the file stays, a delete told the file goes refuses with
    ``page_file_kept``, and the delete the dialog then sends keeps the file byte for byte and records its path. A
    match on an automatic log entry alone also keeps the file. A session or user save lets it go."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="source")
    path = _row(db_uri=db_uri, page_id=page_id).path
    file = folder / path
    words = b"# source\n\nThe newest words, by this writer.\n"
    if writer == "external":
        _edit(file=file, body=words)
        library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    else:
        _save_as(db_uri=db_uri, page_id=page_id, body=words, actor=PageActor(kind=writer, id=None))
    assert _versions(home=factory_home, page_id=page_id) == [(1, "user"), (2, writer)]
    assert file.read_bytes() == words
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)

    kept = writer in {"external", "auto"}
    assert _keeps_file(db_uri=db_uri, page_id=page_id) is kept
    if kept:
        assert _delete_refusal(db_uri=db_uri, page_id=page_id, keep_file=False) == "page_file_kept"
        assert _left_in(file.parent) == {file.name: words}
        assert _marker(db_uri=db_uri, page_id=page_id) is None
    assert _delete_refusal(db_uri=db_uri, page_id=page_id) is None

    assert _left_in(file.parent) == ({file.name: words} if kept else {})
    assert factory_home.rows(sql="SELECT path FROM library_unlisted_files") == (
        [(path,)] if kept else []
    )


@POSIX_ONLY
@pytest.mark.parametrize("broken", ["mode-000", "eio", "file-gone", "kind-folder-gone"])
def test_the_list_says_a_file_it_cant_read_stays_and_the_delete_keeps_it(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, broken,
):
    """The Delete dialog says what the delete does with a page's file. A file the list can't read, as one with mode
    000 or one on a drive that answers EIO, may hold anything, so the dialog says it stays, and the delete keeps it
    and records its path. A file that isn't there, or whose kind folder the person deleted, leaves nothing behind, so
    the dialog says it goes."""
    if broken == "mode-000" and os.geteuid() == 0:
        pytest.skip("permission bits stop only a sidecar that doesn't run as root")
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    path = _row(db_uri=db_uri, page_id=page_id).path
    if broken == "mode-000":
        file.chmod(0)
    elif broken == "eio":
        def failing_drive(**_arguments):
            raise OSError(errno.EIO, "Input/output error")

        monkeypatch.setattr(library_purge, "_listed_file_digest", failing_drive)
    elif broken == "file-gone":
        file.unlink()
    else:
        shutil.rmtree(file.parent)
    stays = broken in ("mode-000", "eio")
    try:
        assert _keeps_file(db_uri=db_uri, page_id=page_id) is stays
        assert _delete_refusal(db_uri=db_uri, page_id=page_id) is None
    finally:
        if file.exists():
            file.chmod(0o644)

    assert _row(db_uri=db_uri, page_id=page_id) is None
    assert file.exists() is stays
    if stays:
        assert file.read_bytes() == b"# source\n"
    assert factory_home.rows(sql="SELECT path FROM library_unlisted_files") == ([(path,)] if stays else [])


@pytest.mark.parametrize("held", ["edit", "version"])
def test_a_put_back_keeps_the_spelling_the_person_gave_the_file(
    factory_home, factory_work_item_project, tmp_path, held,
):
    """On a volume that folds case, such as APFS by default, the person renames the page's file to another case.
    The delete opens it by its stored name all the same, and a file it keeps goes back under the spelling the person
    gave it, not the stored one. A file that holds a version Cowork wrote goes."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    respelled = file.with_name(file.name.upper())
    if not respelled.exists():
        pytest.skip("the test's folder tells names apart by case")
    file.rename(respelled)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    if held == "edit":
        _edit(file=respelled, body=words)

    assert _delete_refusal(db_uri=db_uri, page_id=page_id, keep_file=False) == (
        "page_file_kept" if held == "edit" else None
    )

    assert sorted(entry.name for entry in file.parent.iterdir()) == ([respelled.name] if held == "edit" else [])
    if held == "edit":
        assert respelled.read_bytes() == words


def test_a_delete_leaves_a_name_like_an_earlier_builds_temporary_copy_in_the_persons_folder(
    factory_home, factory_work_item_project, tmp_path,
):
    """An earlier build named its temporary copy ``.<name>.<32 hex>.tmp``, but only ever in the store's Library
    folder, so in a project's own Library folder such a name is the person's and stays. A temporary copy this build
    names goes."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    theirs = file.with_name(f".{file.name}.{uuid4().hex}.tmp")
    theirs.write_bytes(b"The person's own file.\n")
    staged = file.with_name(f"{paths._staged_copy_prefix(file.name)}{'0' * 16}.tmp")
    staged.write_bytes(b"# source\n")

    assert _delete_archived(db_uri=db_uri) == 1

    assert _left_in(file.parent) == {theirs.name: b"The person's own file.\n"}
