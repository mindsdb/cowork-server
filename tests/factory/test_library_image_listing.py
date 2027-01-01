"""A project's image pages across listings, a Save's second walk and a listed file with two names."""

import os

import pytest

from cowork.factory import library_folder, library_purge
from cowork.factory.library_folder_runs import wait_for_library_folder_run
from tests.factory.test_library_folder import (  # noqa: F401  (fixtures)
    _look,
    _pages,
    _paste,
    _path,
    folder_api,
    notes,
)
from tests.factory.test_library_folder_runs import WAIT, _Hold
from tests.factory.test_library_image_files import _file_response, _url, listed  # noqa: F401  (fixture)
from tests.factory.test_library_page_files import PNG
from tests.factory.test_library_project_folder import _put, _store_page
from tests.factory.test_library_unread_pages import _stamp


def test_missing_and_archived_images_keep_their_places_across_listings(
    *, listed, folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    project = factory_work_item_project
    monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_IMAGE_LIMIT", 2)
    monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_FILE_LIMIT", 1)
    ids = listed({"a.png": PNG, "b.png": PNG})
    assert folder_api.delete(_url(ids["b.png"])).status_code == 204
    _put(folder=notes, path="plan.md", body=b"# Plan\n")
    image = notes / "a.png"
    for index, name in enumerate(("first.png", "second.png")):
        image = image.rename(notes / name)
        look = _look(folder_api, project_id=project).json()
        assert (look["listed"], look["unlisted_files"], look["skipped_files"]) == (
            1 if index == 0 else 0, 1, [{"path": name, "reason": "too_many_images"}],
        )
    library_folder.list_library_folders_at_start(db_uri=factory_home.db_uri)
    assert folder_api.post(f"{_url(ids['b.png'])}/restore").status_code == 204
    _put(folder=notes, path="a.png", body=PNG)
    assert _look(folder_api, project_id=project).json()["skipped_files"] == [
        {"path": "second.png", "reason": "too_many_images"},
    ]
    pages = _pages(db_uri=factory_home.db_uri, project_id=project)
    assert pages.pop("plan.md").kind == "source"
    assert {path: page.page_id for path, page in pages.items()} == ids


def test_an_image_left_unlisted_by_delete_takes_no_place_even_when_the_walk_finds_it_first(
    *, listed, folder_api, factory_work_item_project, monkeypatch,
):
    monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_IMAGE_LIMIT", 1)
    page_id = listed({"first.png": PNG})["first.png"]
    assert folder_api.delete(_url(page_id)).status_code == 204
    assert folder_api.post(f"{_url(page_id)}/delete", json={"keep_file": True}).status_code == 204

    assert set(listed({"later/new.png": PNG})) == {"later/new.png"}
    assert _look(folder_api, project_id=factory_work_item_project).json()["unlisted_files"] == 0


@pytest.mark.parametrize("with_note", [False, True])
def test_ignoring_a_folder_releases_only_the_removed_images_and_scans_only_for_a_notes_temporary_files(
    *, listed, folder_api, factory_work_item_project, notes, monkeypatch, with_note,
):
    files = {f"shots/{i}.png": PNG for i in range(12)}
    monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_IMAGE_LIMIT", len(files))
    note = {"shots/plan.md": b"# Plan\n"} if with_note else {}
    ids = listed({**files, **note})
    archived = ids["shots/0.png"]
    assert folder_api.delete(_url(archived)).status_code == 204
    stamps = {path: _stamp(notes / path) for path in files}
    for i in range(len(files)):
        _put(folder=notes, path=f"new/{i}.png", body=PNG)
    _put(folder=notes, path=".gitignore", body=b"shots/\n")
    scans, syncs = [], []
    scan, sync = library_purge.dir_scandir, library_purge.dir_fsync

    def scanning(folder):
        scans.append(folder)
        return scan(folder)

    def syncing(folder):
        syncs.append(folder)
        return sync(folder)

    with monkeypatch.context() as patch:
        patch.setattr(library_purge, "dir_scandir", scanning)
        patch.setattr(library_purge, "dir_fsync", syncing)
        look = _look(folder_api, project_id=factory_work_item_project).json()
    assert (len(scans), len(syncs)) == ((1, 1) if with_note else (0, 0))
    assert (look["listed"], look["unlisted_files"]) == (len(files) - 1, 1)
    assert look["skipped_files"][0]["reason"] == "too_many_images"
    assert {path: _stamp(notes / path) for path in files} == stamps
    assert {path: (notes / path).read_bytes() for path in ids} == {**files, **note}

    pages = listed({".gitignore": b"new/\n"})
    assert set(pages) == set(ids)
    assert pages["shots/0.png"] == archived
    assert set(pages.values()) & set(ids.values()) == {archived}


def test_a_save_that_copied_a_paste_reports_its_second_walk_even_if_it_fails(
    *, folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    db_uri, project = factory_home.db_uri, factory_work_item_project
    pasted = _paste(folder_api, page_id=_store_page(db_uri=db_uri, project_id=project), data=PNG)
    _put(folder=notes, path="plan.md", body=b"# Plan\n")
    path = _path(project_id=project)
    second = _Hold()
    walk = library_folder.walk_library_folder

    def fail_after_the_copy(**options):
        if (notes / pasted["path"]).exists():
            second.wait()
            raise library_folder.LibraryFolderError(code="library_folder_unreadable")
        return walk(**options)

    with monkeypatch.context() as patch:
        patch.setattr(library_folder, "walk_library_folder", fail_after_the_copy)
        try:
            assert folder_api.patch(path, json={"folder": str(notes)}).status_code == 200
            second.until_reached()
            run = folder_api.get(path).json()["run"]
        finally:
            second.go.set()
        failed = wait_for_library_folder_run(db_uri=db_uri, project_id=project, timeout=WAIT)
    assert (run["phase"], run["total"], run["found"]) == ("finding", None, 0)
    assert failed is not None
    assert (failed.phase, failed.failed_in, failed.reason) == ("failed", "finding", "library_folder_unreadable")
    again = _look(folder_api, project_id=project).json()["run"]
    assert (again["phase"], again["total"], again["listed"]) == ("listed", 2, 2)


@pytest.mark.skipif(os.name != "posix", reason="hard links on a POSIX volume")
def test_a_regular_image_with_two_names_opens_only_at_its_own_listed_path(
    *, listed, folder_api, notes,
):
    _put(folder=notes, path="one.png", body=PNG)
    os.link(notes / "one.png", notes / "two.png")
    pages = listed({"plan.md": b"![Picture](one.png)\n"})
    for name, other in (("one.png", "two.png"), ("two.png", "one.png")):
        own = _file_response(folder_api, page_id=pages[name], path=name)
        assert (own.status_code, own.content) == (200, PNG)
        assert _file_response(folder_api, page_id=pages[name], path=other).status_code == 404
        assert _file_response(folder_api, page_id=pages["plan.md"], path=name).status_code == 404
