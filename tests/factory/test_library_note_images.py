"""The pasted images a work item's description links, which every agent reads by absolute path.

``library.linked_image_files`` finds each image the note links that the project's Library ``images/`` holds as a
regular file, ``work_item_get`` answers them under ``note.images``, and ``library.agent_images_folder`` hands each
launch the project's ``images/`` to read, made when missing, and nothing when a link stands there.
"""

import logging
import os
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.library import (
    LibraryRoots, agent_images_folder, linked_image_files, note_image_files, store_library_folder,
)
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.write_path import read_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory.conftest import _set_folder
from tests.factory.test_work_item_note_append import member, note_item

caller = mcp.caller

PNG = "0123456789abcdef0123456789abcdef.png"
JPG = "fedcba9876543210fedcba9876543210.jpg"
GONE = "00000000000000000000000000000000.gif"
#: A work item's note, at the path every note has.
NOTE = "note/2026-12-17-fix-the-login-test-pg_0123456789abcdef0123456789abcdef.md"


def _image(folder: Path, name: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(b"\x89PNG")
    return folder / name


def test_a_linked_image_the_store_holds_is_found_and_a_missing_one_is_not(tmp_path):
    project = str(uuid4())
    roots = LibraryRoots(store=tmp_path / "library", folders={})
    images = tmp_path / "library" / project / "images"
    png, jpg = _image(images, PNG), _image(images, JPG)
    markdown = f"Fix the login test.\n![](../images/{JPG})\n![chart](../images/{PNG})\n![gone](../images/{GONE})\n"

    found = linked_image_files(roots=roots, project_id=project, page_path=NOTE, markdown=markdown)

    # In the order the text names them; the image the folder lacks is left out.
    assert found == (jpg, png)
    assert all(path.is_absolute() for path in found)
    assert linked_image_files(roots=roots, project_id=project, page_path=NOTE, markdown="No image.") == ()


@pytest.mark.parametrize("link", [
    f"../../images/{PNG}",  # out of the project's folder, into the store's
    f"images/{PNG}",  # a link the note's own folder would read, not the one a paste writes
    f"../images/../images/{PNG}",
    f"/images/{PNG}",
    f"https://example.test/../images/{PNG}",
])
def test_a_link_that_leaves_images_or_is_not_a_pastes_names_nothing(tmp_path, link):
    project = str(uuid4())
    roots = LibraryRoots(store=tmp_path / "library", folders={})
    _image(tmp_path / "library" / project / "images", PNG)
    _image(tmp_path / "library" / "images", PNG)

    assert linked_image_files(roots=roots, project_id=project, page_path=NOTE, markdown=f"![x]({link})") == ()


def test_a_store_folder_under_a_linked_folder_names_each_image_by_its_real_path(tmp_path):
    # The real path is the form the launch's read grant names (``agent_images_folder``), so a Claude Code tab's
    # Read rule matches the path the start line and ``work_item_get`` give the agent.
    project = str(uuid4())
    real = tmp_path / "real"
    png = _image(real / "library" / project / "images", PNG)
    (tmp_path / "linked").symlink_to(real, target_is_directory=True)
    roots = LibraryRoots(store=tmp_path / "linked" / "library", folders={})

    found = linked_image_files(roots=roots, project_id=project, page_path=NOTE, markdown=f"![](../images/{PNG})")

    assert found == (Path(os.path.realpath(png)),)


def test_a_link_in_images_or_in_place_of_it_is_no_image(tmp_path):
    project = str(uuid4())
    roots = LibraryRoots(store=tmp_path / "library", folders={})
    outside = _image(tmp_path / "outside", PNG)
    images = tmp_path / "library" / project / "images"
    images.mkdir(parents=True)
    (images / PNG).symlink_to(outside)
    markdown = f"![x](../images/{PNG})"

    assert linked_image_files(roots=roots, project_id=project, page_path=NOTE, markdown=markdown) == ()
    (images / PNG).unlink()
    images.rmdir()
    images.symlink_to(outside.parent, target_is_directory=True)
    assert linked_image_files(roots=roots, project_id=project, page_path=NOTE, markdown=markdown) == ()


def test_an_own_library_folder_with_a_space_holds_its_projects_images(tmp_path):
    project = str(uuid4())
    own = tmp_path / "Team Library"
    roots = LibraryRoots(store=tmp_path / "library", folders={UUID(project): own})
    png = _image(own / "images", PNG)
    _image(tmp_path / "library" / project / "images", JPG)
    markdown = f"![chart](../images/{PNG}) ![logs](../images/{JPG})"

    # Only the project's own folder counts once it has one.
    assert linked_image_files(roots=roots, project_id=project, page_path=NOTE, markdown=markdown) == (png,)


def test_a_tilde_library_folder_is_read_under_the_home_folder(tmp_path, monkeypatch, factory_home):
    run_factory_migrations(db_uri=factory_home.db_uri)
    user_home = tmp_path / "user"
    user_home.mkdir()
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("USERPROFILE", str(user_home))
    monkeypatch.setenv("COWORK_LIBRARY_DIR", "~/Factory Library")
    get_app_settings.cache_clear()
    project = str(uuid4())
    png = _image(user_home / "Factory Library" / project / "images", PNG)
    roots = LibraryRoots(store=store_library_folder(db_uri=factory_home.db_uri), folders={})

    assert linked_image_files(roots=roots, project_id=project, page_path=NOTE, markdown=f"![](../images/{PNG})") == (
        png,
    )
    folder = agent_images_folder(db_uri=factory_home.db_uri, project_id=project)
    assert folder == Path(os.path.realpath(png.parent))
    assert not Path("~").exists()


async def test_note_image_files_reads_the_notes_head(caller, factory_home, factory_work_item_project):
    images = store_library_folder(db_uri=factory_home.db_uri) / factory_work_item_project / "images"
    png = _image(images, PNG)
    item, _, _ = note_item(caller, factory_work_item_project, text=f"Fix it.\n![chart](../images/{PNG})\n")

    with read_transaction(db_uri=factory_home.db_uri) as db:
        assert note_image_files(session=db, page_id=item.notes_page_id) == (png,)
        assert note_image_files(session=db, page_id=None) == ()


async def test_work_item_get_names_each_image_the_description_links(caller, factory_home, factory_work_item_project):
    images = store_library_folder(db_uri=factory_home.db_uri) / factory_work_item_project / "images"
    png, jpg = _image(images, PNG), _image(images, JPG)
    text = f"Fix the login test.\n![](../images/{JPG})\n![chart](../images/{PNG})\n![gone](../images/{GONE})\n"
    item, scope, client = note_item(caller, factory_work_item_project, text=text)
    build = member(scope, "build", flow_agent="build", harness="claude_code", launch_mode="own_login")

    answer = await mcp.library_call(client, build, "work_item_get", work_item_id=item.id)

    assert answer["user_story"]["images"] == [str(jpg), str(png)]
    assert answer["user_story"]["markdown"] == text


async def test_work_item_get_leaves_images_out_of_a_note_that_links_none(caller, factory_work_item_project):
    item, scope, client = note_item(caller, factory_work_item_project, text="Fix the login test.")
    build = member(scope, "build", flow_agent="build", harness="claude_code", launch_mode="own_login")

    answer = await mcp.library_call(client, build, "work_item_get", work_item_id=item.id)

    assert "images" not in answer["user_story"]


def test_a_launch_gets_the_stores_images_folder_made_when_missing(factory_home):
    run_factory_migrations(db_uri=factory_home.db_uri)
    project = str(uuid4())

    folder = agent_images_folder(db_uri=factory_home.db_uri, project_id=project)

    images = store_library_folder(db_uri=factory_home.db_uri) / project / "images"
    assert folder == Path(os.path.realpath(images))
    assert images.is_dir() and not images.is_symlink()
    # A second launch finds it there.
    assert agent_images_folder(db_uri=factory_home.db_uri, project_id=project) == folder


def test_a_launch_gets_its_own_library_folders_images_folder(factory_home, factory_work_item_project, tmp_path):
    project = factory_work_item_project
    own = tmp_path / "Team Library"
    own.mkdir()
    _set_folder(db_uri=factory_home.db_uri, project_id=project, folder=own)

    assert agent_images_folder(db_uri=factory_home.db_uri, project_id=project) == Path(os.path.realpath(own / "images"))
    assert (own / "images").is_dir()


def test_a_link_at_images_or_an_away_own_folder_grants_nothing_and_warns(
    factory_home, factory_work_item_project, tmp_path, caplog,
):
    caplog.set_level(logging.WARNING)
    linked, away = str(uuid4()), factory_work_item_project
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    project = store_library_folder(db_uri=factory_home.db_uri) / linked
    project.mkdir(parents=True)
    (project / "images").symlink_to(elsewhere, target_is_directory=True)
    gone = tmp_path / "Unplugged Drive" / "Library"
    _set_folder(db_uri=factory_home.db_uri, project_id=away, folder=gone)

    assert agent_images_folder(db_uri=factory_home.db_uri, project_id=linked) is None
    assert agent_images_folder(db_uri=factory_home.db_uri, project_id=away) is None

    # Nothing was made through the link, and the folder Cowork never makes stays away.
    assert list(elsewhere.iterdir()) == []
    assert not gone.exists()
    events = [getattr(record, "event", None) for record in caplog.records]
    assert events.count("factory_library_images_not_granted") == 2
