"""Reads of a Library folder's pages through a junction, and the stamps of its files, which need a real Windows
runner."""

from __future__ import annotations

import os
from pathlib import Path
from uuid import UUID

import pytest

from cowork.factory import library, library_folder
from cowork.factory.library import folder_page_location
from tests.factory.conftest import (
    factory_database_template as factory_database_template,
    factory_db_uri as factory_db_uri,
    factory_home as factory_home,
    factory_work_item_project as factory_work_item_project,
    migrated_factory_database as migrated_factory_database,
)
from tests.factory.test_library_own_folder_files import _own_folder
from tests.factory.test_library_project_folder import OWNER


def _junction(*, link: Path, target: Path) -> None:
    import _winapi

    _winapi.CreateJunction(str(target), str(link))


def _read(*, folder: Path, path: str) -> library.NamedFileSnapshot:
    """A page's file as the Library reads it: from the Library folder's parent, following links there, then the
    Library folder and each folder below it, following none."""
    return library._page_snapshot(location=folder_page_location(folder=folder, path=path))


@pytest.mark.skipif(os.name != "nt", reason="junctions are Windows'")
@pytest.mark.parametrize("junction", ["the-parent", "a-folder-above-the-parent"])
def test_on_windows_a_library_folder_below_a_junction_reads_its_pages(tmp_path, junction):
    """A Library folder at ``C:\\work\\notes``, where ``C:\\work`` is a junction to another drive, or where a folder
    above ``C:\\work`` is one, reads its pages as POSIX reads a folder below a link."""
    real = tmp_path / "real"
    (real / "work" / "notes" / "Reports").mkdir(parents=True)
    (real / "work" / "notes" / "Reports" / "q4.md").write_bytes(b"# Q4\n")
    if junction == "the-parent":
        _junction(link=tmp_path / "work", target=real / "work")
        folder = tmp_path / "work" / "notes"
    else:
        _junction(link=tmp_path / "drive", target=real)
        folder = tmp_path / "drive" / "work" / "notes"

    assert _read(folder=folder, path="Reports/q4.md").body == b"# Q4\n"


@pytest.mark.skipif(os.name != "nt", reason="junctions are Windows'")
def test_on_windows_a_junction_below_the_library_folder_still_reads_as_a_link(tmp_path):
    """A junction inside the Library folder could lead its page reads anywhere. Its reparse tag stands for another
    path, as a cloud placeholder's doesn't, so the page reads as a link."""
    notes = tmp_path / "notes"
    notes.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "q4.md").write_bytes(b"# Not the person's notes\n")
    _junction(link=notes / "Reports", target=elsewhere)

    assert _read(folder=notes, path="Reports/q4.md").body == "link"


@pytest.mark.skipif(os.name != "nt", reason="Windows' file ids")
def test_on_windows_the_walks_stamp_of_a_file_is_the_watchers(tmp_path):
    """The listing keeps the walk's stamp of each file, and the watcher's first look compares its own stamp of the
    file with it. A scanned entry's stat on Windows comes from the folder's listing, with no file id, so the walk
    stamps each file by its name, as the watcher does, and the two match."""
    notes = tmp_path / "notes"
    (notes / "Reports").mkdir(parents=True)
    (notes / "Reports" / "q4.md").write_bytes(b"# Q4\n")

    walked = {file.path: file.stamp for file in library_folder.walk_library_folder(folder=notes).files}

    watched = library._page_file_stamp(location=folder_page_location(folder=notes, path="Reports/q4.md"))
    assert walked == {"Reports/q4.md": watched}
    assert watched is not None and watched.inode != 0


@pytest.mark.skipif(os.name != "nt", reason="junctions are Windows'")
def test_on_windows_an_unread_page_below_a_junction_answers_page_file_link_at_its_first_open(
    tmp_path, factory_home, factory_work_item_project,
):
    """The listing read no file, so a page whose folder became a junction since has no version, and its first
    open reads the file as a link: it keeps nothing and refuses with ``page_file_link``."""
    notes = _own_folder(db_uri=factory_home.db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    (notes / "Reports").mkdir()
    (notes / "Reports" / "q4.md").write_bytes(b"# Q4\n")
    library_folder.list_library_folder(
        db_uri=factory_home.db_uri, project_id=UUID(factory_work_item_project), owner_user_id=OWNER,
    )
    (page_id,) = (row[0] for row in factory_home.rows(sql="SELECT page_id FROM library_pages WHERE path = 'Reports/q4.md'"))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "q4.md").write_bytes(b"# Not the person's notes\n")
    (notes / "Reports" / "q4.md").unlink()
    (notes / "Reports").rmdir()
    _junction(link=notes / "Reports", target=elsewhere)

    with pytest.raises(library.LibraryError, match="page_file_link"):
        library.get_page(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=page_id)
    assert factory_home.rows(sql="SELECT head_version FROM library_pages WHERE page_id = ?", parameters=(page_id,)) == [
        (0,),
    ]
