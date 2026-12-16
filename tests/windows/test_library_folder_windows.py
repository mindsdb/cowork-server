"""Reads of a Library folder's pages through a junction, which need a real Windows runner."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from cowork.factory import library
from cowork.factory.library import folder_page_location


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
