"""A Library page's stored path names one bare file under its kind's folder."""

from pathlib import Path

import pytest

from cowork.factory import library
from cowork.factory.models import LibraryPageRow

PROJECT = "3f2b8c1e-0d4a-4b7e-9c55-1a2b3c4d5e6f"
STORE = Path("/store/library")


def _row(*, path: str, kind: str = "note", project_id: str = PROJECT) -> LibraryPageRow:
    return LibraryPageRow(path=path, kind=kind, project_id=project_id)


def test_a_stored_path_gives_its_project_kind_and_name():
    location = library._store_page_location(store=STORE, page=_row(path="note/clock-drift.md"))
    assert location.folder.names == ("library", PROJECT, "note")
    assert location.name == "clock-drift.md"
    assert location.path() == STORE / PROJECT / "note" / "clock-drift.md"


@pytest.mark.parametrize(
    ("path", "kind", "project_id"),
    [
        pytest.param("note/../x.md", "note", PROJECT, id="dot-dot-name"),
        pytest.param("note/a/b.md", "note", PROJECT, id="three-parts"),
        pytest.param("clock-drift.md", "note", PROJECT, id="one-part"),
        pytest.param("/note/x.md", "note", PROJECT, id="absolute"),
        pytest.param("plan/x.md", "note", PROJECT, id="other-kinds-folder"),
        pytest.param("secrets/x.md", "secrets", PROJECT, id="unknown-kind"),
        pytest.param("note/..", "note", PROJECT, id="dot-dot-file"),
        pytest.param("note/a\\b.md", "note", PROJECT, id="backslash"),
        pytest.param("note/x.md", "note", "..", id="dot-dot-project"),
        pytest.param("note/x.md", "note", "a/b", id="separator-in-project"),
    ],
)
def test_a_stored_path_outside_its_folder_is_refused(path, kind, project_id):
    with pytest.raises(library.PageLocationError, match="invalid stored Library file path"):
        library._store_page_location(store=STORE, page=_row(path=path, kind=kind, project_id=project_id))
