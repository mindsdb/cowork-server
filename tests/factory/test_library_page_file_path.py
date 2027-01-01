"""A Library page's stored path names one bare file under its kind's folder."""

from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import pytest

from cowork.factory import library
from cowork.factory.models import LibraryPageRow

PROJECT = "3f2b8c1e-0d4a-4b7e-9c55-1a2b3c4d5e6f"
STORE = Path("/store/library")


def _row(*, path: str, kind: str = "user_story", project_id: str = PROJECT) -> LibraryPageRow:
    return LibraryPageRow(path=path, kind=kind, project_id=project_id)


def test_a_stored_path_gives_its_project_kind_and_name():
    location = library._store_page_location(store=STORE, page=_row(path="note/clock-drift.md"))
    assert location.folder.names == ("library", PROJECT, "note")
    assert location.name == "clock-drift.md"
    assert location.path() == STORE / PROJECT / "note" / "clock-drift.md"


@pytest.mark.parametrize(
    ("path", "kind", "project_id"),
    [
        pytest.param("note/../x.md", "user_story", PROJECT, id="dot-dot-name"),
        pytest.param("note/a/b.md", "user_story", PROJECT, id="three-parts"),
        pytest.param("clock-drift.md", "user_story", PROJECT, id="one-part"),
        pytest.param("/note/x.md", "user_story", PROJECT, id="absolute"),
        pytest.param("plan/x.md", "user_story", PROJECT, id="other-kinds-folder"),
        pytest.param("secrets/x.md", "secrets", PROJECT, id="unknown-kind"),
        pytest.param("note/..", "user_story", PROJECT, id="dot-dot-file"),
        pytest.param("note/a\\b.md", "user_story", PROJECT, id="backslash"),
        pytest.param("note/x.md", "user_story", "..", id="dot-dot-project"),
        pytest.param("note/x.md", "user_story", "a/b", id="separator-in-project"),
    ],
)
def test_a_stored_path_outside_its_folder_is_refused(path, kind, project_id):
    with pytest.raises(library.PageLocationError, match="invalid stored Library file path"):
        library._store_page_location(store=STORE, page=_row(path=path, kind=kind, project_id=project_id))


@pytest.mark.parametrize("slug", ["resume-card", "a-resume-page"])
def test_resume_file_uses_the_page_identity_and_original_title(slug, tmp_path):
    """A resume card's file is the name its identity makes, in the store's
    Library folder and in a project's own Library folder alike."""
    page_id = "pg_" + "1" * 32
    day = datetime(2026, 12, 12, tzinfo=UTC)
    filename = f"2026-12-12-{slug}-{page_id}.md"
    page = LibraryPageRow(project_id=PROJECT, kind="resume", page_id=page_id, title="New display title",
                          created_at=day, path="resume/" + filename)
    own = library.LibraryRoots(store=STORE, folders={UUID(PROJECT): tmp_path / "notes"})
    assert library._store_page_location(store=STORE, page=page).path() == STORE / PROJECT / "resume" / filename
    assert library.page_location(roots=own, page=page).path() == tmp_path / "notes" / "resume" / filename
    page.page_id = "pg_" + "3" * 32
    with pytest.raises(library.PageLocationError, match="identity"):
        library._store_page_location(store=STORE, page=page)
    with pytest.raises(library.PageLocationError, match="identity"):
        library.page_location(roots=own, page=page)
