"""A failed return must leave a reused personal project as it found it."""
import errno
from pathlib import Path

import pytest

from cowork.models.project import Project
from cowork.services import artifact_identity
from cowork.services.artifact_move import FolderMoveRefused, move_pinned_folder, pinned_artifact_roots


@pytest.fixture
def projects(tmp_path):
    source = Project(name="shared", path=str(tmp_path / "shared"))
    dest = Project(name="personal", path=str(tmp_path / "personal"))
    (Path(source.path) / ".anton" / "artifacts").mkdir(parents=True)
    Path(dest.path).mkdir()
    return source, dest


@pytest.mark.parametrize("existing", ["", ".anton", ".anton/artifacts"])
def test_missing_artifact_leaves_only_preexisting_directories(projects, existing):
    source, dest = projects
    base = Path(dest.path)
    (base / existing).mkdir(parents=True, exist_ok=True)
    before = set(base.rglob("*"))

    with pytest.raises(FileNotFoundError):
        with pinned_artifact_roots(source=source, dest=dest) as roots:
            move_pinned_folder(
                source=roots.source, name="gone", dest=roots.dest, names=["gone"], across_volumes=False
            )

    assert set(base.rglob("*")) == before


@pytest.mark.parametrize("level", [".anton", ".anton/artifacts"])
def test_a_new_directory_can_be_undone_even_if_it_cannot_be_opened(projects, monkeypatch, level):
    source, dest = projects
    base = Path(dest.path)
    real_open = artifact_identity.open_pinned_child

    def refuse(parent, name):
        if parent.path / name == base / level:
            raise OSError(errno.EIO, "Cannot open the new directory")
        return real_open(parent, name)

    monkeypatch.setattr(artifact_identity, "open_pinned_child", refuse)
    with pytest.raises(OSError) as failure:
        with pinned_artifact_roots(source=source, dest=dest):
            pytest.fail("opened an unreadable destination")

    assert failure.value.errno == errno.EIO
    assert list(base.iterdir()) == []


@pytest.mark.parametrize("change", ["occupied", "replaced"])
def test_failure_preserves_an_occupied_or_replaced_destination(projects, change):
    source, dest = projects
    artifacts = Path(dest.path) / ".anton" / "artifacts"
    with pytest.raises(OSError, match="move failed"):
        with pinned_artifact_roots(source=source, dest=dest):
            if change == "occupied":
                (artifacts / "notes").write_text("keep")
            else:
                artifacts.rename(artifacts.with_name("original"))
                artifacts.mkdir()
            raise OSError(errno.EIO, "move failed")

    assert artifacts.is_dir()
    if change == "occupied":
        assert (artifacts / "notes").read_text() == "keep"


def test_move_never_recreates_a_deleted_project_directory(projects):
    source, dest = projects
    base = Path(dest.path)
    base.rmdir()

    with pytest.raises(FolderMoveRefused):
        with pinned_artifact_roots(source=source, dest=dest):
            pytest.fail("opened a deleted project")

    assert not base.exists()
