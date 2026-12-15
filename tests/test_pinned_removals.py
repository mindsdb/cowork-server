"""dir_rmdir and dir_rmtree remove one direct child of the pinned folder and nothing else."""

import pytest

from cowork.common.paths import dir_rmdir, dir_rmtree, pinned_dir


@pytest.mark.parametrize("remove", [dir_rmdir, dir_rmtree])
@pytest.mark.parametrize("name", ["", ".", "..", "a/b", "a\\b", "a\0b", "/etc", "../outside"])
def test_a_removal_refuses_a_name_that_is_not_a_direct_child(tmp_path, remove, name):
    base = tmp_path / "base"
    (base / "a" / "b").mkdir(parents=True)
    (tmp_path / "outside").mkdir()

    with pinned_dir(base) as folder, pytest.raises(ValueError, match="direct-child name"):
        remove(folder, name)

    assert (base / "a" / "b").is_dir()
    assert (tmp_path / "outside").is_dir()


@pytest.mark.parametrize("remove", [dir_rmdir, dir_rmtree])
def test_a_removal_takes_a_direct_child(tmp_path, remove):
    (tmp_path / "gone").mkdir()
    (tmp_path / "kept").mkdir()

    with pinned_dir(tmp_path) as folder:
        remove(folder, "gone")

    assert not (tmp_path / "gone").exists()
    assert (tmp_path / "kept").is_dir()
