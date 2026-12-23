"""Project file import cases that need a real Windows runner."""

from __future__ import annotations

import os

import pytest

from cowork.api.v1.endpoints import project_files
from cowork.api.v1.endpoints.project_files import _ImportFileInUse, _ProjectImport


def _tree(base) -> dict[str, bytes]:
    return {path.relative_to(base).as_posix(): path.read_bytes() for path in sorted(base.rglob("*")) if path.is_file()}


def _import(base, files: dict[str, bytes], **options) -> None:
    targets = [tuple(path.split("/")) for path in files]
    with project_files.pinned_dir(base) as root:
        with _ProjectImport(root, targets, **options) as writer:
            writer.check()
            for index, data in enumerate(files.values()):
                writer.stage(index, lambda sink, data=data: sink(data))
            writer.commit()


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to replace an open file")
def test_on_windows_a_file_open_elsewhere_refuses_the_import_and_changes_nothing(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"old a")
    (tmp_path / "b.xlsx").write_bytes(b"old b")
    before = _tree(tmp_path)

    with open(tmp_path / "b.xlsx", "rb"):
        with pytest.raises(_ImportFileInUse) as raised:
            _import(tmp_path, {"a.txt": b"new a", "b.xlsx": b"new b"}, sleep=lambda _s: None)

    assert raised.value.path == "b.xlsx"
    assert _tree(tmp_path) == before
