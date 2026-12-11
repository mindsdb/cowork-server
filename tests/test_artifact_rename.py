"""Renaming an artifact: its name in metadata.json, and the title its shared link shows."""
from __future__ import annotations

import json
import os

import pytest

from cowork.services import artifact_rename as rename


def _artifact(tmp_path, *, name="Sample slide", extra=None):
    base = tmp_path / "proj" / ".anton" / "artifacts"
    folder = base / "sample-slide-1883d952"
    folder.mkdir(parents=True)
    (folder / "index.html").write_text("<html><title>Page</title></html>", encoding="utf-8")
    meta = {
        "id": "1883d9521883d9521883d9521883d952",
        "slug": folder.name,
        "name": name,
        "type": "html-app",
        "primary": "index.html",
        "updatedAt": "2026-12-01T00:00:00+00:00",
        "zKeptKey": "kept",
        **(extra or {}),
    }
    (folder / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return folder, base


def _meta(folder):
    return json.loads((folder / "metadata.json").read_text(encoding="utf-8"))


def _source(base):
    from cowork.services.artifacts import ProjectArtifacts

    return ProjectArtifacts(base=base, project_id=None, project_name="proj")


@pytest.mark.parametrize("raw, expected", [
    ("  Product Usage\n Overview ", "Product Usage Overview"),
    ("x" * 200, "x" * 200),
])
def test_normalize_artifact_name(raw, expected):
    assert rename.normalize_artifact_name(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "x" * 201, None, 5])
def test_normalize_artifact_name_refuses(raw):
    with pytest.raises(rename.ArtifactNameError):
        rename.normalize_artifact_name(raw)


def test_link_title_cuts_instead_of_refusing():
    assert rename.link_title("x" * 500) == "x" * 200
    assert rename.link_title("  a \n b ") == "a b"
    assert rename.link_title("   ") is None
    assert rename.link_title(None) is None


def test_write_artifact_name_keeps_every_other_key_and_the_files_time(tmp_path):
    folder, _base = _artifact(tmp_path)
    before = os.stat(folder / "metadata.json")
    order = list(_meta(folder))

    rename.write_artifact_name(_source(_base), folder, "November usage")

    meta = _meta(folder)
    assert meta["name"] == "November usage"
    assert meta["updatedAt"] == "2026-12-01T00:00:00+00:00"
    assert meta["zKeptKey"] == "kept"
    assert list(meta) == order
    assert os.stat(folder / "metadata.json").st_mtime_ns == before.st_mtime_ns
    assert folder.name == "sample-slide-1883d952"


def test_write_artifact_name_refuses_a_doc(tmp_path):
    folder, _base = _artifact(tmp_path, extra={"type": "document", "primary": "doc.cdoc.json"})
    (folder / "doc.cdoc.json").write_text(json.dumps({"title": "Notes", "tabs": []}), encoding="utf-8")
    with pytest.raises(rename.DocRenameRefused):
        rename.write_artifact_name(_source(_base), folder, "Renamed")
    assert _meta(folder)["name"] == "Sample slide"


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="needs POSIX links")
def test_write_artifact_name_never_writes_through_a_linked_folder(tmp_path):
    folder, base = _artifact(tmp_path)
    link = base / "linked"
    link.symlink_to(folder, target_is_directory=True)
    with pytest.raises(OSError):
        rename.write_artifact_name(_source(base), link, "Through a link")
    assert _meta(folder)["name"] == "Sample slide"


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="needs POSIX links")
def test_write_artifact_name_never_writes_through_a_linked_metadata_file(tmp_path):
    folder, _base = _artifact(tmp_path)
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text(json.dumps({"name": "Other org"}), encoding="utf-8")
    (folder / "metadata.json").unlink()
    (folder / "metadata.json").symlink_to(elsewhere)
    with pytest.raises(Exception):
        rename.write_artifact_name(_source(_base), folder, "Through a link")
    assert json.loads(elsewhere.read_text(encoding="utf-8"))["name"] == "Other org"
