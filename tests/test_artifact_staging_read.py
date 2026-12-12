"""Reading a conversation's staging folder, which the pod's code writes."""
from __future__ import annotations

import os
from uuid import uuid4

import pytest
from anton.core.artifacts import staging_contract as sc

from cowork.common.paths import pinned_dir
from cowork.services.artifact_staging_read import (
    StagingRefused,
    StagingTooLarge,
    is_staged_slug,
    opened_staging,
    read_json_object,
    walk_staged,
)
from tests._staging import stage


@pytest.mark.parametrize("name,expected", [
    ("report-1a2b3c4d", True),
    (".adopt.lock", False),
    (".hidden", False),
    ("a/b", False),
    ("a\\b", False),
    ("..", False),
    ("", False),
    ("x" * 255, True),
    ("x" * 256, False),
    (7, False),
])
def test_a_staged_slug_is_one_plain_name(name, expected):
    assert is_staged_slug(name) is expected


def test_a_missing_staging_folder_is_none(tmp_path):
    with opened_staging(tmp_path, uuid4()) as staging:
        assert staging is None


@pytest.mark.parametrize("linked", ["artifact-staging", ".anton"])
def test_a_link_on_the_way_to_staging_is_refused(tmp_path, linked):
    conversation = uuid4()
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "artifact-staging").mkdir(parents=True)
    anton_dir = tmp_path / "conversations" / str(conversation) / ".anton"
    if linked == ".anton":
        anton_dir.parent.mkdir(parents=True)
        anton_dir.symlink_to(elsewhere)
    else:
        anton_dir.mkdir(parents=True)
        (anton_dir / "artifact-staging").symlink_to(elsewhere / "artifact-staging")

    with pytest.raises(StagingRefused), opened_staging(tmp_path, conversation):
        pass


def test_the_walk_skips_links_and_special_files_and_protected_names(tmp_path):
    folder = stage(tmp_path, uuid4(), "report", {
        "index.html": b"page", "data/x.csv": b"1,2", ".revisions/manifest.json": b"{}", "__pycache__/a.pyc": b"",
    })
    (folder / "latest.csv").symlink_to(folder / "data" / "x.csv")
    (folder / "linked-dir").symlink_to(folder / "data")
    os.mkfifo(folder / "pipe")

    with pinned_dir(folder) as pinned:
        listing = walk_staged(pinned)

    assert sorted(listing.files) == ["data/x.csv", "index.html", "metadata.json"]
    assert sorted(listing.skipped) == ["latest.csv", "linked-dir", "pipe"]
    assert listing.dirs == ["data"]


@pytest.mark.parametrize("limit,make", [
    ("COMMIT_MAX_FILES", lambda folder: [(folder / f"f{i}").write_text("") for i in range(4)]),
    ("COMMIT_MAX_BYTES", lambda folder: (folder / "big").write_bytes(b"x" * 2048)),
])
def test_each_limit_refuses_the_staged_copy_as_too_large(tmp_path, monkeypatch, limit, make):
    monkeypatch.setattr(sc, limit, 3 if limit != "COMMIT_MAX_BYTES" else 1024)
    folder = stage(tmp_path, uuid4(), "report", {})
    make(folder)

    with pinned_dir(folder) as pinned, pytest.raises(StagingTooLarge):
        walk_staged(pinned)


def test_a_path_deeper_than_the_depth_limit_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "COMMIT_MAX_DEPTH", 3)
    folder = stage(tmp_path, uuid4(), "report", {"a/b/c/d/deep.txt": b"x", "a/b/e.txt": b"y", "a/b/c/f": b"z"})

    with pinned_dir(folder) as pinned:
        listing = walk_staged(pinned)

    # The file name counts as a part, as anton counts it.
    assert sorted(listing.files) == ["a/b/e.txt", "metadata.json"]
    assert sorted(listing.skipped) == ["a/b/c/d", "a/b/c/f"]


def test_a_path_past_the_length_limit_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "MAX_RELPATH_BYTES", 32)
    folder = stage(tmp_path, uuid4(), "report", {"d" * 20 + "/" + "f" * 20: b"x", "ok.txt": b"y"})

    with pinned_dir(folder) as pinned:
        listing = walk_staged(pinned)

    assert "ok.txt" in listing.files and "d" * 20 + "/" + "f" * 20 in listing.skipped


def test_bytecode_deeper_than_the_depth_limit_is_skipped_not_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "COMMIT_MAX_DEPTH", 2)
    folder = stage(tmp_path, uuid4(), "report", {"a/__pycache__/x.pyc": b""})

    with pinned_dir(folder) as pinned:
        assert sorted(walk_staged(pinned).files) == ["metadata.json"]


def test_a_metadata_file_past_its_limit_is_too_large(tmp_path):
    folder = stage(tmp_path, uuid4(), "report", {})

    with pinned_dir(folder) as pinned, pytest.raises(StagingTooLarge):
        read_json_object(pinned, "metadata.json", 8)


@pytest.mark.parametrize("content", [b"{not json", b"[1, 2]"])
def test_a_metadata_file_that_is_no_json_object_is_refused_but_not_too_large(tmp_path, content):
    folder = stage(tmp_path, uuid4(), "report", {})
    (folder / "metadata.json").write_bytes(content)

    with pinned_dir(folder) as pinned, pytest.raises(StagingRefused) as refused:
        read_json_object(pinned, "metadata.json", 1024)

    assert not isinstance(refused.value, StagingTooLarge)
