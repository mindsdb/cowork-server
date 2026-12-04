"""Reading a conversation's staging folder, which the pod's code writes."""
from __future__ import annotations

import json
import os
from uuid import uuid4

import pytest
from anton.core.artifacts import staging_contract as sc

from cowork.common.paths import pinned_dir
from cowork.services.artifact_staging_read import (
    CommitState,
    StagingRefused,
    hash_file,
    is_staged_slug,
    open_staging,
    read_base,
    read_manifest,
    read_state,
    split_relpath,
    walk_staged,
    write_state,
)
from tests._staging import sha, stage, staging_root


@pytest.mark.parametrize("relpath,expected", [
    ("index.html", ("index.html",)),
    ("data/x.csv", ("data", "x.csv")),
    ("../other/index.html", None),
    ("sub/../.revisions/manifest.json", None),
    ("/etc/passwd", None),
    ("a//b", None),
    ("./a", None),
    ("a\\b", None),
    ("a\0b", None),
    (".revisions/manifest.json", None),
    (".published.json", None),
    ("src/__pycache__/x.pyc", None),
    ("", None),
    (7, None),
])
def test_split_relpath_accepts_only_plain_content_paths(relpath, expected):
    assert split_relpath(relpath) == expected


def test_a_missing_staging_folder_is_none(tmp_path):
    assert open_staging(tmp_path, uuid4()) is None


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

    with pytest.raises(StagingRefused):
        open_staging(tmp_path, conversation)


def test_the_manifest_lists_only_regular_files_named_like_slugs(tmp_path):
    conversation = uuid4()
    stage(tmp_path, conversation, "report", {"index.html": b"x"}, marker="saved")
    manifest = staging_root(tmp_path, conversation) / sc.MANIFEST_DIRNAME
    (manifest / ".hidden").write_text("")
    os.mkfifo(manifest / "fifo")
    (manifest / "linked").symlink_to(manifest / "report")

    staging = open_staging(tmp_path, conversation)
    try:
        assert read_manifest(staging) == {"report": "saved"}
    finally:
        staging.close()


def test_an_unreadable_marker_stays_in_the_manifest(tmp_path):
    conversation = uuid4()
    stage(tmp_path, conversation, "report", {"index.html": b"x"})
    marker = staging_root(tmp_path, conversation) / sc.MANIFEST_DIRNAME / "report"
    marker.chmod(0)
    staging = open_staging(tmp_path, conversation)
    try:
        assert read_manifest(staging) == {"report": None}
    finally:
        staging.close()
        marker.chmod(0o644)


def test_a_slug_too_long_for_its_base_file_name_is_not_staged(tmp_path):
    conversation = uuid4()
    longest, too_long = "a" * 250, "b" * 251
    stage(tmp_path, conversation, longest, {"index.html": b"x"})
    manifest = staging_root(tmp_path, conversation) / sc.MANIFEST_DIRNAME
    (manifest / too_long).write_text("")

    assert is_staged_slug(longest) and not is_staged_slug(too_long)
    staging = open_staging(tmp_path, conversation)
    try:
        assert read_manifest(staging) == {longest: ""}
    finally:
        staging.close()


@pytest.mark.parametrize("files", [{"../neighbour/index.html": "0" * 64}, {"a/../.revisions/x": "0" * 64}])
def test_a_base_naming_a_path_outside_the_artifact_is_refused(tmp_path, files):
    conversation = uuid4()
    stage(tmp_path, conversation, "report", {}, base_files=files)
    staging = open_staging(tmp_path, conversation)
    try:
        with pytest.raises(StagingRefused):
            read_base(staging, "report")
    finally:
        staging.close()


@pytest.mark.parametrize("damage", ["missing", "not_json", "link", "huge"])
def test_a_missing_or_unreadable_base_is_refused(tmp_path, damage):
    conversation = uuid4()
    stage(tmp_path, conversation, "report", {})
    base = staging_root(tmp_path, conversation) / sc.BASE_DIRNAME / "report.json"
    if damage == "missing":
        base.unlink()
    elif damage == "not_json":
        base.write_text("{")
    elif damage == "link":
        base.unlink()
        base.symlink_to(tmp_path / "anything.json")
    else:
        base.write_bytes(b" " * (sc.STATE_FILE_MAX_BYTES + 1))
    staging = open_staging(tmp_path, conversation)
    try:
        with pytest.raises(StagingRefused):
            read_base(staging, "report")
    finally:
        staging.close()


def test_a_damaged_commit_state_reads_as_none(tmp_path):
    conversation = uuid4()
    stage(tmp_path, conversation, "report", {})
    committed = staging_root(tmp_path, conversation) / sc.COMMITTED_DIRNAME
    committed.mkdir()
    (committed / "report.json").write_text(json.dumps({"version": 1, "files": {"../x": "0" * 64}, "metadata": {}}))
    staging = open_staging(tmp_path, conversation)
    try:
        assert read_state(staging, "report", base_sha256=read_base(staging, "report").digest) is None
    finally:
        staging.close()


def test_the_commit_state_round_trips_on_its_own_base_only(tmp_path):
    conversation = uuid4()
    stage(tmp_path, conversation, "report", {})
    staging = open_staging(tmp_path, conversation)
    try:
        digest = read_base(staging, "report").digest
        state = CommitState(files={"index.html": sha(b"x")}, metadata={"name": "Report"}, base_sha256=digest)
        write_state(staging, "report", state)
        assert read_state(staging, "report", base_sha256=digest) == state
        assert read_state(staging, "report", base_sha256="0" * 64) is None
    finally:
        staging.close()


def test_the_walk_skips_links_and_special_files_and_protected_names(tmp_path):
    conversation = uuid4()
    folder = stage(tmp_path, conversation, "report", {
        "index.html": b"page", "data/x.csv": b"1,2", ".revisions/manifest.json": b"{}", "__pycache__/a.pyc": b"",
    })
    (folder / "latest.csv").symlink_to(folder / "data" / "x.csv")
    (folder / "linked-dir").symlink_to(folder / "data")
    os.mkfifo(folder / "pipe")

    with pinned_dir(folder) as pinned:
        listing = walk_staged(pinned)

    assert sorted(listing.files) == ["data/x.csv", "index.html", "metadata.json"]
    assert sorted(listing.skipped) == ["latest.csv", "linked-dir", "pipe"]


@pytest.mark.parametrize("limit,make", [
    ("COMMIT_MAX_FILES", lambda folder: [(folder / f"f{i}").write_text("") for i in range(4)]),
    ("COMMIT_MAX_BYTES", lambda folder: (folder / "big").write_bytes(b"x" * 2048)),
])
def test_each_limit_refuses_the_staged_copy(tmp_path, monkeypatch, limit, make):
    monkeypatch.setattr(sc, limit, 3 if limit != "COMMIT_MAX_BYTES" else 1024)
    folder = stage(tmp_path, uuid4(), "report", {})
    make(folder)

    with pinned_dir(folder) as pinned, pytest.raises(StagingRefused):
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


def test_hash_file_reads_through_the_open_descriptor_and_refuses_a_link(tmp_path):
    folder = stage(tmp_path, uuid4(), "report", {"index.html": b"page"})
    (folder / "linked.html").symlink_to(folder / "index.html")

    with pinned_dir(folder) as pinned:
        digest, info = hash_file(pinned, ("index.html",))
        assert digest == sha(b"page") and info.size == 4
        assert hash_file(pinned, ("linked.html",)) is None
        assert hash_file(pinned, ("missing.html",)) is None
