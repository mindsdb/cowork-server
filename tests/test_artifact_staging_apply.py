"""Committing one staged artifact into the shared root."""
from __future__ import annotations

import json
import os
import shutil
import stat
import time
from pathlib import Path
from uuid import uuid4

import pytest
from anton.core.artifacts import staging_contract as sc

from cowork.services import artifact_staging_apply as apply_mod
from cowork.services.artifact_identity import artifact_folders_below
from cowork.services.artifact_staging_apply import ArtifactGone, PathLists, apply_staged
from cowork.services.artifact_staging_read import StagingRefused, TargetRefused, open_staging, read_base
from tests._staging import checkout, metadata, shared_artifact, shared_root, stage, staging_root


def _apply(project: Path, conversation, slug="report", *, lists=None, expect_existing=True):
    staging = open_staging(project, conversation)
    try:
        return apply_staged(
            staging=staging, project_path=project, slug=slug,
            base=read_base(staging, slug), lists=lists, expect_existing=expect_existing,
        )
    finally:
        staging.close()


@pytest.fixture
def owned(tmp_path):
    """The user's artifact in the shared root and its checkout in staging."""
    conversation = uuid4()
    shared = shared_artifact(tmp_path, "report", {
        "index.html": b"v1", "keep.css": b"keep", "old.css": b"old",
        ".published.json": b'{"v": 1}', ".revisions/manifest.json": b"{}",
    })
    staged = checkout(tmp_path, conversation, "report")
    return tmp_path, conversation, shared, staged


def test_full_verification_writes_changes_and_deletes_only_what_the_turn_removed(owned):
    project, conversation, shared, staged = owned
    (staged / "index.html").write_bytes(b"v2")
    (staged / "data.csv").write_bytes(b"1,2")
    (staged / "old.css").unlink()
    (shared / "added-by-owner.txt").write_bytes(b"owner")

    applied = _apply(project, conversation)

    assert (applied.status, applied.content_changed) == ("saved", True)
    assert (shared / "index.html").read_bytes() == b"v2"
    assert (shared / "data.csv").read_bytes() == b"1,2"
    assert not (shared / "old.css").exists()
    assert (shared / "keep.css").read_bytes() == b"keep"
    assert (shared / "added-by-owner.txt").read_bytes() == b"owner"


def test_protected_names_are_never_taken_from_staging_or_touched(owned):
    project, conversation, shared, staged = owned
    (staged / ".published.json").write_bytes(b'{"forged": true}')
    (staged / ".revisions").mkdir()
    (staged / ".revisions" / "manifest.json").write_bytes(b"forged")

    _apply(project, conversation)

    assert (shared / ".published.json").read_bytes() == b'{"v": 1}'
    assert (shared / ".revisions" / "manifest.json").read_bytes() == b"{}"


def test_a_second_commit_changes_nothing(owned):
    project, conversation, shared, staged = owned
    (staged / "index.html").write_bytes(b"v2")
    _apply(project, conversation)
    before = (shared / "index.html").stat().st_mtime_ns

    assert _apply(project, conversation).status == "unchanged"
    assert (shared / "index.html").stat().st_mtime_ns == before


def test_a_checkout_without_an_edit_has_no_content_change(owned):
    project, conversation, shared, staged = owned

    applied = _apply(project, conversation)

    assert (applied.status, applied.content_changed) == ("unchanged", False)


def test_files_restored_after_a_mid_turn_commit_are_no_content_change(owned):
    project, conversation, shared, staged = owned
    (staged / "index.html").write_bytes(b"edit")
    _apply(project, conversation, lists=PathLists(changed=("index.html",), deleted=()))
    (staged / "index.html").write_bytes(b"v1")

    applied = _apply(project, conversation)

    assert (shared / "index.html").read_bytes() == b"v1"
    assert (applied.status, applied.content_changed) == ("saved", False)


def test_list_mode_reads_only_the_listed_paths(owned):
    project, conversation, shared, staged = owned
    (staged / "index.html").write_bytes(b"v2")
    (staged / "keep.css").write_bytes(b"changed but not listed")

    applied = _apply(project, conversation, lists=PathLists(changed=("index.html", "gone.txt"), deleted=()))

    assert applied.status == "saved"
    assert (shared / "index.html").read_bytes() == b"v2"
    assert (shared / "keep.css").read_bytes() == b"keep"


def test_list_mode_keeps_a_file_that_is_back_in_staging(owned):
    project, conversation, shared, staged = owned

    _apply(project, conversation, lists=PathLists(changed=(), deleted=("keep.css",)))

    assert (shared / "keep.css").exists()


@pytest.mark.parametrize("path", ["../neighbour/index.html", "sub/../../neighbour/index.html"])
def test_a_path_escaping_the_artifact_changes_no_neighbour(owned, path):
    project, conversation, shared, staged = owned
    neighbour = shared_artifact(project, "neighbour", {"index.html": b"theirs"})

    _apply(project, conversation, lists=PathLists(changed=(path,), deleted=(path,)))

    assert (neighbour / "index.html").read_bytes() == b"theirs"


def test_turn_end_after_a_mid_turn_commit_keeps_the_owners_later_edit(owned):
    project, conversation, shared, staged = owned
    (staged / "index.html").write_bytes(b"turn")
    _apply(project, conversation, lists=PathLists(changed=("index.html",), deleted=()))
    (shared / "index.html").write_bytes(b"owner, later")

    applied = _apply(project, conversation)

    assert applied.status == "unchanged"
    assert (shared / "index.html").read_bytes() == b"owner, later"


def test_a_state_of_a_dropped_copy_is_not_used_after_a_new_checkout(owned):
    project, conversation, shared, staged = owned
    (staged / "index.html").write_bytes(b"v2")
    _apply(project, conversation, lists=PathLists(changed=("index.html",), deleted=()))
    (shared / "keep.css").write_bytes(b"owner 1")
    # The cell drops the copy; anton discards it and checks the artifact out again.
    root = staging_root(project, conversation)
    shutil.rmtree(staged)
    (root / sc.BASE_DIRNAME / "report.json").unlink()
    (root / sc.MANIFEST_DIRNAME / "report").unlink()
    checkout(project, conversation, "report")
    (shared / "keep.css").write_bytes(b"owner 2")

    _apply(project, conversation)

    assert (shared / "keep.css").read_bytes() == b"owner 2"


def test_a_file_both_sides_changed_since_the_last_commit_is_the_turns(owned):
    project, conversation, shared, staged = owned
    (shared / "index.html").write_bytes(b"owner")
    (staged / "index.html").write_bytes(b"turn")

    _apply(project, conversation)

    assert (shared / "index.html").read_bytes() == b"turn"


def test_a_damaged_commit_state_falls_back_to_the_base(owned):
    project, conversation, shared, staged = owned
    committed = staging_root(project, conversation) / sc.COMMITTED_DIRNAME
    committed.mkdir()
    (committed / "report.json").write_text("{not json")
    (staged / "index.html").write_bytes(b"v2")

    assert _apply(project, conversation).status == "saved"
    assert (shared / "index.html").read_bytes() == b"v2"


@pytest.mark.parametrize("second", ["list", "full"])
def test_a_file_the_turn_created_saved_and_deleted_is_deleted(owned, second):
    project, conversation, shared, staged = owned
    (staged / "draft.txt").write_bytes(b"draft")
    _apply(project, conversation, lists=PathLists(changed=("draft.txt",), deleted=()))
    assert (shared / "draft.txt").exists()
    (staged / "draft.txt").unlink()

    lists = PathLists(changed=(), deleted=("draft.txt",)) if second == "list" else None
    _apply(project, conversation, lists=lists)

    assert not (shared / "draft.txt").exists()


@pytest.mark.parametrize("mode", ["list", "full"])
def test_a_file_the_turn_turned_into_a_folder_is_saved_with_the_rest(owned, mode):
    project, conversation, shared, staged = owned
    (staged / "index.html").write_bytes(b"v2")
    (staged / "old.css").unlink()
    (staged / "old.css").mkdir()
    (staged / "old.css" / "a.css").write_bytes(b"a")
    lists = PathLists(changed=("index.html", "old.css/a.css"), deleted=("old.css",)) if mode == "list" else None

    applied = _apply(project, conversation, lists=lists)

    assert applied.status == "saved"
    assert (shared / "index.html").read_bytes() == b"v2"
    assert (shared / "old.css" / "a.css").read_bytes() == b"a"


def test_a_same_size_edit_with_its_old_time_restored_is_found_at_the_turn_end(owned):
    project, conversation, shared, staged = owned
    page = staged / "index.html"
    old = page.stat()
    page.write_bytes(b"v9")
    os.utime(page, ns=(old.st_atime_ns, old.st_mtime_ns))

    applied = _apply(project, conversation)

    assert (shared / "index.html").read_bytes() == b"v9"
    assert applied.content_changed is True


def test_links_and_special_files_are_skipped_and_the_rest_saved(owned, tmp_path):
    project, conversation, shared, staged = owned
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"outside")
    (staged / "latest.csv").symlink_to(outside)
    (staged / "linked-dir").symlink_to(tmp_path)
    os.mkfifo(staged / "pipe")
    (staged / "index.html").write_bytes(b"v2")

    applied = _apply(project, conversation)

    assert sorted(applied.skipped) == ["latest.csv", "linked-dir", "pipe"]
    assert (shared / "index.html").read_bytes() == b"v2"
    assert not (shared / "latest.csv").exists() and not (shared / "pipe").exists()
    assert outside.read_bytes() == b"outside"


@pytest.fixture
def unreadable():
    """chmod a staged path; its mode comes back after the test so it can be cleaned up."""
    changed = []

    def make(path: Path, mode: int = 0) -> Path:
        changed.append((path, stat.S_IMODE(path.lstat().st_mode)))
        path.chmod(mode)
        return path

    yield make
    for path, mode in reversed(changed):
        path.chmod(mode)


@pytest.mark.parametrize("lists", [None, PathLists(changed=("index.html", "secret.csv"), deleted=())])
def test_an_unreadable_file_is_skipped_and_the_rest_saved(owned, unreadable, lists):
    project, conversation, shared, staged = owned
    (staged / "index.html").write_bytes(b"v2")
    (staged / "secret.csv").write_bytes(b"1,2")
    unreadable(staged / "secret.csv")

    applied = _apply(project, conversation, lists=lists)

    assert (applied.status, applied.skipped) == ("saved", ("secret.csv",))
    assert (shared / "index.html").read_bytes() == b"v2"
    assert not (shared / "secret.csv").exists()


def test_an_unreadable_file_the_shared_root_holds_is_not_deleted(owned, unreadable):
    project, conversation, shared, staged = owned
    unreadable(staged / "keep.css")

    applied = _apply(project, conversation)

    assert applied.skipped == ("keep.css",)
    assert (shared / "keep.css").read_bytes() == b"keep"


@pytest.mark.parametrize("mode,skipped", [(0, ("assets",)), (0o400, ("assets/a.css",))])
def test_an_unreadable_folder_is_skipped_and_its_shared_files_kept(tmp_path, unreadable, mode, skipped):
    conversation = uuid4()
    shared = shared_artifact(tmp_path, "report", {"index.html": b"v1", "assets/a.css": b"a"})
    staged = checkout(tmp_path, conversation, "report")
    (staged / "index.html").write_bytes(b"v2")
    unreadable(staged / "assets", mode)

    applied = _apply(tmp_path, conversation)

    assert (applied.status, applied.skipped) == ("saved", skipped)
    assert (shared / "index.html").read_bytes() == b"v2"
    assert (shared / "assets" / "a.css").read_bytes() == b"a"


def test_an_unreadable_file_of_a_new_artifact_is_skipped(tmp_path, unreadable):
    conversation = uuid4()
    slug = "fresh-1a2b3c4d"
    staged = stage(tmp_path, conversation, slug, {"index.html": b"new", "secret.csv": b"1,2"},
                   kind=sc.BASE_KIND_CREATE, meta=metadata(slug))
    unreadable(staged / "secret.csv")

    applied = _apply(tmp_path, conversation, slug, expect_existing=False)

    assert (applied.status, applied.skipped) == ("saved", ("secret.csv",))
    assert (shared_root(tmp_path) / slug / "index.html").read_bytes() == b"new"


def test_a_socket_that_replaced_a_file_after_the_listing_is_skipped(owned, monkeypatch):
    import socket

    from cowork.services.artifact_staging_read import hash_file

    project, conversation, shared, staged = owned
    (staged / "index.html").unlink()
    # A relative name: the full temporary path is past the socket path limit.
    monkeypatch.chdir(staged)
    server = socket.socket(socket.AF_UNIX)
    try:
        server.bind("index.html")
        staging = open_staging(project, conversation)
        folder = apply_mod.open_pinned_child(staging, "report")
        try:
            assert hash_file(folder, ("index.html",)) is None
            assert apply_mod._copy_in(folder, ("index.html",), folder, "copy") == "special"
        finally:
            folder.close()
            staging.close()
    finally:
        server.close()


def test_a_path_deeper_than_the_depth_limit_is_skipped_and_the_rest_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "COMMIT_MAX_DEPTH", 2)
    conversation = uuid4()
    shared = shared_artifact(tmp_path, "report", {"index.html": b"v1"})
    staged = checkout(tmp_path, conversation, "report")
    (staged / "index.html").write_bytes(b"v2")
    (staged / "a" / "b").mkdir(parents=True)
    (staged / "a" / "b" / "deep.txt").write_bytes(b"deep")

    applied = _apply(tmp_path, conversation)

    assert (applied.status, applied.skipped) == ("saved", ("a/b/deep.txt",))
    assert (shared / "index.html").read_bytes() == b"v2"
    assert not (shared / "a").exists()


def test_a_link_where_a_file_was_does_not_delete_the_shared_file(owned, tmp_path):
    project, conversation, shared, staged = owned
    (staged / "keep.css").unlink()
    (staged / "keep.css").symlink_to(tmp_path)

    _apply(project, conversation, lists=PathLists(changed=(), deleted=("keep.css",)))

    assert (shared / "keep.css").read_bytes() == b"keep"


def test_a_hard_linked_file_is_saved_as_a_new_file(owned, tmp_path):
    project, conversation, shared, staged = owned
    outside = tmp_path / "outside.csv"
    outside.write_bytes(b"1,2")
    os.link(outside, staged / "data.csv")
    planted = tmp_path / "planted.html"
    os.link(shared / "index.html", planted)
    (staged / "index.html").write_bytes(b"v2")

    _apply(project, conversation)

    assert (shared / "data.csv").read_bytes() == b"1,2"
    assert (shared / "data.csv").stat().st_ino != outside.stat().st_ino
    assert planted.read_bytes() == b"v1"


def test_an_executable_keeps_its_x_bit(owned):
    project, conversation, shared, staged = owned
    script = staged / "run.sh"
    script.write_bytes(b"#!/bin/sh\n")
    script.chmod(0o755)

    _apply(project, conversation)

    assert stat.S_IMODE((shared / "run.sh").stat().st_mode) == 0o755


def test_a_failed_preparation_leaves_the_shared_root_alone(owned, monkeypatch):
    project, conversation, shared, staged = owned
    (staged / "index.html").write_bytes(b"v2")
    (staged / "data.csv").write_bytes(b"1,2")
    copy_in = apply_mod._copy_in
    calls = []

    def fail_second(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("disk full")
        return copy_in(*args, **kwargs)

    monkeypatch.setattr(apply_mod, "_copy_in", fail_second)
    with pytest.raises(OSError):
        _apply(project, conversation)

    assert (shared / "index.html").read_bytes() == b"v1"
    assert not (shared / "data.csv").exists()
    assert list((shared / ".revisions" / "commit-tmp").iterdir()) == []


def test_an_artifact_deleted_during_the_turn_is_not_made_again(owned):
    project, conversation, shared, staged = owned
    os.rename(shared, project / "trash")

    with pytest.raises(ArtifactGone):
        _apply(project, conversation)
    assert not (shared_root(project) / "report").exists()


@pytest.mark.parametrize("damage", ["folder", "metadata"])
def test_a_staged_copy_without_its_folder_or_metadata_deletes_nothing(owned, damage):
    project, conversation, shared, staged = owned
    if damage == "folder":
        shutil.rmtree(staged)
    else:
        (staged / "metadata.json").unlink()

    with pytest.raises(StagingRefused):
        _apply(project, conversation)
    assert (shared / "keep.css").exists() and (shared / "index.html").exists()


def test_list_mode_limits_refuse_the_whole_artifact(owned, monkeypatch):
    project, conversation, shared, staged = owned
    monkeypatch.setattr(sc, "COMMIT_MAX_FILES", 1)
    (staged / "a.txt").write_bytes(b"a")
    (staged / "b.txt").write_bytes(b"b")

    with pytest.raises(StagingRefused):
        _apply(project, conversation, lists=PathLists(changed=("a.txt", "b.txt"), deleted=()))
    assert not (shared / "a.txt").exists()


def test_a_forged_id_in_the_staged_metadata_never_reaches_the_shared_root(owned):
    project, conversation, shared, staged = owned
    meta = json.loads((staged / "metadata.json").read_text())
    meta["id"] = "forged"
    meta["description"] = "new"
    (staged / "metadata.json").write_text(json.dumps(meta))

    _apply(project, conversation)

    written = json.loads((shared / "metadata.json").read_text())
    assert written["id"] == "a1b2c3d4"
    assert written["description"] == "new"


def test_list_mode_merges_metadata_only_when_listed(owned):
    project, conversation, shared, staged = owned
    meta = json.loads((staged / "metadata.json").read_text())
    meta["description"] = "new"
    (staged / "metadata.json").write_text(json.dumps(meta))

    _apply(project, conversation, lists=PathLists(changed=("index.html",), deleted=()))
    assert "description" not in json.loads((shared / "metadata.json").read_text())

    _apply(project, conversation, lists=PathLists(changed=("metadata.json",), deleted=()))
    assert json.loads((shared / "metadata.json").read_text())["description"] == "new"


def test_a_file_changed_after_preparation_waits_for_the_next_commit(owned, monkeypatch):
    project, conversation, shared, staged = owned
    (staged / "index.html").write_bytes(b"v2")
    prepare = apply_mod._prepare

    def prepare_then_change(*args, **kwargs):
        prepared = prepare(*args, **kwargs)
        (staged / "index.html").write_bytes(b"v3-longer")
        return prepared

    monkeypatch.setattr(apply_mod, "_prepare", prepare_then_change)
    _apply(project, conversation)
    assert (shared / "index.html").read_bytes() == b"v1"

    monkeypatch.setattr(apply_mod, "_prepare", prepare)
    _apply(project, conversation)
    assert (shared / "index.html").read_bytes() == b"v3-longer"


@pytest.mark.parametrize("where", ["folder", "subfolder"])
def test_a_link_in_place_of_an_artifact_folder_is_refused_before_anything_moves(owned, tmp_path, where):
    project, conversation, shared, staged = owned
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    if where == "folder":
        os.rename(shared, tmp_path / "moved")
        shared.symlink_to(elsewhere)
    else:
        (shared / "assets").symlink_to(elsewhere)
    (staged / "index.html").write_bytes(b"v2")
    (staged / "assets").mkdir()
    (staged / "assets" / "a.css").write_bytes(b"a")

    with pytest.raises(TargetRefused):
        _apply(project, conversation)
    assert list(elsewhere.iterdir()) == []
    if where == "subfolder":
        assert (shared / "index.html").read_bytes() == b"v1"


def test_a_deletion_below_a_link_is_dropped_not_refused(owned, tmp_path):
    project, conversation, shared, staged = owned
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "a.css").parent.mkdir(parents=True)
    (elsewhere / "a.css").write_bytes(b"theirs")
    (shared / "assets").symlink_to(elsewhere)
    (staged / "index.html").write_bytes(b"v2")

    applied = _apply(project, conversation, lists=PathLists(changed=("index.html",), deleted=("assets/a.css",)))

    assert applied.status == "saved"
    assert (elsewhere / "a.css").read_bytes() == b"theirs"


def test_a_link_in_the_shared_root_at_a_file_is_replaced_not_written_through(owned, tmp_path):
    project, conversation, shared, staged = owned
    victim = tmp_path / "victim.html"
    victim.write_bytes(b"victim")
    (shared / "index.html").unlink()
    (shared / "index.html").symlink_to(victim)
    (staged / "index.html").write_bytes(b"v2")

    _apply(project, conversation)

    assert victim.read_bytes() == b"victim"
    assert not (shared / "index.html").is_symlink()


@pytest.mark.parametrize("damage", ["corrupt", "link", "too_large"])
def test_an_unreadable_shared_metadata_file_is_left_alone_and_the_rest_saved(owned, tmp_path, monkeypatch, caplog, damage):
    project, conversation, shared, staged = owned
    # A forged id in the pod-written base must never reach the shared folder.
    base_file = staging_root(project, conversation) / sc.BASE_DIRNAME / "report.json"
    base = json.loads(base_file.read_text())
    base["metadata"]["id"] = "forged-in-base"
    base_file.write_text(json.dumps(base))
    victim = tmp_path / "victim.json"
    victim.write_text("{}")
    if damage == "corrupt":
        (shared / "metadata.json").write_text("{not json")
    elif damage == "link":
        (shared / "metadata.json").unlink()
        (shared / "metadata.json").symlink_to(victim)
    else:
        monkeypatch.setattr(sc, "STATE_FILE_MAX_BYTES", 4000)
        (shared / "metadata.json").write_text(json.dumps({"id": "a1b2c3d4", "pad": "x" * 5000}))
    before = (shared / "metadata.json").read_bytes() if damage != "link" else None
    (staged / "index.html").write_bytes(b"v2")
    staged_meta = json.loads((staged / "metadata.json").read_text())
    staged_meta["description"] = "the turn's"
    (staged / "metadata.json").write_text(json.dumps(staged_meta))

    applied = _apply(project, conversation)

    assert applied.status == "saved"
    assert (shared / "index.html").read_bytes() == b"v2"
    if damage == "link":
        assert (shared / "metadata.json").is_symlink() and victim.read_text() == "{}"
    else:
        assert (shared / "metadata.json").read_bytes() == before
    assert all(b"forged-in-base" not in path.read_bytes()
               for path in shared.rglob("*") if path.is_file() and not path.is_symlink())
    events = [r for r in caplog.records if getattr(r, "event", None) == "artifact_metadata_unreadable"]
    assert [getattr(r, "artifact_slug", None) for r in events] == ["report"]
    # The state does not take the turn's metadata.json for saved: the next commit tries again.
    state = json.loads((staging_root(project, conversation) / sc.COMMITTED_DIRNAME / "report.json").read_text())
    assert "description" not in state["metadata"]


def test_a_metadata_file_that_would_grow_past_the_limit_is_refused_before_anything_moves(owned, monkeypatch):
    project, conversation, shared, staged = owned
    monkeypatch.setattr(sc, "STATE_FILE_MAX_BYTES", 2000)
    shared_meta = json.loads((shared / "metadata.json").read_text())
    shared_meta["owner_note"] = "o" * 1000
    (shared / "metadata.json").write_text(json.dumps(shared_meta))
    staged_meta = json.loads((staged / "metadata.json").read_text())
    staged_meta["turn_note"] = "t" * 1000
    (staged / "metadata.json").write_text(json.dumps(staged_meta))
    (staged / "index.html").write_bytes(b"v2")

    with pytest.raises(StagingRefused):
        _apply(project, conversation)

    assert (shared / "index.html").read_bytes() == b"v1"
    assert "turn_note" not in json.loads((shared / "metadata.json").read_text())


def test_a_metadata_file_grown_meanwhile_is_left_alone_and_the_files_saved(owned, monkeypatch, caplog):
    project, conversation, shared, staged = owned
    merged = apply_mod._merged_metadata
    calls = []

    def grows_under_the_lock(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise StagingRefused("metadata.json would be larger than 4194304 bytes")
        return merged(*args, **kwargs)

    monkeypatch.setattr(apply_mod, "_merged_metadata", grows_under_the_lock)
    staged_meta = json.loads((staged / "metadata.json").read_text())
    staged_meta["description"] = "new"
    (staged / "metadata.json").write_text(json.dumps(staged_meta))
    (staged / "index.html").write_bytes(b"v2")

    applied = _apply(project, conversation)

    assert applied.status == "saved"
    assert (shared / "index.html").read_bytes() == b"v2"
    assert "description" not in json.loads((shared / "metadata.json").read_text())


def test_stale_temporary_folders_are_removed_and_fresh_ones_kept(owned):
    project, conversation, shared, staged = owned
    tmp_root = shared / ".revisions" / "commit-tmp"
    (tmp_root / "stale").mkdir(parents=True)
    (tmp_root / "stale" / "0").write_bytes(b"x")
    os.utime(tmp_root / "stale", (time.time() - 3600, time.time() - 3600))
    (tmp_root / "other-conversation").mkdir()
    (staged / "index.html").write_bytes(b"v2")

    _apply(project, conversation)

    assert sorted(path.name for path in tmp_root.iterdir()) == ["other-conversation"]


def test_a_new_artifact_appears_whole_in_one_rename(tmp_path, monkeypatch):
    conversation = uuid4()
    stage(tmp_path, conversation, "fresh-1a2b3c4d", {"index.html": b"new", "README.md": b"# Fresh", "data/x.csv": b"1"},
          kind=sc.BASE_KIND_CREATE)
    seen = []
    copy_in = apply_mod._copy_in

    def watch(*args, **kwargs):
        seen.append((shared_root(tmp_path) / "fresh-1a2b3c4d").exists())
        return copy_in(*args, **kwargs)

    monkeypatch.setattr(apply_mod, "_copy_in", watch)
    applied = _apply(tmp_path, conversation, "fresh-1a2b3c4d", expect_existing=False,
                     lists=PathLists(changed=("index.html", "README.md", "data/x.csv", "metadata.json"), deleted=()))

    folder = shared_root(tmp_path) / "fresh-1a2b3c4d"
    assert seen and not any(seen)
    assert (applied.status, applied.content_changed) == ("saved", True)
    assert (folder / "index.html").read_bytes() == b"new"
    assert (folder / "data" / "x.csv").read_bytes() == b"1"
    assert json.loads((folder / "metadata.json").read_text())["slug"] == "fresh-1a2b3c4d"
    assert [p.name for p in shared_root(tmp_path).iterdir() if p.name.startswith(".commit-new-")] == []


def test_a_failed_new_artifact_leaves_no_folder(tmp_path, monkeypatch):
    conversation = uuid4()
    stage(tmp_path, conversation, "fresh-1a2b3c4d", {"index.html": b"new"}, kind=sc.BASE_KIND_CREATE)

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(apply_mod, "_copy_in", fail)
    with pytest.raises(OSError):
        _apply(tmp_path, conversation, "fresh-1a2b3c4d", expect_existing=False)

    assert list(shared_root(tmp_path).iterdir()) == []


def test_an_unwritable_commit_state_keeps_the_saved_artifact(tmp_path):
    conversation = uuid4()
    stage(tmp_path, conversation, "fresh-1a2b3c4d", {"index.html": b"new"}, kind=sc.BASE_KIND_CREATE)
    (staging_root(tmp_path, conversation) / sc.COMMITTED_DIRNAME).symlink_to(tmp_path)

    applied = _apply(tmp_path, conversation, "fresh-1a2b3c4d", expect_existing=False)

    assert applied.status == "saved"
    assert (shared_root(tmp_path) / "fresh-1a2b3c4d" / "index.html").read_bytes() == b"new"


@pytest.mark.parametrize("bad_id", ["deadbeef" + "0" * 24, "1a2b3c4d", "1A2B3C4D" + "0" * 24, 7])
def test_a_new_artifact_needs_the_canonical_id_of_its_folder_name(tmp_path, bad_id):
    conversation = uuid4()
    meta = metadata("fresh-1a2b3c4d")
    meta["id"] = bad_id
    stage(tmp_path, conversation, "fresh-1a2b3c4d", {"index.html": b"new"}, kind=sc.BASE_KIND_CREATE, meta=meta)

    with pytest.raises(StagingRefused):
        _apply(tmp_path, conversation, "fresh-1a2b3c4d", expect_existing=False)

    assert list(shared_root(tmp_path).iterdir()) == []


def test_a_new_artifact_whose_slug_got_a_collision_counter_is_accepted(tmp_path):
    conversation = uuid4()
    stage(tmp_path, conversation, "fresh-1a2b3c4d-2", {"index.html": b"new"}, kind=sc.BASE_KIND_CREATE)

    applied = _apply(tmp_path, conversation, "fresh-1a2b3c4d-2", expect_existing=False)

    assert applied.status == "saved"
    assert json.loads((shared_root(tmp_path) / "fresh-1a2b3c4d-2" / "metadata.json").read_text())["id"] == (
        "1a2b3c4d" + "0" * 24
    )


@pytest.mark.parametrize("slug", ["sales-report-12345678", "sales-report-12345678-3", "untitled-artifact-90210345"])
def test_an_id_prefix_of_digits_only_is_not_taken_for_a_counter(tmp_path, slug):
    conversation = uuid4()
    stage(tmp_path, conversation, slug, {"index.html": b"new"}, kind=sc.BASE_KIND_CREATE)

    applied = _apply(tmp_path, conversation, slug, expect_existing=False)

    assert applied.status == "saved"
    assert (shared_root(tmp_path) / slug / "index.html").exists()


def test_a_new_artifact_never_takes_title_or_stable_id_from_staging(tmp_path):
    conversation = uuid4()
    meta = metadata("fresh-1a2b3c4d", title="forged", stableId="someone-elses")
    stage(tmp_path, conversation, "fresh-1a2b3c4d", {"index.html": b"new"}, kind=sc.BASE_KIND_CREATE, meta=meta)

    _apply(tmp_path, conversation, "fresh-1a2b3c4d", expect_existing=False)

    written = json.loads((shared_root(tmp_path) / "fresh-1a2b3c4d" / "metadata.json").read_text())
    assert "title" not in written and "stableId" not in written
    assert written["id"] == "1a2b3c4d" + "0" * 24


def test_a_new_artifacts_metadata_past_the_limit_is_refused_before_anything_is_built(tmp_path, monkeypatch):
    conversation = uuid4()
    slug = "fresh-1a2b3c4d"
    meta = metadata(slug)
    meta["tags"] = ["a"] * 100
    # Fits as written by the pod (compact), not once indented for the shared root.
    monkeypatch.setattr(sc, "STATE_FILE_MAX_BYTES", len(json.dumps(meta)) + 200)
    stage(tmp_path, conversation, slug, {"index.html": b"new"}, kind=sc.BASE_KIND_CREATE, meta=meta)

    with pytest.raises(StagingRefused):
        _apply(tmp_path, conversation, slug, expect_existing=False)

    assert list(shared_root(tmp_path).iterdir()) == []


def test_stale_hidden_folders_of_new_artifacts_are_removed(tmp_path):
    conversation = uuid4()
    hidden = shared_root(tmp_path) / ".commit-new-old"
    hidden.mkdir()
    os.utime(hidden, (time.time() - 3600, time.time() - 3600))
    fresh_hidden = shared_root(tmp_path) / ".commit-new-running"
    fresh_hidden.mkdir()
    stage(tmp_path, conversation, "fresh-1a2b3c4d", {"index.html": b"new"}, kind=sc.BASE_KIND_CREATE)

    _apply(tmp_path, conversation, "fresh-1a2b3c4d", expect_existing=False)

    assert not hidden.exists() and fresh_hidden.exists()


def _leftovers(project) -> list[str]:
    return [p.name for p in shared_root(project).iterdir() if p.name.startswith((".commit-new-", ".commit-id-"))]


def test_a_new_artifact_with_an_id_another_folder_holds_is_refused(tmp_path):
    conversation = uuid4()
    shared_artifact(tmp_path, "report-1a2b3c4d", {"index.html": b"v1"})
    stage(tmp_path, conversation, "copy-1a2b3c4d", {"index.html": b"copy"}, kind=sc.BASE_KIND_CREATE)

    with pytest.raises(StagingRefused, match="another artifact already has this id"):
        _apply(tmp_path, conversation, "copy-1a2b3c4d", expect_existing=False)

    assert not (shared_root(tmp_path) / "copy-1a2b3c4d").exists()
    assert _leftovers(tmp_path) == []


def test_a_new_artifact_next_to_a_folder_with_its_suffix_but_another_id_is_saved(tmp_path):
    conversation = uuid4()
    other = metadata("report-1a2b3c4d")
    other["id"] = "1a2b3c4d" + "f" * 24
    shared_artifact(tmp_path, "report-1a2b3c4d", {"index.html": b"v1"}, meta=other)
    stage(tmp_path, conversation, "copy-1a2b3c4d", {"index.html": b"copy"}, kind=sc.BASE_KIND_CREATE)

    applied = _apply(tmp_path, conversation, "copy-1a2b3c4d", expect_existing=False)

    assert applied.status == "saved"
    assert _leftovers(tmp_path) == []


@pytest.mark.parametrize("damage", ["corrupt", "short_id", "link"])
def test_a_folder_named_for_the_id_that_cant_be_read_counts_as_holding_it(tmp_path, damage):
    conversation = uuid4()
    if damage == "link":
        (shared_root(tmp_path)).mkdir(parents=True, exist_ok=True)
        (shared_root(tmp_path) / "report-1a2b3c4d").symlink_to(tmp_path)
    else:
        folder = shared_artifact(tmp_path, "report-1a2b3c4d", {"index.html": b"v1"})
        if damage == "corrupt":
            (folder / "metadata.json").write_text("{not json")
        else:
            meta = json.loads((folder / "metadata.json").read_text())
            meta["id"] = "1a2b3c4d"
            (folder / "metadata.json").write_text(json.dumps(meta))
    stage(tmp_path, conversation, "copy-1a2b3c4d", {"index.html": b"copy"}, kind=sc.BASE_KIND_CREATE)

    with pytest.raises(StagingRefused):
        _apply(tmp_path, conversation, "copy-1a2b3c4d", expect_existing=False)

    assert not (shared_root(tmp_path) / "copy-1a2b3c4d").exists()


def test_a_folder_named_for_the_id_without_metadata_is_not_an_artifact(tmp_path):
    conversation = uuid4()
    (shared_root(tmp_path) / "report-1a2b3c4d").mkdir(parents=True)
    stage(tmp_path, conversation, "copy-1a2b3c4d", {"index.html": b"copy"}, kind=sc.BASE_KIND_CREATE)

    assert _apply(tmp_path, conversation, "copy-1a2b3c4d", expect_existing=False).status == "saved"


def test_a_held_id_lock_makes_the_create_fail_and_leaves_nothing(tmp_path, monkeypatch):
    conversation = uuid4()
    monkeypatch.setattr(apply_mod, "ID_LOCK_WAIT_S", 0.1)
    shared_root(tmp_path).mkdir(parents=True, exist_ok=True)
    (shared_root(tmp_path) / ".commit-id-1a2b3c4d.lock").write_text("other replica")
    stage(tmp_path, conversation, "fresh-1a2b3c4d", {"index.html": b"new"}, kind=sc.BASE_KIND_CREATE)

    with pytest.raises(TimeoutError):
        _apply(tmp_path, conversation, "fresh-1a2b3c4d", expect_existing=False)

    assert not (shared_root(tmp_path) / "fresh-1a2b3c4d").exists()
    assert _leftovers(tmp_path) == [".commit-id-1a2b3c4d.lock"]


def test_a_stale_id_lock_is_taken_over_and_released(tmp_path):
    conversation = uuid4()
    shared_root(tmp_path).mkdir(parents=True, exist_ok=True)
    stale = shared_root(tmp_path) / ".commit-id-1a2b3c4d.lock"
    stale.write_text("crashed replica")
    os.utime(stale, (time.time() - 3600, time.time() - 3600))
    stage(tmp_path, conversation, "fresh-1a2b3c4d", {"index.html": b"new"}, kind=sc.BASE_KIND_CREATE)

    assert _apply(tmp_path, conversation, "fresh-1a2b3c4d", expect_existing=False).status == "saved"
    assert _leftovers(tmp_path) == []


def test_two_creates_of_one_id_save_only_the_first(tmp_path, monkeypatch):
    first, second = uuid4(), uuid4()
    monkeypatch.setattr(apply_mod, "ID_LOCK_WAIT_S", 0.1)
    stage(tmp_path, first, "report-1a2b3c4d", {"index.html": b"one"}, kind=sc.BASE_KIND_CREATE)
    stage(tmp_path, second, "copy-1a2b3c4d", {"index.html": b"two"}, kind=sc.BASE_KIND_CREATE)
    taken = apply_mod._id_taken
    inside = []

    def checked_twice(root, slug, artifact_id):
        # The second create runs while the first holds the lock: it must wait, not pass.
        if not inside:
            inside.append(slug)
            with pytest.raises(TimeoutError):
                _apply(tmp_path, second, "copy-1a2b3c4d", expect_existing=False)
        return taken(root, slug, artifact_id)

    monkeypatch.setattr(apply_mod, "_id_taken", checked_twice)
    assert _apply(tmp_path, first, "report-1a2b3c4d", expect_existing=False).status == "saved"
    monkeypatch.setattr(apply_mod, "_id_taken", taken)

    with pytest.raises(StagingRefused):
        _apply(tmp_path, second, "copy-1a2b3c4d", expect_existing=False)
    assert not (shared_root(tmp_path) / "copy-1a2b3c4d").exists()


@pytest.mark.parametrize("lists", [None, PathLists(changed=("index.html",), deleted=())])
def test_a_new_artifact_whose_metadata_write_failed_is_completed_by_the_next_commit(tmp_path, monkeypatch, lists):
    conversation = uuid4()
    stage(tmp_path, conversation, "fresh-1a2b3c4d", {"index.html": b"new"}, kind=sc.BASE_KIND_CREATE)
    atomic_write = apply_mod.dir_atomic_write

    def fail_once(d, name, **kwargs):
        monkeypatch.setattr(apply_mod, "dir_atomic_write", atomic_write)
        raise OSError("disk full")

    monkeypatch.setattr(apply_mod, "dir_atomic_write", fail_once)
    with pytest.raises(OSError):
        _apply(tmp_path, conversation, "fresh-1a2b3c4d", expect_existing=False)
    folder = shared_root(tmp_path) / "fresh-1a2b3c4d"
    assert (folder / "index.html").exists() and not (folder / "metadata.json").exists()
    assert "fresh-1a2b3c4d" not in artifact_folders_below(base=shared_root(tmp_path)).found

    assert _apply(tmp_path, conversation, "fresh-1a2b3c4d", lists=lists, expect_existing=False).status == "saved"

    written = json.loads((folder / "metadata.json").read_text())
    assert written["id"] == "1a2b3c4d" + "0" * 24
    assert "fresh-1a2b3c4d" in artifact_folders_below(base=shared_root(tmp_path)).found
    assert _leftovers(tmp_path) == []


def test_an_empty_folder_at_the_slug_becomes_the_new_artifact(tmp_path):
    conversation = uuid4()
    (shared_root(tmp_path) / "fresh-1a2b3c4d").mkdir()
    stage(tmp_path, conversation, "fresh-1a2b3c4d", {"index.html": b"new"}, kind=sc.BASE_KIND_CREATE)

    assert _apply(tmp_path, conversation, "fresh-1a2b3c4d", expect_existing=False).status == "saved"

    folder = shared_root(tmp_path) / "fresh-1a2b3c4d"
    assert (folder / "index.html").read_bytes() == b"new"
    assert json.loads((folder / "metadata.json").read_text())["id"] == "1a2b3c4d" + "0" * 24


def test_a_folder_without_metadata_is_not_completed_with_an_id_of_another_name(tmp_path):
    conversation = uuid4()
    folder = shared_root(tmp_path) / "fresh-1a2b3c4d"
    folder.mkdir()
    meta = metadata("fresh-1a2b3c4d")
    meta["id"] = "deadbeef" + "0" * 24
    stage(tmp_path, conversation, "fresh-1a2b3c4d", {"index.html": b"new"}, kind=sc.BASE_KIND_CREATE, meta=meta)

    with pytest.raises(StagingRefused, match="the new artifact's id does not match its folder name"):
        _apply(tmp_path, conversation, "fresh-1a2b3c4d", expect_existing=False)

    assert list(folder.iterdir()) == []


def test_a_folder_without_metadata_is_not_completed_with_an_id_another_folder_holds(tmp_path):
    conversation = uuid4()
    shared_artifact(tmp_path, "report-1a2b3c4d", {"index.html": b"v1"})
    folder = shared_root(tmp_path) / "copy-1a2b3c4d"
    folder.mkdir()
    stage(tmp_path, conversation, "copy-1a2b3c4d", {"index.html": b"copy"}, kind=sc.BASE_KIND_CREATE)

    with pytest.raises(StagingRefused, match="another artifact already has this id"):
        _apply(tmp_path, conversation, "copy-1a2b3c4d", expect_existing=False)

    assert list(folder.iterdir()) == []
    assert _leftovers(tmp_path) == []
