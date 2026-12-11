"""The file steps of adopting a conversation's staged new artifacts."""
from __future__ import annotations

import errno
import json
import os
import time
from uuid import uuid4

import pytest
from anton.core.artifacts import staging_contract as sc

from cowork.services import artifact_adopt_files as files
from cowork.services.artifact_staging_read import StagingRefused
from tests._staging import metadata, shared_artifact, shared_root, stage, staging_root

SLUG = "fresh-1a2b3c4d"


def _move(project_path, conversation, slug, **kwargs):
    """move_staged with the id the checks before it would have read."""
    try:
        meta = json.loads((staging_root(project_path, conversation) / slug / "metadata.json").read_text())
        artifact_id = meta["id"]
    except (OSError, ValueError, KeyError, TypeError):
        artifact_id = ""
    return files.move_staged(project_path, conversation, slug, artifact_id=artifact_id, **kwargs)


def test_no_staging_folder_takes_no_lock_and_holds_nothing(tmp_path):
    conversation = uuid4()

    assert files.take_adopt_lock(tmp_path, conversation) is None
    assert files.staged_slugs(tmp_path, conversation) == []
    assert files.staging_present(tmp_path, conversation) is False


def test_a_staging_folder_without_a_staged_slug_takes_no_lock(tmp_path):
    conversation = uuid4()
    root = staging_root(tmp_path, conversation)
    root.mkdir(parents=True)
    (root / ".hidden").mkdir()

    assert files.take_adopt_lock(tmp_path, conversation) is None
    assert not (root / sc.ADOPT_LOCK_NAME).exists()


def test_the_lock_is_taken_once_and_released_by_its_holder(tmp_path):
    conversation = uuid4()
    stage(tmp_path, conversation, SLUG, {"index.html": b"new"})

    lock = files.take_adopt_lock(tmp_path, conversation)

    assert isinstance(lock, files.AdoptLock)
    assert files.take_adopt_lock(tmp_path, conversation) == files.LOCK_BUSY
    files.release_adopt_lock(tmp_path, conversation, lock)
    assert not (staging_root(tmp_path, conversation) / sc.ADOPT_LOCK_NAME).exists()


def test_a_stale_lock_is_taken_over(tmp_path):
    conversation = uuid4()
    stage(tmp_path, conversation, SLUG, {"index.html": b"new"})
    held = staging_root(tmp_path, conversation) / sc.ADOPT_LOCK_NAME
    held.write_text("a stopped replica")
    old = time.time() - sc.ADOPT_LOCK_STALE_S - 60
    os.utime(held, (old, old))

    assert isinstance(files.take_adopt_lock(tmp_path, conversation), files.AdoptLock)


def test_a_refreshed_lock_does_not_go_stale(tmp_path):
    conversation = uuid4()
    stage(tmp_path, conversation, SLUG, {"index.html": b"new"})
    assert isinstance(files.take_adopt_lock(tmp_path, conversation), files.AdoptLock)
    held = staging_root(tmp_path, conversation) / sc.ADOPT_LOCK_NAME
    old = time.time() - sc.ADOPT_LOCK_STALE_S - 60
    os.utime(held, (old, old))

    files.refresh_adopt_lock(tmp_path, conversation)

    assert files.take_adopt_lock(tmp_path, conversation) == files.LOCK_BUSY


def test_refreshing_without_a_staging_folder_does_nothing(tmp_path):
    files.refresh_adopt_lock(tmp_path, uuid4())


def test_a_lock_another_adoption_took_over_is_left_to_it(tmp_path):
    conversation = uuid4()
    stage(tmp_path, conversation, SLUG, {"index.html": b"new"})
    lock = files.take_adopt_lock(tmp_path, conversation)
    held = staging_root(tmp_path, conversation) / sc.ADOPT_LOCK_NAME
    held.write_bytes(b"another holder\n")

    files.release_adopt_lock(tmp_path, conversation, lock)

    assert held.read_bytes() == b"another holder\n"


@pytest.mark.parametrize("linked", [".anton", "artifact-staging"])
def test_a_link_on_the_way_to_staging_is_refused_and_the_shared_root_untouched(tmp_path, linked):
    conversation = uuid4()
    victim = shared_artifact(tmp_path, "victim-1a2b3c4d", {"index.html": b"v1"})
    workspace = tmp_path / "conversations" / str(conversation)
    workspace.mkdir(parents=True)
    if linked == ".anton":
        # Followed, the project's own .anton would lead staging into the shared root.
        (tmp_path / ".anton" / "artifact-staging").symlink_to(shared_root(tmp_path))
        (workspace / ".anton").symlink_to(tmp_path / ".anton")
    else:
        (workspace / ".anton").mkdir()
        (workspace / ".anton" / "artifact-staging").symlink_to(shared_root(tmp_path))

    with pytest.raises(StagingRefused):
        files.take_adopt_lock(tmp_path, conversation)

    assert files.staging_present(tmp_path, conversation) is True
    assert (victim / "index.html").read_bytes() == b"v1"
    assert not (shared_root(tmp_path) / sc.ADOPT_LOCK_NAME).exists()


def test_only_real_folders_named_like_slugs_are_staged(tmp_path):
    conversation = uuid4()
    stage(tmp_path, conversation, SLUG, {"index.html": b"new"})
    root = staging_root(tmp_path, conversation)
    (root / ".hidden").mkdir()
    (root / "a-file").write_text("x")
    (root / "linked-2b3c4d5e").symlink_to(root / SLUG)
    (root / sc.ADOPT_LOCK_NAME).write_text("")

    assert files.staged_slugs(tmp_path, conversation) == [SLUG]
    assert files.staging_present(tmp_path, conversation) is True


def test_remove_staged_removes_the_folder_and_never_follows_a_link(tmp_path):
    conversation = uuid4()
    stage(tmp_path, conversation, SLUG, {"index.html": b"new"})
    victim = shared_artifact(tmp_path, "victim-2b3c4d5e", {"index.html": b"v1"})
    (staging_root(tmp_path, conversation) / "linked").symlink_to(victim)

    assert files.remove_staged(tmp_path, conversation, SLUG) is True
    # A link is removed itself and never counts as a folder that held entries.
    assert files.remove_staged(tmp_path, conversation, "linked") is False

    assert not (staging_root(tmp_path, conversation) / SLUG).exists()
    assert not (staging_root(tmp_path, conversation) / "linked").is_symlink()
    assert (victim / "index.html").read_bytes() == b"v1"


def test_remove_staged_tells_an_empty_folder_from_one_with_entries(tmp_path):
    conversation = uuid4()
    empty = staging_root(tmp_path, conversation) / SLUG
    empty.mkdir(parents=True)
    hidden_only = staging_root(tmp_path, conversation) / "other-2b3c4d5e"
    hidden_only.mkdir()
    (hidden_only / ".partial").write_text("x")

    assert files.remove_staged(tmp_path, conversation, SLUG) is False
    assert files.remove_staged(tmp_path, conversation, "other-2b3c4d5e") is True
    assert files.remove_staged(tmp_path, conversation, "missing-3c4d5e6f") is False
    assert not empty.exists() and not hidden_only.exists()


def _inspect(project, conversation, slug=SLUG):
    return files.inspect_staged(project, conversation, slug)


def test_a_new_artifact_is_ready_with_its_name_and_size(tmp_path):
    conversation = uuid4()
    folder = stage(tmp_path, conversation, SLUG, {"index.html": b"new", "data/x.csv": b"1,2"})
    meta_size = (folder / "metadata.json").stat().st_size

    assert _inspect(tmp_path, conversation) == files.Inspection(
        "ready", "Report", total_bytes=3 + 3 + meta_size, artifact_id=metadata(SLUG)["id"],
    )


def test_a_slug_an_artifact_holds_is_taken(tmp_path):
    conversation = uuid4()
    shared_artifact(tmp_path, SLUG, {"index.html": b"theirs"})
    stage(tmp_path, conversation, SLUG, {"index.html": b"mine"})

    assert _inspect(tmp_path, conversation) == files.Inspection("exists", "Report")


@pytest.mark.parametrize("what", ["file", "link"])
def test_anything_but_a_real_folder_at_the_slug_takes_it(tmp_path, what):
    conversation = uuid4()
    target = shared_root(tmp_path) / SLUG
    if what == "file":
        target.write_text("x")
    else:
        target.symlink_to(tmp_path)
    stage(tmp_path, conversation, SLUG, {"index.html": b"mine"})

    assert _inspect(tmp_path, conversation).status == "exists"


def test_an_empty_folder_at_the_slug_does_not_take_it(tmp_path):
    conversation = uuid4()
    (shared_root(tmp_path) / SLUG).mkdir()
    stage(tmp_path, conversation, SLUG, {"index.html": b"new"})

    assert _inspect(tmp_path, conversation).status == "ready"


@pytest.mark.parametrize("bad_id", ["deadbeef" + "0" * 24, "1a2b3c4d", "1A2B3C4D" + "0" * 24, 7, None])
def test_a_new_artifact_needs_the_canonical_id_of_its_folder_name(tmp_path, bad_id):
    conversation = uuid4()
    meta = metadata(SLUG)
    meta["id"] = bad_id
    stage(tmp_path, conversation, SLUG, {"index.html": b"new"}, meta=meta)

    assert _inspect(tmp_path, conversation) == files.Inspection("refused", "Report", reason="invalid_id")


@pytest.mark.parametrize("content", [None, b"{not json", b"[1]"])
def test_a_missing_or_broken_metadata_file_is_an_invalid_id(tmp_path, content):
    conversation = uuid4()
    folder = stage(tmp_path, conversation, SLUG, {"index.html": b"new"})
    if content is None:
        (folder / "metadata.json").unlink()
    else:
        (folder / "metadata.json").write_bytes(content)

    assert _inspect(tmp_path, conversation) == files.Inspection("refused", SLUG, reason="invalid_id")


@pytest.mark.parametrize("slug", ["fresh-1a2b3c4d-2", "sales-report-12345678", "sales-report-12345678-3"])
def test_ids_of_counted_and_digit_slugs_are_accepted(tmp_path, slug):
    conversation = uuid4()
    stage(tmp_path, conversation, slug, {"index.html": b"new"})

    assert _inspect(tmp_path, conversation, slug).status == "ready"


def test_an_id_another_folder_holds_is_invalid(tmp_path):
    conversation = uuid4()
    shared_artifact(tmp_path, "report-1a2b3c4d", {"index.html": b"v1"})
    stage(tmp_path, conversation, "copy-1a2b3c4d", {"index.html": b"copy"})

    assert _inspect(tmp_path, conversation, "copy-1a2b3c4d").reason == "invalid_id"


def test_too_many_files_is_too_large(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "COMMIT_MAX_FILES", 2)
    conversation = uuid4()
    stage(tmp_path, conversation, SLUG, {"a.txt": b"1", "b.txt": b"2", "c.txt": b"3"})

    assert _inspect(tmp_path, conversation) == files.Inspection("refused", "Report", reason="too_large")


def test_a_metadata_file_past_its_limit_is_too_large(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "METADATA_MAX_BYTES", 64)
    conversation = uuid4()
    stage(tmp_path, conversation, SLUG, {"index.html": b"new"})

    inspection = _inspect(tmp_path, conversation)

    assert (inspection.status, inspection.reason) == ("refused", "too_large")


def test_a_staged_folder_that_is_gone_or_a_link_is_not_inspected(tmp_path):
    conversation = uuid4()
    stage(tmp_path, conversation, SLUG, {"index.html": b"new"})
    (staging_root(tmp_path, conversation) / "linked-2b3c4d5e").symlink_to(staging_root(tmp_path, conversation) / SLUG)

    assert _inspect(tmp_path, conversation, "missing-3c4d5e6f") is None
    assert _inspect(tmp_path, conversation, "linked-2b3c4d5e") is None


def test_the_name_is_one_bounded_line(tmp_path):
    conversation = uuid4()
    stage(tmp_path, conversation, SLUG, {"index.html": b"new"}, meta=metadata(SLUG, name="Sales\nreport  " + "x" * 300))

    assert _inspect(tmp_path, conversation).name == ("Sales report " + "x" * 300)[:120]


def _leftovers(project) -> list[str]:
    return sorted(
        p.name for p in shared_root(project).iterdir() if p.name.startswith((files.NEW_PREFIX, files.ID_LOCK_PREFIX))
    )


def test_a_new_artifact_appears_whole_in_one_rename(tmp_path, monkeypatch):
    conversation = uuid4()
    stage(tmp_path, conversation, SLUG, {"index.html": b"new", "data/x.csv": b"1"})
    seen = []
    copy_in = files._copy_in

    def watch(*args, **kwargs):
        seen.append((shared_root(tmp_path) / SLUG).exists())
        return copy_in(*args, **kwargs)

    monkeypatch.setattr(files, "_copy_in", watch)

    assert _move(tmp_path, conversation, SLUG) == ()

    folder = shared_root(tmp_path) / SLUG
    assert seen and not any(seen)
    assert (folder / "index.html").read_bytes() == b"new"
    assert (folder / "data" / "x.csv").read_bytes() == b"1"
    assert json.loads((folder / "metadata.json").read_text())["id"] == "1a2b3c4d" + "0" * 24
    assert not (staging_root(tmp_path, conversation) / SLUG).exists()
    assert _leftovers(tmp_path) == []


def test_title_and_stable_id_never_come_from_staging(tmp_path):
    conversation = uuid4()
    stage(tmp_path, conversation, SLUG, {"index.html": b"new"},
          meta=metadata(SLUG, title="forged", stableId="someone-elses"))

    _move(tmp_path, conversation, SLUG)

    written = json.loads((shared_root(tmp_path) / SLUG / "metadata.json").read_text())
    assert "title" not in written and "stableId" not in written
    assert written["name"] == "Report"


def test_protected_names_are_never_adopted(tmp_path):
    conversation = uuid4()
    protected = {name: b"x" for name in sc.COMMIT_PROTECTED_NAMES}
    stage(tmp_path, conversation, SLUG, {"index.html": b"new", **protected})

    _move(tmp_path, conversation, SLUG)

    assert sorted(p.name for p in (shared_root(tmp_path) / SLUG).iterdir()) == ["index.html", "metadata.json"]


def test_links_and_special_files_are_skipped_and_the_rest_adopted(tmp_path):
    conversation = uuid4()
    folder = stage(tmp_path, conversation, SLUG, {"index.html": b"new", "data/x.csv": b"1"})
    (folder / "latest.csv").symlink_to(folder / "data" / "x.csv")
    os.mkfifo(folder / "pipe")

    assert _move(tmp_path, conversation, SLUG) == ("latest.csv", "pipe")

    adopted = shared_root(tmp_path) / SLUG
    assert not (adopted / "latest.csv").exists() and not (adopted / "pipe").exists()
    assert (adopted / "data" / "x.csv").read_bytes() == b"1"


def test_an_executable_keeps_its_x_bit(tmp_path):
    conversation = uuid4()
    folder = stage(tmp_path, conversation, SLUG, {"run.sh": b"#!/bin/sh\n"})
    (folder / "run.sh").chmod(0o755)

    _move(tmp_path, conversation, SLUG)

    assert os.stat(shared_root(tmp_path) / SLUG / "run.sh").st_mode & 0o111


def test_a_file_changed_during_the_copy_fails_and_stays_staged(tmp_path, monkeypatch):
    conversation = uuid4()
    staged = stage(tmp_path, conversation, SLUG, {"index.html": b"half"})
    copy_in = files._copy_in

    def grow(source, parts, target, name, listed):
        result = copy_in(source, parts, target, name, listed)
        if parts == ("index.html",):
            with open(staged / "index.html", "ab") as handle:
                handle.write(b" and the rest")
        return result

    monkeypatch.setattr(files, "_copy_in", grow)

    with pytest.raises(files.StagedChanged):
        _move(tmp_path, conversation, SLUG)

    assert not (shared_root(tmp_path) / SLUG).exists()
    assert (staged / "index.html").read_bytes() == b"half and the rest"
    assert _leftovers(tmp_path) == []


def test_a_file_grown_after_the_walk_is_not_copied_past_its_listed_size(tmp_path, monkeypatch):
    conversation = uuid4()
    staged = stage(tmp_path, conversation, SLUG, {"index.html": b"small"})
    walk = files.walk_staged

    def grow(folder):
        listing = walk(folder)
        with open(staged / "index.html", "ab") as handle:
            handle.write(b"x" * 4096)
        return listing

    def unreached(*args):
        raise AssertionError("the copy itself must notice the new size")

    monkeypatch.setattr(files, "walk_staged", grow)
    monkeypatch.setattr(files, "_unchanged_since", unreached)

    with pytest.raises(files.StagedChanged):
        _move(tmp_path, conversation, SLUG)

    assert not (shared_root(tmp_path) / SLUG).exists()
    assert (staged / "index.html").stat().st_size == len(b"small") + 4096
    assert _leftovers(tmp_path) == []


def test_a_file_gone_during_the_copy_fails_and_stays_staged(tmp_path, monkeypatch):
    conversation = uuid4()
    staged = stage(tmp_path, conversation, SLUG, {"index.html": b"new", "style.css": b"x"})
    copy_in = files._copy_in

    def vanish(source, parts, target, name, listed):
        if parts == ("index.html",):
            (staged / "index.html").unlink()
        return copy_in(source, parts, target, name, listed)

    monkeypatch.setattr(files, "_copy_in", vanish)

    with pytest.raises(files.StagedChanged):
        _move(tmp_path, conversation, SLUG)

    assert not (shared_root(tmp_path) / SLUG).exists()
    assert staged.exists() and _leftovers(tmp_path) == []


def test_an_id_other_than_the_checked_one_is_refused(tmp_path):
    conversation = uuid4()
    staged = stage(tmp_path, conversation, SLUG, {"index.html": b"new"},
                   meta={**metadata(SLUG), "id": "1a2b3c4d" + "f" * 24})

    with pytest.raises(files.StagedChanged):
        files.move_staged(tmp_path, conversation, SLUG, artifact_id="1a2b3c4d" + "0" * 24)

    assert not (shared_root(tmp_path) / SLUG).exists()
    assert staged.exists() and _leftovers(tmp_path) == []


def test_an_io_error_leaves_the_staged_folder_and_no_trace(tmp_path, monkeypatch):
    conversation = uuid4()
    staged = stage(tmp_path, conversation, SLUG, {"index.html": b"new"})

    def fail(*args, **kwargs):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(files, "_copy_in", fail)

    with pytest.raises(OSError):
        _move(tmp_path, conversation, SLUG)

    assert staged.exists()
    assert not (shared_root(tmp_path) / SLUG).exists()
    assert _leftovers(tmp_path) == []


def test_an_empty_folder_at_the_slug_is_replaced(tmp_path):
    conversation = uuid4()
    (shared_root(tmp_path) / SLUG).mkdir()
    stage(tmp_path, conversation, SLUG, {"index.html": b"new"})

    _move(tmp_path, conversation, SLUG)

    assert (shared_root(tmp_path) / SLUG / "index.html").read_bytes() == b"new"


def test_the_folder_moved_aside_is_removed_after_the_id_lock_is_released(tmp_path, monkeypatch):
    conversation = uuid4()
    (shared_root(tmp_path) / SLUG).mkdir()
    (shared_root(tmp_path) / SLUG / "left.txt").write_bytes(b"x")
    stage(tmp_path, conversation, SLUG, {"index.html": b"new"})
    rmtree = files.dir_rmtree
    locks_held = []

    def watch(d, name):
        locks_held.append(_leftovers(tmp_path))
        return rmtree(d, name)

    monkeypatch.setattr(files, "dir_rmtree", watch)

    _move(tmp_path, conversation, SLUG)

    assert locks_held and all(not any(n.startswith(files.ID_LOCK_PREFIX) for n in held) for held in locks_held)
    assert sorted(p.name for p in (shared_root(tmp_path) / SLUG).iterdir()) == ["index.html", "metadata.json"]
    assert _leftovers(tmp_path) == []


def test_a_folder_an_interrupted_adoption_left_without_metadata_is_replaced(tmp_path, monkeypatch):
    conversation = uuid4()
    stage(tmp_path, conversation, SLUG, {"index.html": b"new"})
    atomic_write = files.dir_atomic_write

    def fail_once(d, name, **kwargs):
        monkeypatch.setattr(files, "dir_atomic_write", atomic_write)
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(files, "dir_atomic_write", fail_once)
    with pytest.raises(OSError):
        _move(tmp_path, conversation, SLUG)
    folder = shared_root(tmp_path) / SLUG
    assert (folder / "index.html").exists() and not (folder / "metadata.json").exists()
    assert files.inspect_staged(tmp_path, conversation, SLUG).status == "ready"

    _move(tmp_path, conversation, SLUG)

    assert json.loads((folder / "metadata.json").read_text())["id"] == "1a2b3c4d" + "0" * 24
    assert not (staging_root(tmp_path, conversation) / SLUG).exists()
    assert _leftovers(tmp_path) == []


def test_an_artifact_that_took_the_slug_meanwhile_is_left_alone(tmp_path):
    conversation = uuid4()
    stage(tmp_path, conversation, SLUG, {"index.html": b"mine"})
    shared_artifact(tmp_path, SLUG, {"index.html": b"theirs"})

    with pytest.raises(files.SlugTaken):
        _move(tmp_path, conversation, SLUG)

    assert (shared_root(tmp_path) / SLUG / "index.html").read_bytes() == b"theirs"
    assert (staging_root(tmp_path, conversation) / SLUG).exists()
    assert _leftovers(tmp_path) == []


def test_an_id_another_folder_took_meanwhile_is_refused_at_the_move(tmp_path):
    conversation = uuid4()
    shared_artifact(tmp_path, "report-1a2b3c4d", {"index.html": b"v1"})
    stage(tmp_path, conversation, "copy-1a2b3c4d", {"index.html": b"copy"})

    with pytest.raises(StagingRefused, match="another artifact already has this id"):
        _move(tmp_path, conversation, "copy-1a2b3c4d")

    assert not (shared_root(tmp_path) / "copy-1a2b3c4d").exists()
    assert _leftovers(tmp_path) == []


def test_a_held_id_lock_fails_the_move_and_leaves_nothing(tmp_path, monkeypatch):
    conversation = uuid4()
    monkeypatch.setattr(files, "ID_LOCK_WAIT_S", 0.1)
    (shared_root(tmp_path) / ".commit-id-1a2b3c4d.lock").write_text("other replica")
    stage(tmp_path, conversation, SLUG, {"index.html": b"new"})

    with pytest.raises(TimeoutError):
        _move(tmp_path, conversation, SLUG)

    assert not (shared_root(tmp_path) / SLUG).exists()
    assert _leftovers(tmp_path) == [".commit-id-1a2b3c4d.lock"]


def test_a_stale_id_lock_is_taken_over_and_released(tmp_path):
    conversation = uuid4()
    stale = shared_root(tmp_path) / ".commit-id-1a2b3c4d.lock"
    stale.write_text("crashed replica")
    os.utime(stale, (time.time() - 3600, time.time() - 3600))
    stage(tmp_path, conversation, SLUG, {"index.html": b"new"})

    _move(tmp_path, conversation, SLUG)

    assert (shared_root(tmp_path) / SLUG / "index.html").exists()
    assert _leftovers(tmp_path) == []


def test_an_id_lock_another_create_took_over_is_left_to_it(tmp_path, monkeypatch):
    conversation = uuid4()
    lock = shared_root(tmp_path) / ".commit-id-1a2b3c4d.lock"
    stage(tmp_path, conversation, SLUG, {"index.html": b"new"})
    place = files._place

    def taken_over(root, hidden, slug):
        lock.write_bytes(b"another create\n")
        return place(root, hidden, slug)

    monkeypatch.setattr(files, "_place", taken_over)

    _move(tmp_path, conversation, SLUG)

    assert lock.read_bytes() == b"another create\n"


def test_stale_hidden_folders_are_removed_and_fresh_ones_kept(tmp_path):
    conversation = uuid4()
    hidden = shared_root(tmp_path) / ".commit-new-old"
    hidden.mkdir()
    os.utime(hidden, (time.time() - 3600, time.time() - 3600))
    fresh_hidden = shared_root(tmp_path) / ".commit-new-running"
    fresh_hidden.mkdir()
    stage(tmp_path, conversation, SLUG, {"index.html": b"new"})

    _move(tmp_path, conversation, SLUG)

    assert not hidden.exists() and fresh_hidden.exists()
