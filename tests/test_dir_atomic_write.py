"""One helper replaces a file in a pinned folder, durably and without
following a link.

`dir_atomic_write` writes the new bytes beside the name, syncs them, renames
them over the name and syncs the folder. The artifact journal, artifact
metadata and the source's folder sync all go through it or its `dir_fsync`.
"""
from __future__ import annotations

import errno
import json
import os
import stat
from pathlib import Path

import pytest

from cowork.common import paths
from cowork.common.paths import dir_atomic_write, is_staged_copy, pinned_dir
from cowork.services import artifact_identity, artifact_journal, artifact_revisions
from cowork.services.artifact_identity import ensure_full_id
from cowork.services.artifact_metadata import ArtifactMetadata
from cowork.services.artifact_revisions import current_source, save_source

POSIX = pytest.mark.skipif(os.name == "nt", reason="Windows has no dir_fd and keeps no permission bits")


def _leftovers(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir() if path.name.endswith(".tmp"))


def test_a_write_lands_private_and_leaves_no_temporary_file(tmp_path):
    with pinned_dir(tmp_path) as folder:
        dir_atomic_write(folder, "record.json", content=b"{}\n")

    assert (tmp_path / "record.json").read_bytes() == b"{}\n"
    assert _leftovers(tmp_path) == []


@POSIX
def test_a_write_takes_the_mode_it_is_given_and_is_private_without_one(tmp_path):
    with pinned_dir(tmp_path) as folder:
        dir_atomic_write(folder, "shared.json", content=b"{}", mode=0o644)
        dir_atomic_write(folder, "private.json", content=b"{}")

    assert stat.S_IMODE((tmp_path / "shared.json").stat().st_mode) == 0o644
    assert stat.S_IMODE((tmp_path / "private.json").stat().st_mode) == 0o600


@POSIX
def test_a_link_at_the_name_is_replaced_and_its_target_is_untouched(tmp_path):
    target = tmp_path / "elsewhere.txt"
    target.write_text("someone else's", encoding="utf-8")
    (tmp_path / "record.json").symlink_to(target)

    with pinned_dir(tmp_path) as folder:
        dir_atomic_write(folder, "record.json", content=b"ours")

    assert not (tmp_path / "record.json").is_symlink()
    assert (tmp_path / "record.json").read_bytes() == b"ours"
    assert target.read_text(encoding="utf-8") == "someone else's"


@POSIX
def test_a_second_name_at_the_name_is_replaced_and_the_first_keeps_its_bytes(tmp_path):
    first = tmp_path / "first.txt"
    first.write_text("before", encoding="utf-8")
    os.link(first, tmp_path / "record.json")

    with pinned_dir(tmp_path) as folder:
        dir_atomic_write(folder, "record.json", content=b"after")

    assert (tmp_path / "record.json").read_bytes() == b"after"
    assert first.read_text(encoding="utf-8") == "before"
    assert first.stat().st_nlink == 1


@POSIX
@pytest.mark.parametrize("plant", [os.symlink, os.link], ids=["symbolic-link", "hard-link"])
def test_a_link_planted_at_the_temporary_name_is_never_written_through(tmp_path, monkeypatch, plant):
    target = tmp_path / "outside" / "secret.txt"
    target.parent.mkdir()
    target.write_text("someone else's", encoding="utf-8")
    folder_path = tmp_path / "folder"
    folder_path.mkdir()
    (folder_path / "record.json").write_bytes(b"old")
    monkeypatch.setattr(paths.secrets, "token_hex", lambda size: "0" * 2 * size)
    plant(target, folder_path / f"{paths._staged_copy_prefix('record.json')}{'0' * 16}.tmp")

    with pinned_dir(folder_path) as folder, pytest.raises(OSError):
        dir_atomic_write(folder, "record.json", content=b"new")

    assert target.read_text(encoding="utf-8") == "someone else's"
    assert (folder_path / "record.json").read_bytes() == b"old"


@POSIX
def test_the_file_and_then_its_folder_are_synced(tmp_path, monkeypatch):
    synced: list[str] = []
    real_fsync = os.fsync

    def fsync(fd):
        synced.append("folder" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        real_fsync(fd)

    monkeypatch.setattr(paths.os, "fsync", fsync)
    with pinned_dir(tmp_path) as folder:
        dir_atomic_write(folder, "record.json", content=b"{}")

    assert synced == ["file", "folder"]


def test_a_write_that_fails_leaves_the_old_file_and_no_temporary_file(tmp_path, monkeypatch):
    (tmp_path / "record.json").write_bytes(b"old")

    def fail(_fd):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(paths.os, "fsync", fail)
    with pinned_dir(tmp_path) as folder, pytest.raises(OSError, match="No space left"):
        dir_atomic_write(folder, "record.json", content=b"new")

    assert (tmp_path / "record.json").read_bytes() == b"old"
    assert _leftovers(tmp_path) == []


#: Names near the volumes' limits: 250 bytes, and 255 bytes in CJK characters of 3 bytes each, the most ext4
#: takes (APFS counts 255 characters). A staged copy's name built on either would pass the limit.
LONG_NAMES = [
    pytest.param("n" * 247 + ".json", id="250-bytes"),
    pytest.param("\u8b70" * 84 + ".md", id="cjk-255-bytes"),
]


@pytest.mark.parametrize("name", LONG_NAMES)
@pytest.mark.parametrize("create_only", [False, True], ids=["replace", "create-only"])
def test_a_name_at_the_volumes_limit_gets_its_copy_staged_beside_it(tmp_path, monkeypatch, name, create_only):
    staged: list[str] = []
    real_open = paths.dir_open

    def spy(folder, child, *args, **kwargs):
        staged.append(child)
        return real_open(folder, child, *args, **kwargs)

    if not create_only:
        (tmp_path / name).write_bytes(b"old")
    monkeypatch.setattr(paths, "dir_open", spy)
    with pinned_dir(tmp_path) as folder:
        dir_atomic_write(folder, name, content=b"new", create_only=create_only)

    assert (tmp_path / name).read_bytes() == b"new"
    copy, = staged
    assert len(copy) == len(copy.encode()) == 41
    assert is_staged_copy(copy, of=name)
    assert not is_staged_copy(copy, of=name[1:])
    assert sorted(path.name for path in tmp_path.iterdir()) == [name]


@pytest.mark.parametrize("length", [3, 4, 8, 217, 255])
def test_a_staged_copy_is_never_longer_than_the_name_the_copy_had_before(tmp_path, monkeypatch, length):
    """A Windows path without long paths holds 260 characters, so a short name in a long folder path needs a
    short copy too. The copy was named ``.{name}.{32 hex}.tmp`` before it took a name of fixed length, and no name
    of 3 or more characters gets a longer one now."""
    staged: list[str] = []
    real_open = paths.dir_open

    def spy(folder, child, *args, **kwargs):
        staged.append(child)
        return real_open(folder, child, *args, **kwargs)

    name = ("n" * length)[:-3] + ".md" if length > 3 else "n.m"
    monkeypatch.setattr(paths, "dir_open", spy)
    with pinned_dir(tmp_path) as folder:
        dir_atomic_write(folder, name, content=b"new")

    copy, = staged
    assert len(copy) <= len(f".{name}.{'0' * 32}.tmp")
    assert is_staged_copy(copy, of=name)


def test_a_staged_copy_names_only_its_own_child():
    """The purge and a skill's update remove a staged copy by its child's name, so a name that only looks like
    one, another child's copy, the name an older build gave a copy and an editor's own temporary file, never
    counts."""
    random = "0123456789abcdef"
    own = f"{paths._staged_copy_prefix('notes.md')}{random}.tmp"
    assert len(own) == 41 and is_staged_copy(own, of="notes.md")
    for other in (
        f"{paths._staged_copy_prefix('notes.md.bak')}{random}.tmp",
        f"{paths._staged_copy_prefix('notes.md')}{random}0.tmp",
        f"{paths._staged_copy_prefix('notes.md')}{random[:-1]}.tmp",
        f"{paths._staged_copy_prefix('notes.md')}{random.upper()}.tmp",
        f"{paths._staged_copy_prefix('notes.md')}draft.tmp",
        f".notes.md.{random * 2}.tmp",
        f"{paths._staged_copy_prefix('notes.md')}{random}.tmp.swp",
    ):
        assert not is_staged_copy(other, of="notes.md"), other


def test_a_folder_that_cannot_be_synced_still_takes_the_write(tmp_path, monkeypatch):
    def fail(_folder):
        raise OSError(22, "Invalid argument")

    monkeypatch.setattr(paths, "dir_fsync", fail)
    with pinned_dir(tmp_path) as folder:
        dir_atomic_write(folder, "record.json", content=b"new")

    assert (tmp_path / "record.json").read_bytes() == b"new"


@pytest.mark.parametrize("name", ["", ".", "..", "../escaped.json", "a/b.json", "a\\b.json", "a\0b"])
def test_a_name_with_more_than_one_part_is_refused_before_any_open(tmp_path, monkeypatch, name):
    def unexpected(*_args, **_kwargs):
        raise AssertionError("opened a file")

    monkeypatch.setattr(paths, "dir_open", unexpected)
    with pinned_dir(tmp_path) as folder, pytest.raises(ValueError):
        dir_atomic_write(folder, name, content=b"{}")


def _unsupported(code: int):
    """Fail a hard link or an exclusive rename as a volume that can't make one fails it."""

    def refuse(*_args, **_kwargs):
        raise OSError(code, os.strerror(code))

    return refuse


@POSIX
def test_a_hard_link_refused_with_enotsup_falls_back_to_the_exclusive_rename(tmp_path, monkeypatch):
    """macOS exFAT refuses link() with ENOTSUP (45), which on macOS is not
    EOPNOTSUPP (102), so the exclusive rename must take ENOTSUP too."""
    monkeypatch.setattr(paths, "dir_link", _unsupported(errno.ENOTSUP))
    renamed: list[str] = []
    rename = paths.dir_rename_exclusively

    def spy(source, name, dest, new_name):
        renamed.append(new_name)
        rename(source, name, dest, new_name)

    monkeypatch.setattr(paths, "dir_rename_exclusively", spy)
    (tmp_path / "taken.md").write_bytes(b"theirs")

    with pinned_dir(tmp_path) as folder:
        dir_atomic_write(folder, "new.md", content=b"ours", create_only=True)
        with pytest.raises(FileExistsError):
            dir_atomic_write(folder, "taken.md", content=b"ours", create_only=True)

    assert renamed == ["new.md", "taken.md"]
    assert (tmp_path / "new.md").read_bytes() == b"ours"
    assert (tmp_path / "taken.md").read_bytes() == b"theirs"
    assert _leftovers(tmp_path) == []


@POSIX
@pytest.mark.parametrize("code", [errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL, errno.ENOSYS])
@pytest.mark.parametrize("planted", ["file", "symlink", "dangling-symlink"])
def test_a_volume_with_neither_a_hard_link_nor_an_exclusive_rename_creates_the_name_and_replaces_nothing(
    tmp_path, monkeypatch, code, planted,
):
    """exFAT on macOS answers both link() and renameatx_np(RENAME_EXCL) with
    ENOTSUP. A create-only write then opens the name itself with O_EXCL |
    O_NOFOLLOW: a free name gets the bytes and the mode, and anything at the
    name stays as it is and is never written through."""
    monkeypatch.setattr(paths, "dir_link", _unsupported(errno.ENOTSUP))
    monkeypatch.setattr(paths, "dir_rename_exclusively", _unsupported(code))
    victim = tmp_path / "victim.md"
    if planted == "file":
        (tmp_path / "taken.md").write_bytes(b"theirs")
    else:
        if planted == "symlink":
            victim.write_bytes(b"victim bytes")
        (tmp_path / "taken.md").symlink_to(victim)

    with pinned_dir(tmp_path) as folder:
        dir_atomic_write(folder, "new.md", content=b"ours", mode=0o640, create_only=True)
        with pytest.raises(FileExistsError):
            dir_atomic_write(folder, "taken.md", content=b"ours", create_only=True)

    assert (tmp_path / "new.md").read_bytes() == b"ours"
    assert stat.S_IMODE((tmp_path / "new.md").stat().st_mode) == 0o640
    if planted == "file":
        assert (tmp_path / "taken.md").read_bytes() == b"theirs"
    else:
        assert (tmp_path / "taken.md").is_symlink()
    if planted == "symlink":
        assert victim.read_bytes() == b"victim bytes"
    if planted == "dangling-symlink":
        assert not victim.exists()
    assert _leftovers(tmp_path) == []


@POSIX
def test_a_failed_exclusive_create_removes_the_file_it_made(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "dir_link", _unsupported(errno.ENOTSUP))
    monkeypatch.setattr(paths, "dir_rename_exclusively", _unsupported(errno.ENOTSUP))
    synced: list[int] = []
    real_fsync = os.fsync

    def full_disk_on_the_second_file(fd):
        # The temporary copy syncs first, then the name the fallback writes.
        synced.append(fd)
        if len(synced) == 2:
            raise OSError(errno.ENOSPC, "No space left on device")
        real_fsync(fd)

    monkeypatch.setattr(paths.os, "fsync", full_disk_on_the_second_file)
    with pinned_dir(tmp_path) as folder, pytest.raises(OSError, match="No space left"):
        dir_atomic_write(folder, "new.md", content=b"ours", create_only=True)

    assert sorted(path.name for path in tmp_path.iterdir()) == []


@POSIX
@pytest.mark.parametrize("sync", ["renames-its-file-over-it", "removes-it"])
def test_an_exclusive_create_whose_name_a_sync_takes_while_it_writes_raises_and_leaves_the_name_alone(tmp_path, sync):
    """Between two chunks, a sync renames its own file over the name the write made, or removes it, so the second
    chunk goes into a file no name holds. The write raises ``FileExistsError`` rather than count, and whatever the
    sync left at the name stays."""
    theirs = b"The sync's copy.\n"

    def chunks():
        yield b"The first chunk.\n"
        if sync == "removes-it":
            (tmp_path / "page.md").unlink()
        else:
            (tmp_path / ".sync-download").write_bytes(theirs)
            (tmp_path / ".sync-download").replace(tmp_path / "page.md")
        yield b"The second chunk.\n"

    with pinned_dir(tmp_path) as folder, pytest.raises(FileExistsError):
        paths.dir_create_exclusively(folder, "page.md", chunks=chunks())

    left = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    assert left == ({"page.md": theirs} if sync == "renames-its-file-over-it" else {})


def test_before_replace_runs_after_the_copy_is_synced_and_its_refusal_keeps_the_name(tmp_path, monkeypatch):
    (tmp_path / "record.json").write_bytes(b"old")
    order: list[str] = []
    real_fsync = os.fsync

    def fsync(fd):
        order.append("sync")
        real_fsync(fd)

    def changed() -> None:
        order.append("check")
        (tmp_path / "record.json").write_bytes(b"theirs")
        raise FileExistsError(errno.EEXIST, "the name changed")

    monkeypatch.setattr(paths.os, "fsync", fsync)
    with pinned_dir(tmp_path) as folder, pytest.raises(FileExistsError):
        dir_atomic_write(folder, "record.json", content=b"new", before_replace=changed)

    assert order == ["sync", "check"]
    assert (tmp_path / "record.json").read_bytes() == b"theirs"
    assert _leftovers(tmp_path) == []


# ── its callers ──────────────────────────────────────────────────────────────


@pytest.fixture
def artifact(tmp_path) -> tuple[Path, dict, str]:
    folder = tmp_path / "alice" / ".anton" / "artifacts" / "report"
    folder.mkdir(parents=True)
    metadata = {"id": "a1b2c3d4", "slug": "report", "name": "Report", "type": "document", "primary": "brief.md"}
    (folder / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (folder / "brief.md").write_text("# First\n", encoding="utf-8")
    return folder, metadata, "brief.md"


def _spy(monkeypatch, module, name: str) -> list[str]:
    calls: list[str] = []
    real = getattr(module, name)

    def spy(folder, child, *args, **kwargs):
        calls.append(child)
        return real(folder, child, *args, **kwargs)

    monkeypatch.setattr(module, name, spy)
    return calls


def test_the_journal_and_the_metadata_write_through_the_helper(artifact, monkeypatch):
    folder, metadata, _ = artifact
    journal_writes = _spy(monkeypatch, artifact_journal, "dir_atomic_write")
    metadata_writes = _spy(monkeypatch, artifact_identity, "dir_atomic_write")

    artifact_id, metadata = ensure_full_id(folder, ArtifactMetadata.model_validate(metadata))
    current_source(folder, metadata, artifact_id)

    assert metadata_writes == ["metadata.json"]
    assert "manifest.json" in journal_writes


def test_a_source_save_syncs_the_sources_folder_through_dir_fsync(artifact, monkeypatch):
    folder, metadata, _ = artifact
    artifact_id, metadata = ensure_full_id(folder, ArtifactMetadata.model_validate(metadata))
    head = current_source(folder, metadata, artifact_id)["revision"]
    synced: list[Path] = []
    real = artifact_revisions.dir_fsync

    def spy(pinned):
        synced.append(pinned.path)
        real(pinned)

    monkeypatch.setattr(artifact_revisions, "dir_fsync", spy)
    save_source(folder, metadata, artifact_id, content="# Second\n", expected_revision_id=head["id"])

    assert synced == [folder]


#: 2026-01-01 with nanoseconds, in whole 100 ns, which NTFS keeps.
KEPT_NS = 1_767_225_600_123_456_700


def test_dir_utime_gives_a_file_its_times_to_the_nanosecond(tmp_path):
    (tmp_path / "page.md").write_bytes(b"# Page\n")

    with pinned_dir(tmp_path) as folder:
        paths.dir_utime(folder, "page.md", ns=(KEPT_NS, KEPT_NS))

    info = (tmp_path / "page.md").stat()
    assert (info.st_atime_ns, info.st_mtime_ns) == (KEPT_NS, KEPT_NS)


@POSIX
def test_dir_utime_gives_a_link_at_the_name_its_own_times_and_leaves_its_target_alone(tmp_path):
    target = tmp_path / "elsewhere.md"
    target.write_text("someone else's", encoding="utf-8")
    before = target.stat().st_mtime_ns
    (tmp_path / "page.md").symlink_to(target)

    with pinned_dir(tmp_path) as folder:
        paths.dir_utime(folder, "page.md", ns=(KEPT_NS, KEPT_NS))

    assert target.stat().st_mtime_ns == before
    assert os.lstat(tmp_path / "page.md").st_mtime_ns == KEPT_NS


@pytest.mark.parametrize("name", ["", ".", "..", "../escaped.md", "a/b.md", "a\\b.md", "a\0b"])
def test_dir_utime_refuses_a_name_with_more_than_one_part(tmp_path, name):
    with pinned_dir(tmp_path) as folder, pytest.raises(ValueError):
        paths.dir_utime(folder, name, ns=(KEPT_NS, KEPT_NS))
