"""A cloud turn's copy of its project's files (stage_project_files).

The pod mounts its conversation's folder and not the project, so before each
cloud turn the server copies the project's ordinary files into
``conversations/<id>/project-files/``. The pod can write that folder: the copy
never follows a link it planted, never trusts a copy it could have changed,
and keeps what it copied in a record outside the folder. A copy that can't
finish empties the folder, so the agent never reads a file the project no
longer has.
"""
from __future__ import annotations

import errno
import logging
import os
import shutil
import stat
import sys
import threading
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

import cowork.services.files as files
import cowork.services.project_file_copy as project_file_copy
import cowork.services.project_file_view as project_file_view
from cowork.db.scoped import TenantScope
from cowork.services.project_file_copy import (
    NOT_COPIED_FILENAME,
    NotCopiedFiles,
    NotCopiedReason,
    ProjectFileCopyLimits,
    ProjectFilesOutcome,
    stage_project_files,
)

ORG = "7a1c2d3e-4f5a-4b6c-8d7e-9f0a1b2c3d81"
USER = "8b2d3e4f-5a6b-4c7d-9e8f-0a1b2c3d4e81"
SCOPE = TenantScope(org_mode=True, org_id=ORG, user_id=USER)
MEMBER = {"X-User-Id": USER, "X-Organization-Id": ORG}
LIMITS = ProjectFileCopyLimits(max_file_bytes=1000, max_files=50, max_total_bytes=10_000, seconds=30.0)

posix_only = pytest.mark.skipif(os.name == "nt", reason="org mode runs on POSIX only")
not_root = pytest.mark.skipif(os.name != "nt" and os.geteuid() == 0, reason="root ignores folder modes")


def projects(org_id: str = ORG) -> Path:
    """The organization's projects store, where the server keeps a project's
    folder: ``<shared>/<org>/projects``."""
    from cowork.services.projects import projects_root

    return projects_root(scope=TenantScope(org_mode=True, org_id=org_id, user_id=USER))


@pytest.fixture
def project(org_deployment) -> Path:
    """A project folder of the organization, named for this test alone."""
    folder = projects() / f"research-{uuid4().hex[:8]}"
    folder.mkdir(parents=True)
    return folder


def write(root: Path, rel: str, content: str = "x") -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def stage(project: Path, conv: UUID, **limits):
    return stage_project_files(project, conv, scope=SCOPE, limits=LIMITS._replace(**limits))


def copy_of(project: Path, conv: UUID) -> Path:
    return project / "conversations" / str(conv) / "project-files"


def copied(project: Path, conv: UUID) -> dict[str, str]:
    """Every regular file in the conversation's copy but the not-copied list,
    by its path below the copy, with its text."""
    root = copy_of(project, conv)
    return {
        path.relative_to(root).as_posix(): path.read_text()
        for path in sorted(root.rglob("*"))
        if path.is_file() and not path.is_symlink() and path.name != NOT_COPIED_FILENAME
    }


def listing(project: Path, conv: UUID) -> NotCopiedFiles | None:
    path = copy_of(project, conv) / NOT_COPIED_FILENAME
    if not path.exists():
        return None
    return NotCopiedFiles.model_validate_json(path.read_bytes())


def not_copied(project: Path, conv: UUID) -> dict[str, NotCopiedReason]:
    listed = listing(project, conv)
    return {} if listed is None else {entry.path: entry.reason for entry in listed.files}


@posix_only
def test_the_projects_files_are_copied_with_their_folders(project):
    write(project, "chapter-1.md", "The porter kept the keys.")
    write(project, "data/sales.csv", "a,b\n1,2\n")
    conv = uuid4()

    result = stage(project, conv)

    assert copied(project, conv) == {"chapter-1.md": "The porter kept the keys.", "data/sales.csv": "a,b\n1,2\n"}
    assert (result.files, result.bytes, result.copied, result.not_copied, result.outcome) == (
        2, 33, 2, 0, ProjectFilesOutcome.STAGED,
    )
    assert not_copied(project, conv) == {}
    assert oct((copy_of(project, conv) / "chapter-1.md").stat().st_mode & 0o777) == oct(0o600)


@posix_only
def test_only_ordinary_files_are_copied(project, tmp_path):
    """Hidden entries, the server's folders at the project root, caches at
    any depth, OS files and anything that is not a regular file with one
    name stay out."""
    write(project, "keep.txt", "keep")
    for rel in (
        ".hidden.txt", ".anton/anton.md", ".anton/memory/rules.md", f"conversations/{uuid4()}/notes.md",
        "skills/house-style/SKILL.md", "Skills/x.md", "__pycache__/m.pyc", "data/__pycache__/m.pyc",
        "node_modules/x.js", "src/node_modules/x.js", "desktop.ini", "Thumbs.db",
    ):
        write(project, rel)
    outside = write(tmp_path, "outside/secret.txt", "secret")
    (project / "link.txt").symlink_to(outside)
    (project / "linked-folder").symlink_to(outside.parent, target_is_directory=True)
    os.link(write(project, "twice.txt"), project / "second-name.txt")
    os.mkfifo(project / "pipe")
    conv = uuid4()

    result = stage(project, conv)

    assert copied(project, conv) == {"keep.txt": "keep"}
    assert (result.files, result.outcome) == (1, ProjectFilesOutcome.STAGED)


@posix_only
def test_names_with_a_colon_or_a_backslash_route_and_are_copied(project):
    """The shared store and the upload route take such names, so a project
    whose only file has one still routes a cloud turn to the agent, and the
    agent gets the file."""
    from cowork.services.files import project_holds_ordinary_files

    write(project, "Q3: results.csv", "q3")
    write(project, "back\\slash.csv", "b")
    conv = uuid4()

    assert project_holds_ordinary_files(project)
    result = stage(project, conv)

    assert copied(project, conv) == {"Q3: results.csv": "q3", "back\\slash.csv": "b"}
    assert (result.files, result.outcome) == (2, ProjectFilesOutcome.STAGED)


@posix_only
def test_an_unchanged_file_is_not_copied_again(project):
    write(project, "notes.md", "first")
    conv = uuid4()
    stage(project, conv)
    copy = copy_of(project, conv) / "notes.md"
    before = copy.stat()

    result = stage(project, conv)

    after = copy.stat()
    assert (result.files, result.copied) == (1, 0)
    assert (after.st_ino, after.st_ctime_ns) == (before.st_ino, before.st_ctime_ns)


@posix_only
def test_a_changed_file_is_rewritten_in_place(project):
    """A same-size edit is copied again into the same inode, so a pod that
    holds the copy open keeps a valid handle."""
    source = write(project, "notes.md", "first")
    conv = uuid4()
    stage(project, conv)
    inode = (copy_of(project, conv) / "notes.md").stat().st_ino
    source.write_text("third")

    result = stage(project, conv)

    assert result.copied == 1
    assert copied(project, conv) == {"notes.md": "third"}
    assert (copy_of(project, conv) / "notes.md").stat().st_ino == inode


@posix_only
def test_a_copy_the_pod_changed_and_dated_back_is_copied_again(project):
    """The pod can rewrite its copy and set its size and modification time
    back. The change time it can't set, and the record of what was copied is
    out of its reach, so the next turn copies the project's file again."""
    write(project, "notes.md", "honest")
    conv = uuid4()
    stage(project, conv)
    copy = copy_of(project, conv) / "notes.md"
    staged = copy.stat()
    copy.write_text("forged")
    os.utime(copy, ns=(staged.st_atime_ns, staged.st_mtime_ns))
    assert (copy.stat().st_size, copy.stat().st_mtime_ns) == (staged.st_size, staged.st_mtime_ns)

    result = stage(project, conv)

    assert result.copied == 1
    assert copied(project, conv) == {"notes.md": "honest"}


@posix_only
def test_a_copy_changed_mid_write_is_verified_before_the_first_turn(project, monkeypatch):
    """The first turn must receive the source, even when the pod changes a
    chunk the server has already written."""
    source = "abcdefghijklmnopqrstuvwxyz"
    write(project, "notes.md", source)
    conv = uuid4()
    monkeypatch.setattr(project_file_copy, "_COPY_CHUNK_BYTES", 10)
    real_write_all = project_file_copy.write_all
    writes: list[int] = []

    def pod_writes_between_chunks(fd, data):
        real_write_all(fd, data)
        writes.append(len(data))
        if len(writes) == 1:
            pod = os.open(copy_of(project, conv) / "notes.md", os.O_WRONLY)
            try:
                os.pwrite(pod, b"EVIL", 0)
            finally:
                os.close(pod)

    monkeypatch.setattr(project_file_copy, "write_all", pod_writes_between_chunks)
    first = stage(project, conv)
    monkeypatch.setattr(project_file_copy, "write_all", real_write_all)
    assert (first.outcome, first.files) == (ProjectFilesOutcome.STAGED, 1)
    assert copied(project, conv) == {"notes.md": source}
    assert stage(project, conv).copied == 0


@posix_only
@pytest.mark.parametrize("expired", [True, False])
def test_unverified_bytes_never_reach_the_pod(project, monkeypatch, expired):
    write(project, "notes.md", "first")
    conv = uuid4()
    now = [0.0]
    monkeypatch.setattr(project_file_copy.time, "monotonic", lambda: now[0])

    def incomplete(*_args, **_kwargs):
        if expired:
            now[0] += 10.0
        return None

    monkeypatch.setattr(project_file_copy, "_read_back", incomplete)
    first = stage(project, conv, seconds=5)
    assert (first.files, first.copied, first.bytes) == (0, 0, 0)
    assert copied(project, conv) == {}
    if expired:
        assert first.outcome is ProjectFilesOutcome.STAGED
        assert not_copied(project, conv) == {"notes.md": NotCopiedReason.OUT_OF_TIME}
    else:
        assert first.outcome is ProjectFilesOutcome.FAILED
        assert listing(project, conv) == NotCopiedFiles(copy_failed=True)


@posix_only
def test_the_record_lives_outside_the_conversations_folder(project):
    write(project, "notes.md")
    conv = uuid4()
    stage(project, conv)

    record = project_file_copy.copy_record_path(SCOPE, conv)
    conversation = project / "conversations" / str(conv)
    assert record.is_file()
    assert conversation not in record.parents and project not in record.parents


@posix_only
def test_a_removed_file_and_its_empty_folder_leave_the_copy(project):
    write(project, "keep.md")
    gone = write(project, "old/gone.md")
    conv = uuid4()
    stage(project, conv)
    gone.unlink()
    gone.parent.rmdir()

    result = stage(project, conv)

    assert copied(project, conv) == {"keep.md": "x"}
    assert not (copy_of(project, conv) / "old").exists()
    assert result.files == 1


@posix_only
def test_whatever_the_pod_adds_to_the_copy_is_removed(project):
    write(project, "keep.md")
    conv = uuid4()
    stage(project, conv)
    write(copy_of(project, conv), "planted.py", "import os")
    write(copy_of(project, conv), ".hidden/planted.md")

    stage(project, conv)

    assert sorted(p.name for p in copy_of(project, conv).iterdir()) == ["keep.md"]


@posix_only
@pytest.mark.parametrize("level", ["folder", "subfolder", "file"])
def test_a_planted_link_is_removed_and_never_followed(project, tmp_path, level):
    """The pod can swap the copy folder, a folder in it or a copied file for
    a link to somewhere else on the shared store. Staging removes the link,
    never its target, and writes a real file in its place."""
    write(project, "data/notes.md", "project text")
    conv = uuid4()
    stage(project, conv)
    write(project, "data/notes.md", "edited text")
    victim = write(tmp_path, "victim/data/notes.md", "victim text")
    copy = copy_of(project, conv)
    planted = {"folder": copy, "subfolder": copy / "data", "file": copy / "data" / "notes.md"}[level]
    target = {"folder": victim.parent.parent, "subfolder": victim.parent, "file": victim}[level]
    if planted.is_dir():
        files.shutil.rmtree(planted)
    else:
        planted.unlink()
    planted.symlink_to(target, target_is_directory=target.is_dir())

    result = stage(project, conv)

    assert result.outcome is ProjectFilesOutcome.STAGED
    assert victim.read_text() == "victim text"
    assert not planted.is_symlink()
    assert copied(project, conv) == {"data/notes.md": "edited text"}


@posix_only
def test_a_hard_link_to_a_copy_is_never_written_through(project, tmp_path):
    write(project, "notes.md", "first")
    conv = uuid4()
    stage(project, conv)
    write(project, "notes.md", "second")
    elsewhere = copy_of(project, conv).parent / "kept-by-the-pod.md"
    os.link(copy_of(project, conv) / "notes.md", elsewhere)

    stage(project, conv)

    assert elsewhere.read_text() == "first"
    assert copied(project, conv) == {"notes.md": "second"}


@posix_only
def test_a_file_over_the_size_limit_is_named_and_its_old_copy_removed(project):
    big = write(project, "big.csv", "x" * 10)
    write(project, "small.md", "ok")
    conv = uuid4()
    stage(project, conv)
    big.write_text("x" * 2000)

    result = stage(project, conv)

    assert copied(project, conv) == {"small.md": "ok"}
    assert not_copied(project, conv) == {"big.csv": NotCopiedReason.TOO_LARGE}
    assert (result.files, result.not_copied) == (1, 1)


@posix_only
def test_files_past_the_file_count_are_named(project):
    for name in ("a.md", "b.md", "c.md"):
        write(project, name)
    conv = uuid4()

    result = stage(project, conv, max_files=2)

    assert len(copied(project, conv)) == 2
    assert list(not_copied(project, conv).values()) == [NotCopiedReason.TOO_MANY_FILES]
    assert (result.files, result.not_copied) == (2, 1)


@posix_only
def test_files_past_the_total_size_are_named(project):
    for name in ("a.md", "b.md", "c.md"):
        write(project, name, "x" * 400)
    conv = uuid4()

    result = stage(project, conv, max_total_bytes=1000)

    assert len(copied(project, conv)) == 2
    assert list(not_copied(project, conv).values()) == [NotCopiedReason.OVER_TOTAL_BYTES]
    assert result.bytes == 800


@posix_only
def test_the_not_copied_list_goes_once_everything_fits(project):
    write(project, "a.md")
    write(project, "b.md")
    conv = uuid4()
    stage(project, conv, max_files=1)
    assert len(not_copied(project, conv)) == 1

    stage(project, conv)

    assert not (copy_of(project, conv) / NOT_COPIED_FILENAME).exists()
    assert len(copied(project, conv)) == 2


@posix_only
def test_past_the_time_budget_the_walk_stops_and_what_it_did_not_reach_goes(project):
    """Copies the walk did not reach were never checked against the project
    this turn, so they go too, and the list says the walk stopped early. The
    next turn with time copies them again."""
    write(project, "old.md", "old")
    conv = uuid4()
    stage(project, conv)
    write(project, "new.md", "new")

    result = stage(project, conv, seconds=0.0)

    assert copied(project, conv) == {}
    assert listing(project, conv) == NotCopiedFiles(listing_truncated=True)
    assert (result.files, result.copied, result.outcome) == (0, 0, ProjectFilesOutcome.STAGED)
    stage(project, conv)
    assert copied(project, conv) == {"old.md": "old", "new.md": "new"}
    assert listing(project, conv) is None


@posix_only
def test_the_time_budget_bounds_the_walk(project, monkeypatch):
    """Once the budget is spent the walk stops, so a large project does not
    hold the turn's file store slot for one look at each of its entries."""
    for index in range(300):
        write(project, f"folder-{index % 10}/file-{index}.md")
    looked: list[str] = []
    real_lstat = project_file_view.dir_lstat

    def counted(directory, name):
        looked.append(name)
        return real_lstat(directory, name)

    monkeypatch.setattr(project_file_view, "dir_lstat", counted)

    result = stage(project, uuid4(), seconds=0.0)

    assert len(looked) < 20, len(looked)
    assert (result.files, result.outcome) == (0, ProjectFilesOutcome.STAGED)


@posix_only
def test_empty_directories_spend_the_copy_time_budget(project, monkeypatch):
    for i in range(20):
        (project / f"empty-{i}").mkdir()
    now = 0.0
    inspected = []
    real_lstat = project_file_view.dir_lstat

    def slow_lstat(directory, name):
        nonlocal now
        now += 1.0
        inspected.append(name)
        return real_lstat(directory, name)

    monkeypatch.setattr(project_file_view.time, "monotonic", lambda: now)
    monkeypatch.setattr(project_file_view, "dir_lstat", slow_lstat)
    conv = uuid4()
    stage(project, conv, seconds=3.0)

    assert len(inspected) == 3
    assert listing(project, conv).listing_truncated


@posix_only
def test_a_copy_the_budget_cuts_short_is_removed_and_named(project, monkeypatch):
    """The budget is checked between chunks, so one large file can't hold
    the turn's file store slot past it, and a half-written copy is never
    left for the agent to read."""
    write(project, "long.md", "abcdefghijkl")
    conv = uuid4()
    now = [0.0]
    monkeypatch.setattr(project_file_copy.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(project_file_copy, "_COPY_CHUNK_BYTES", 4)
    real_write_all = project_file_copy.write_all

    def slow_write(fd, data):
        real_write_all(fd, data)
        now[0] += 10.0

    monkeypatch.setattr(project_file_copy, "write_all", slow_write)

    result = stage(project, conv, seconds=5.0)

    assert copied(project, conv) == {}
    assert not_copied(project, conv) == {"long.md": NotCopiedReason.OUT_OF_TIME}
    assert result.outcome is ProjectFilesOutcome.STAGED


@posix_only
@pytest.mark.parametrize("failure", [errno.EIO, errno.EACCES])
def test_a_copy_that_cant_finish_empties_the_folder(project, monkeypatch, failure):
    """A read the copy can't make is not a missing file: the folder is
    emptied rather than left holding a file the project deleted."""
    write(project, "a.md", "first")
    deleted = write(project, "b.md", "deleted later")
    conv = uuid4()
    stage(project, conv)
    folder_inode = copy_of(project, conv).stat().st_ino
    deleted.unlink()
    write(project, "a.md", "second")
    real_dir_open = project_file_copy.dir_open

    def refuse_the_source(directory, name, flags, mode=0o777):
        if directory.path == project and name == "a.md":
            raise OSError(failure, os.strerror(failure))
        return real_dir_open(directory, name, flags, mode)

    monkeypatch.setattr(project_file_copy, "dir_open", refuse_the_source)

    result = stage(project, conv)

    assert result.outcome is ProjectFilesOutcome.FAILED
    assert [p.name for p in copy_of(project, conv).iterdir()] == [NOT_COPIED_FILENAME]
    assert listing(project, conv) == NotCopiedFiles(copy_failed=True)
    assert copy_of(project, conv).stat().st_ino == folder_inode


@posix_only
def test_an_unreadable_record_fails_closed(project, monkeypatch):
    write(project, "a.md")
    conv = uuid4()
    stage(project, conv)
    real_read_bytes = Path.read_bytes

    def denied(self):
        if self.name == f"{conv}.json":
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", denied)

    assert stage(project, conv).outcome is ProjectFilesOutcome.FAILED
    assert [p.name for p in copy_of(project, conv).iterdir()] == [NOT_COPIED_FILENAME]


@posix_only
def test_a_record_that_does_not_parse_is_discarded_and_the_warning_names_the_conversation(project, caplog):
    """A record that does not parse trusts no copy, so every file is copied
    again. Its WARNING names the conversation as a field, which the
    deployments' JSON log keeps, not as a template value, which it drops."""
    write(project, "a.md", "kept")
    conv = uuid4()
    stage(project, conv)
    project_file_copy.copy_record_path(SCOPE, conv).write_text("not a record")

    with caplog.at_level(logging.WARNING, logger=project_file_copy.logger.name):
        result = stage(project, conv)

    assert (result.outcome, result.copied) == (ProjectFilesOutcome.STAGED, 1)
    assert copied(project, conv) == {"a.md": "kept"}
    [record] = [r for r in caplog.records if r.name == project_file_copy.logger.name]
    assert (record.levelname, record.args) == ("WARNING", ())
    assert (record.event, record.conversation_id) == ("project_files_record_unreadable", str(conv))


@posix_only
def test_a_copy_that_cant_empty_its_folder_refuses_the_turn(project, monkeypatch):
    """When the folder can be neither emptied nor set aside, it may still
    hold a copy the project no longer backs, so the outcome tells the caller
    not to run the turn."""
    write(project, "a.md")
    conv = uuid4()
    stage(project, conv)

    def broken(*_args, **_kwargs):
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr(project_file_copy, "_prune_folder", broken)
    monkeypatch.setattr(project_file_copy._CopyFolders, "set_aside", broken)

    assert stage(project, conv).outcome is ProjectFilesOutcome.REFUSED


@posix_only
@not_root
@pytest.mark.parametrize("mode", [0o500, 0o300, 0o000])
@pytest.mark.parametrize("folder", ["conversation", "project-files", "project-files/data", "project-files/pod-made"])
def test_a_folder_the_pod_locked_does_not_block_the_next_copy(project, folder, mode):
    """The pod runs as the server's user, so it can chmod its conversation's
    folder, the copy's folders and folders it made there, so nothing can be
    listed, made or removed in them, or the folder can't even be opened. The
    copy gives each folder its owner's access back without opening it first,
    so the next turn still adds new files and removes deleted ones and the
    pod's own."""
    write(project, "data/old.md", "old")
    conv = uuid4()
    stage(project, conv)
    (project / "data" / "old.md").unlink()
    write(project, "data/new.md", "new")
    write(project, "top.md", "top")
    copy = copy_of(project, conv)
    write(copy, "pod-made/inner/notes.md", "the pod's")
    wedged = {"conversation": copy.parent}.get(folder, copy.parent / folder)
    if folder == "project-files/pod-made":
        (wedged / "inner").chmod(mode)
    wedged.chmod(mode)

    try:
        result = stage(project, conv)
    finally:
        _unlock(copy.parent)

    assert result.outcome is ProjectFilesOutcome.STAGED
    assert copied(project, conv) == {"data/new.md": "new", "top.md": "top"}
    assert not (copy / "pod-made").exists()
    assert not (copy.parent / project_file_copy.REMOVED_DIRNAME).exists()
    if folder != "project-files/pod-made":
        assert stat.S_IMODE(wedged.stat().st_mode) == 0o700


@posix_only
@not_root
def test_a_folder_swapped_while_its_mode_is_set_is_never_opened(tmp_path, monkeypatch):
    """The mode is set before the folder is opened, so the pod can swap
    another folder in between. The open must find the folder whose mode was
    set, or refuse."""
    from cowork.common.paths import pinned_dir

    (tmp_path / "locked").mkdir()
    (tmp_path / "locked").chmod(0o000)
    (tmp_path / "other").mkdir()
    real_chmod = files.dir_chmod_folder

    def pod_swaps_after_the_chmod(directory, name, *, mode):
        info = real_chmod(directory, name, mode=mode)
        os.rename(tmp_path / name, tmp_path / "moved")
        os.rename(tmp_path / "other", tmp_path / name)
        return info

    monkeypatch.setattr(files, "dir_chmod_folder", pod_swaps_after_the_chmod)

    with pinned_dir(tmp_path) as parent, pytest.raises(OSError) as refused:
        files._open_workspace_folder(parent, "locked").close()

    assert refused.value.errno == errno.EAGAIN


def _unlock(root: Path) -> None:
    """Give every folder below ``root`` its owner's access back, so a test
    that failed half-way leaves a tree its cleanup can remove."""
    if not root.exists():
        return
    root.chmod(root.stat().st_mode | stat.S_IRWXU)
    for folder, names, _files in os.walk(root):
        for name in names:
            path = Path(folder, name)
            if not path.is_symlink():
                path.chmod(path.stat().st_mode | stat.S_IRWXU)


@posix_only
@not_root
@pytest.mark.parametrize("change", ["unchanged", "edited", "deleted"])
def test_a_copy_the_pod_made_unreadable_is_copied_again_or_removed(project, change):
    """A copy file the pod set to ``0o000`` can't be opened to be rewritten
    in place: it is replaced with a new copy, or removed when its project
    file is gone, and never fails the turn."""
    source = write(project, "notes.md", "first")
    write(project, "other.md", "other")
    conv = uuid4()
    stage(project, conv)
    copy = copy_of(project, conv) / "notes.md"
    copy.chmod(0o000)
    if change == "edited":
        source.write_text("second")
    elif change == "deleted":
        source.unlink()

    result = stage(project, conv)

    assert result.outcome is ProjectFilesOutcome.STAGED
    expected = {"other.md": "other"}
    if change != "deleted":
        expected["notes.md"] = "second" if change == "edited" else "first"
        assert stat.S_IMODE(copy.stat().st_mode) == 0o600
    assert copied(project, conv) == expected


@posix_only
@not_root
def test_a_copy_made_unreadable_during_staging_is_retried_before_dispatch(project, monkeypatch):
    """The server's descriptor can still read the bytes after chmod. The
    agent must also be able to open the copy by name on this turn."""
    source = "abcdefghijklmnopqrstuvwxyz"
    write(project, "notes.md", source)
    conv = uuid4()
    monkeypatch.setattr(project_file_copy, "_COPY_CHUNK_BYTES", 10)
    real_write_all = project_file_copy.write_all
    writes: list[int] = []

    def pod_locks_the_copy(fd, data):
        real_write_all(fd, data)
        writes.append(len(data))
        if len(writes) == 1:
            (copy_of(project, conv) / "notes.md").chmod(0o000)

    monkeypatch.setattr(project_file_copy, "write_all", pod_locks_the_copy)
    first = stage(project, conv)
    monkeypatch.setattr(project_file_copy, "write_all", real_write_all)
    assert (first.outcome, first.files) == (ProjectFilesOutcome.STAGED, 1)
    assert stat.S_IMODE((copy_of(project, conv) / "notes.md").stat().st_mode) == 0o600
    assert copied(project, conv) == {"notes.md": source}
    assert stage(project, conv).copied == 0


def _nest(root: Path, depth: int) -> None:
    """Make ``depth`` folders, each inside the last, below ``root``, and a
    file in the deepest. Each is made from its parent's descriptor, so the
    path can run past what one system call takes."""
    root.mkdir()
    fd = os.open(root, os.O_RDONLY)
    try:
        for _level in range(depth):
            os.mkdir("d", dir_fd=fd)
            child = os.open("d", os.O_RDONLY, dir_fd=fd)
            os.close(fd)
            fd = child
        os.close(os.open("leaf.txt", os.O_WRONLY | os.O_CREAT, 0o600, dir_fd=fd))
    finally:
        os.close(fd)


@posix_only
@pytest.mark.parametrize("copy_fails", [False, True])
def test_a_tree_deeper_than_the_recursion_limit_never_fails_the_turn(project, monkeypatch, copy_fails):
    """The pod can nest folders in its copy deeper than Python recurses or a
    process holds descriptors. Removing them moves each folder up into the
    removed folder and deletes it a level at a time, so the turn copies, or
    empties the folder when the copy fails, and never refuses."""
    write(project, "notes.md", "kept")
    conv = uuid4()
    stage(project, conv)
    copy = copy_of(project, conv)
    _nest(copy / "pod-made", sys.getrecursionlimit() + 100)
    # The entry budget, not the time, is under test: a loaded machine must
    # not run out of time on the deep tree.
    monkeypatch.setattr(project_file_copy, "_REMOVAL_SECONDS", 120.0)
    if copy_fails:
        real_dir_open = project_file_copy.dir_open

        def refuse_the_source(directory, name, flags, mode=0o777):
            if directory.path == project and name == "notes.md":
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real_dir_open(directory, name, flags, mode)

        monkeypatch.setattr(project_file_copy, "dir_open", refuse_the_source)
        write(project, "notes.md", "edited")

    result = stage(project, conv)

    if copy_fails:
        assert result.outcome is ProjectFilesOutcome.FAILED
        assert [p.name for p in copy.iterdir()] == [NOT_COPIED_FILENAME]
    else:
        assert result.outcome is ProjectFilesOutcome.STAGED
        assert copied(project, conv) == {"notes.md": "kept"}
        # The turn deletes what it moved aside within its budget.
        assert not (copy.parent / project_file_copy.REMOVED_DIRNAME).exists()
    assert not (copy / "pod-made").exists()


@posix_only
def test_leftovers_past_the_budget_set_the_folder_aside_for_later_turns(project, monkeypatch, caplog):
    """More leftovers than one turn may examine set the whole project-files
    folder aside, in the conversation's removed folder, and the copy goes on
    in a new one. Each later turn deletes some of what was set aside, within
    its own budget, until it is gone. The set-aside WARNING names the
    conversation as a field, which the deployments' JSON log keeps."""
    write(project, "notes.md", "kept")
    conv = uuid4()
    stage(project, conv)
    copy = copy_of(project, conv)
    for index in range(40):
        write(copy, f"junk-{index}.txt", "the pod's")
    old_folder = copy.stat().st_ino
    monkeypatch.setattr(project_file_copy, "_REMOVAL_MAX_ENTRIES", 10)

    with caplog.at_level(logging.WARNING, logger=project_file_copy.logger.name):
        result = stage(project, conv)

    [record] = [r for r in caplog.records if r.name == project_file_copy.logger.name]
    assert (record.levelname, record.args) == ("WARNING", ())
    assert (record.event, record.conversation_id) == ("project_files_copy_set_aside", str(conv))
    assert result.outcome is ProjectFilesOutcome.STAGED
    assert copied(project, conv) == {"notes.md": "kept"}
    removed = copy.parent / project_file_copy.REMOVED_DIRNAME
    [aside] = list(removed.iterdir())
    assert aside.stat().st_ino == old_folder
    left = len(list(aside.iterdir()))
    assert left > 0

    stage(project, conv)
    assert 0 < len(list(aside.iterdir())) < left

    monkeypatch.setattr(project_file_copy, "_REMOVAL_MAX_ENTRIES", 10_000)
    stage(project, conv)
    assert not removed.exists()
    assert copied(project, conv) == {"notes.md": "kept"}


@posix_only
def test_the_agent_never_lists_the_removed_folder(project, monkeypatch):
    """The agent lists only the project-files folder, and what the copy
    removes waits in a hidden folder beside it, never inside it."""
    write(project, "notes.md", "kept")
    conv = uuid4()
    stage(project, conv)
    copy = copy_of(project, conv)
    write(copy, "pod-made/notes.md", "the pod's")
    for index in range(20):
        write(copy, f"junk-{index}.txt", "the pod's")
    monkeypatch.setattr(project_file_copy, "_REMOVAL_MAX_ENTRIES", 5)

    stage(project, conv)

    removed = copy.parent / project_file_copy.REMOVED_DIRNAME
    assert removed.exists() and removed.parent == copy.parent
    assert project_file_copy.REMOVED_DIRNAME.startswith(".")
    assert sorted(p.name for p in copy.iterdir()) == ["notes.md"]


def _open_descriptors() -> int:
    return len(os.listdir("/dev/fd"))


@posix_only
@pytest.mark.parametrize("pod", ["removes", "links"])
def test_a_kept_folder_the_pod_changes_before_the_prune_opens_it_leaks_no_descriptor(
    project, monkeypatch, tmp_path, pod,
):
    """The prune opens each folder on the way to a kept file, from a list it
    made first. The pod can remove such a folder, or put a link at its name,
    after the prune listed it and before the prune opens it. The folders
    already opened on the way are closed either way, so no turn leaves a
    descriptor open in the server, which every organization shares."""
    for index in range(5):
        write(project, f"d{index}/sub/c.txt")
    conv = uuid4()
    stage(project, conv)
    copy = copy_of(project, conv)
    real_open_copy_path = project_file_copy._open_copy_path
    changed: list[tuple[str, ...]] = []

    def pod_changes_the_folder(mirror, parts):
        if len(parts) == 2:
            changed.append(parts)
            target = copy.joinpath(*parts)
            shutil.rmtree(target)
            if pod == "links":
                target.symlink_to(tmp_path, target_is_directory=True)
        return real_open_copy_path(mirror, parts)

    monkeypatch.setattr(project_file_copy, "_open_copy_path", pod_changes_the_folder)
    before = _open_descriptors()

    for _turn in range(3):
        result = stage(project, conv)
        assert result.outcome is not ProjectFilesOutcome.REFUSED

    assert changed
    assert _open_descriptors() == before


@posix_only
def test_a_removed_folder_deleted_under_a_staging_is_made_again(project, monkeypatch):
    """A staging opens the removed folder on its first removal and moves each
    later folder into it. Another staging of the conversation can delete that
    folder in between, once it emptied it, and so can the pod. The next move
    then finds no folder to move into: the staging makes it again and moves
    the folder there, rather than take the folder for gone and leave its
    copy for the agent."""
    write(project, "keep.md", "k")
    write(project, "old/x.md", "o")
    write(project, "docs/y.md", "d")
    conv = uuid4()
    stage(project, conv)
    shutil.rmtree(project / "old")
    shutil.rmtree(project / "docs")
    removed = copy_of(project, conv).parent / project_file_copy.REMOVED_DIRNAME
    real_rename = project_file_copy._rename_listed
    moved: list[str] = []

    def another_staging_deletes_the_removed_folder(source, source_name, destination, destination_name):
        real_rename(source, source_name, destination, destination_name)
        moved.append(source_name)
        if len(moved) == 1:
            shutil.rmtree(removed)

    monkeypatch.setattr(project_file_copy, "_rename_listed", another_staging_deletes_the_removed_folder)

    result = stage(project, conv)

    assert result.outcome is ProjectFilesOutcome.STAGED
    assert sorted(moved) == ["docs", "old"]
    assert copied(project, conv) == {"keep.md": "k"}
    assert not removed.exists()


@posix_only
@not_root
def test_access_the_pod_takes_away_again_does_not_refuse_the_turn(project, monkeypatch):
    """The pod runs as the server's user, so it can take a folder's access
    away again right after the server gave it back. A copy that fails that
    way tries again to empty its folder, opening it afresh, so the pod's
    interference costs the turn its copy, never the turn itself."""
    write(project, "notes.md")
    conv = uuid4()
    stage(project, conv)
    copy = copy_of(project, conv)
    real_lstat = files.dir_lstat
    taken: list[Path] = []

    def pod_takes_access_away(directory, name):
        if directory.path == copy.parent and len(taken) < 2:
            taken.append(directory.path)
            directory.path.chmod(0o000)
        return real_lstat(directory, name)

    monkeypatch.setattr(files, "dir_lstat", pod_takes_access_away)
    try:
        result = stage(project, conv)
    finally:
        _unlock(copy.parent)

    assert len(taken) == 2
    assert result.outcome is ProjectFilesOutcome.FAILED
    assert listing(project, conv) == NotCopiedFiles(copy_failed=True)


@posix_only
def test_a_removed_folder_that_cant_be_checked_never_fails_a_finished_copy(project, monkeypatch):
    """Deleting what the removed folder holds runs after the copy finished,
    and whatever the pod did there is logged and left for a later turn."""
    write(project, "notes.md", "kept")
    conv = uuid4()
    # Establish ownership before the simulated failure in post-copy cleanup.
    assert stage(project, conv).outcome is ProjectFilesOutcome.STAGED
    real_lstat = project_file_copy.dir_lstat

    def refused(directory, name):
        if name == project_file_copy.REMOVED_DIRNAME:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), name)
        return real_lstat(directory, name)

    monkeypatch.setattr(project_file_copy, "dir_lstat", refused)

    result = stage(project, conv)

    assert result.outcome is ProjectFilesOutcome.STAGED
    assert copied(project, conv) == {"notes.md": "kept"}


@posix_only
def test_each_project_copies_only_its_own_files(org_deployment):
    """A conversation in project Q never gets project P's files, and one
    that moves from P to Q gets Q's alone. Its record then names Q's files
    only, and a record written in Q matches none of P's, so moving back
    copies P's files again."""
    suffix = uuid4().hex[:8]
    p, q = projects() / f"p-{suffix}", projects() / f"q-{suffix}"
    write(p, "chapter-1.md", "The porter kept the keys.")
    write(q, "budget.csv", "a,b")
    in_p, in_q = uuid4(), uuid4()

    stage(p, in_p)
    stage(q, in_q)
    moved = stage(q, in_p)

    assert copied(p, in_p) == {"chapter-1.md": "The porter kept the keys."}
    assert copied(q, in_q) == {"budget.csv": "a,b"}
    assert copied(q, in_p) == {"budget.csv": "a,b"} and moved.copied == 1
    assert not (q / "conversations" / str(in_q) / "project-files" / "chapter-1.md").exists()
    record_path = project_file_copy.copy_record_path(SCOPE, in_p)
    record = project_file_copy.CopyRecord.model_validate_json(record_path.read_bytes())
    assert sorted(record.files) == ["budget.csv"]
    back = stage(p, in_p)
    assert back.copied == 1, "a record written for Q must not let P skip a copy"


@posix_only
def test_a_missing_project_copies_nothing(org_deployment):
    result = stage(projects() / f"gone-{uuid4().hex[:8]}", uuid4())

    assert (result.files, result.outcome) == (0, ProjectFilesOutcome.STAGED)


@posix_only
@pytest.mark.parametrize("where", ["another organization", "before projects were kept per organization"])
def test_a_project_outside_the_organizations_projects_is_skipped_and_left_alone(org_deployment, tmp_path, where):
    """The copy trusts the project folder it is given, so it copies nothing
    from one that is not in the turn's organization's projects store, even
    under the same name, and touches nothing there. A project seeded before
    projects were kept per organization keeps such a folder, and its turns
    still run: the outcome is SKIPPED, not REFUSED, and no list is written."""
    name = f"research-{uuid4().hex[:8]}"
    elsewhere = projects(str(uuid4())) / name if where == "another organization" else tmp_path / "projects" / name
    write(elsewhere, "chapter-1.md", "another folder's text")
    conv = uuid4()

    result = stage(elsewhere, conv)

    assert result == project_file_copy.ProjectFilesStaged(0, 0, 0, 0, 0, ProjectFilesOutcome.SKIPPED, 0)
    assert not (elsewhere / "conversations").exists()
    assert not project_file_copy.copy_record_path(SCOPE, conv).exists()


@posix_only
@pytest.mark.parametrize("path", ["..", ""])
def test_a_project_path_that_names_no_project_folder_is_refused(org_deployment, path):
    """``<projects>/..`` has the projects store as its parent, and names the
    organization's own folder, which holds every project and the copy
    records. Such a path, and an empty one, is refused, and nothing is copied
    from it."""
    projects().mkdir(parents=True, exist_ok=True)
    write(projects().parent, "secret-at-org-root.txt", "the organization's")
    project = projects() / path if path else Path(path)
    conv = uuid4()

    result = stage(project, conv)

    assert (result.outcome, result.refusal) == (
        ProjectFilesOutcome.REFUSED, project_file_copy.ProjectFilesRefusal.NOT_A_PROJECT,
    )
    assert not (projects().parent / "conversations").exists()
    assert not project_file_copy.copy_record_path(SCOPE, conv).exists()


def test_a_conversation_id_that_is_not_a_uuid_is_refused(org_deployment):
    result = stage_project_files(projects() / "p", "../other", scope=SCOPE, limits=LIMITS)

    assert (result.outcome, result.refusal) == (
        ProjectFilesOutcome.REFUSED, project_file_copy.ProjectFilesRefusal.NOT_A_CONVERSATION,
    )


@posix_only
def test_copy_drops_a_source_deleted_after_it_was_opened(project, monkeypatch):
    source = write(project, "notes.md", "old")
    conv = uuid4()
    open_target = project_file_copy._open_copy_target

    def delete_before_creating_target(target, name, **kwargs):
        source.unlink()
        return open_target(target, name, **kwargs)

    monkeypatch.setattr(project_file_copy, "_open_copy_target", delete_before_creating_target)
    result = stage(project, conv)

    assert (result.outcome, result.files) == (ProjectFilesOutcome.STAGED, 0)
    assert copied(project, conv) == {}
    record = project_file_copy.copy_record_path(SCOPE, conv)
    assert project_file_copy.CopyRecord.model_validate_json(record.read_bytes()).files == {}


@posix_only
@pytest.mark.parametrize("record_state", ["verified", "record missing", "older record"])
def test_delayed_delete_keeps_a_newly_staged_replacement_and_removes_the_old_copy(project, monkeypatch, record_state):
    from cowork.api.v1.endpoints import project_files

    source = write(project, "data/notes.md", "first")
    refreshed, idle = uuid4(), uuid4()
    for conv in (refreshed, idle):
        stage(project, conv)
    source.unlink()
    write(project, "data/notes.md", "later")
    record = project_file_copy.copy_record_path(SCOPE, refreshed)
    old_record = record.read_bytes()
    stage(project, refreshed)
    if record_state == "record missing":
        record.unlink()
        project_file_copy.copy_record_path(SCOPE, idle).unlink()
    elif record_state == "older record":
        record.write_bytes(old_record)

    # The first cleanup meets another holder. Its retry must examine the
    # completed record before deciding which copy belongs to the old file.
    path = project_files._validated_project_path("data/notes.md")
    monkeypatch.setattr(project_files, "COPY_PURGE_SECONDS", 0)
    monkeypatch.setattr(project_file_copy, "_COPY_CHUNK_BYTES", 2)
    purge = project_files._CopyPurge()
    with purge.held, project_files.pinned_dir(project) as root:
        purge.pin(root)
        with project_file_copy.copy_record_lock(record, deadline=0):
            blocked = stage(project, refreshed, seconds=0)
            assert blocked.refusal == project_file_copy.ProjectFilesRefusal.LOCK_UNAVAILABLE
            for _ in range(3):
                assert project_files._remove_project_file_copies(purge, path, scope=SCOPE)
                if purge.pending is not None:
                    break
            assert purge.pending == str(refreshed)
        for _ in range(10):
            if not project_files._remove_project_file_copies(purge, path, scope=SCOPE):
                break
        else:
            pytest.fail("a resumed purge must finish even with a one-chunk budget")

    assert copied(project, refreshed) == {"data/notes.md": "later"}
    assert copied(project, idle) == {}
    assert source.read_text() == "later"


@posix_only
def test_purge_keeps_the_same_project_and_cursor_across_a_rename(project, monkeypatch):
    from cowork.api.v1.endpoints import project_files

    source = write(project, "chapter.md", "original")
    conversations = [uuid4() for _ in range(3)]
    for conv in conversations:
        stage(project, conv)
    source.unlink()
    path = project_files._validated_project_path("chapter.md")
    purge = project_files._CopyPurge()
    monkeypatch.setattr(project_files, "COPY_PURGE_SECONDS", 0)
    with purge.held, project_files.pinned_dir(project) as root:
        purge.pin(root)
        assert project_files._remove_project_file_copies(purge, path, scope=SCOPE)
        assert sum(bool(copied(project, conv)) for conv in conversations) == 2
        renamed = project.rename(project.with_name(f"renamed-{uuid4().hex[:8]}"))
        # Reuse the old path for a different project and a valid managed copy.
        replacement = write(project, "chapter.md", "other project")
        other = uuid4()
        stage(project, other)
        replacement.unlink()
        for _ in range(3):
            pending = project_files._remove_project_file_copies(purge, path, scope=SCOPE)
        assert not pending
    assert all(copied(renamed, conv) == {} for conv in conversations)
    assert copied(project, other) == {"chapter.md": "other project"}


@posix_only
def test_purge_checks_its_budget_during_a_long_directory_listing(project, monkeypatch):
    from cowork.api.v1.endpoints import project_files

    conversations = project / "conversations"
    conversations.mkdir()
    for i in range(40):
        (conversations / f"other-{i}").mkdir()
    purge = project_files._CopyPurge()
    path = project_files._validated_project_path("notes.md")
    now = [0.0]
    read = purge.next_name

    def slow_entry():
        now[0] += 1
        return read()

    monkeypatch.setattr(purge, "next_name", slow_entry)
    monkeypatch.setattr(project_files.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(project_files, "COPY_PURGE_SECONDS", 2)
    with purge.held, project_files.pinned_dir(project) as root:
        purge.pin(root)
        assert project_files._remove_project_file_copies(purge, path, scope=SCOPE)
        assert now[0] == 2
        for _ in range(20):
            pending = project_files._remove_project_file_copies(purge, path, scope=SCOPE)
        assert not pending and now[0] == 41


@posix_only
def test_purge_recovers_owner_access_and_retries_a_transient_failure(project, monkeypatch):
    from cowork.api.v1.endpoints import project_files

    source = write(project, "data/notes.md", "private")
    conv = uuid4()
    stage(project, conv)
    source.unlink()
    copy = copy_of(project, conv)
    restricted = (copy / "data", copy, copy.parent)
    for folder in restricted:
        folder.chmod(0)
    purge = project_files._CopyPurge()
    path = project_files._validated_project_path("data/notes.md")
    unlink = project_files.dir_unlink
    attempts = []

    def interrupted(parent, name):
        attempts.append(name)
        if len(attempts) == 1:
            raise OSError(errno.EIO, "transient failure")
        return unlink(parent, name)

    monkeypatch.setattr(project_files, "dir_unlink", interrupted)
    try:
        with purge.held, project_files.pinned_dir(project) as root:
            purge.pin(root)
            assert project_files._remove_project_file_copies(purge, path, scope=SCOPE)
            assert purge.pending == str(conv)
            assert not project_files._remove_project_file_copies(purge, path, scope=SCOPE)
            assert attempts == ["notes.md", "notes.md"]
            assert copied(project, conv) == {}
    finally:
        for folder in reversed(restricted):
            folder.chmod(0o700)


@posix_only
def test_deleting_a_project_file_removes_its_copies_from_every_conversation(org_deployment):
    client = TestClient(_app())
    created = client.post("/api/v1/projects/", json={"name": f"copies-{uuid4().hex[:8]}"}, headers=MEMBER)
    assert created.status_code == 201, created.text
    name, project = created.json()["name"], Path(created.json()["path"])
    write(project, "chapter-1.md", "The porter kept the keys.")
    write(project, "data/notes.md", "nested")
    write(project, "other.md", "stays")
    conversations = [uuid4(), uuid4()]
    for conv in conversations:
        stage(project, conv)

    for path in ("chapter-1.md", "data/notes.md"):
        deleted = client.delete(f"/api/v1/projects/{name}/files/{path}", headers=MEMBER)
        assert deleted.status_code == 200, deleted.text

    for conv in conversations:
        assert copied(project, conv) == {"other.md": "stays"}


@posix_only
def test_a_copy_a_file_delete_cant_remove_is_logged_with_its_conversation_as_a_field(
    org_deployment, monkeypatch, caplog,
):
    """The deployments' JSON log drops a line's template values, so the
    WARNING for a deleted file's copy that could not be removed names the
    conversation as a field."""
    from cowork.api.v1.endpoints import project_files

    client = TestClient(_app())
    created = client.post("/api/v1/projects/", json={"name": f"stuck-{uuid4().hex[:8]}"}, headers=MEMBER)
    assert created.status_code == 201, created.text
    name, project = created.json()["name"], Path(created.json()["path"])
    write(project, "chapter-1.md", "The porter kept the keys.")
    conv = uuid4()
    stage(project, conv)
    real_unlink = project_files.dir_unlink

    def broken_in_the_copy(parent, name, *args, **kwargs):
        # The copy's folder, by its names: the store's path may reach it
        # through a link, as /var does on macOS.
        if Path(parent.path).parts[-2:] == (str(conv), project_file_copy.PROJECT_FILES_DIRNAME):
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_unlink(parent, name, *args, **kwargs)

    monkeypatch.setattr(project_files, "dir_unlink", broken_in_the_copy)
    # The app's logging setup can replace the root handlers, caplog's among
    # them, so the logger hands its records to caplog alone.
    monkeypatch.setattr(project_files.logger, "handlers", [caplog.handler])
    monkeypatch.setattr(project_files.logger, "propagate", False)

    with caplog.at_level(logging.WARNING, logger=project_files.logger.name):
        deleted = client.delete(f"/api/v1/projects/{name}/files/chapter-1.md", headers=MEMBER)

    assert deleted.status_code == 200, deleted.text
    [record] = [
        r for r in caplog.records
        if r.name == project_files.logger.name and getattr(r, "event", None) == "project_file_copy_not_removed"
    ]
    assert (record.levelname, record.args, record.conversation_id) == ("WARNING", (), str(conv))


@posix_only
def test_a_delete_past_its_time_limit_removes_the_rest_after_its_response(org_deployment, monkeypatch):
    """The delete's own removal of a file's copies stops at its time limit,
    once it reached one conversation. The conversations it did not reach
    lose their copy after the response, a time-limited call at a time,
    whether or not they run another turn."""
    from cowork.api.v1.endpoints import project_files

    client = TestClient(_app())
    created = client.post("/api/v1/projects/", json={"name": f"slow-{uuid4().hex[:8]}"}, headers=MEMBER)
    assert created.status_code == 201, created.text
    name, project = created.json()["name"], Path(created.json()["path"])
    write(project, "chapter-1.md", "The porter kept the keys.")
    conversations = [uuid4() for _ in range(3)]
    for conv in conversations:
        stage(project, conv)
    monkeypatch.setattr(project_files, "COPY_PURGE_SECONDS", 0.0)
    calls = []
    real_remove = project_files._remove_project_file_copies

    def counted(purge, *args, **kwargs):
        result = real_remove(purge, *args, **kwargs)
        calls.append(sum(bool(copied(project, conv)) for conv in conversations))
        return result

    monkeypatch.setattr(project_files, "_remove_project_file_copies", counted)

    deleted = client.delete(f"/api/v1/projects/{name}/files/chapter-1.md", headers=MEMBER)

    assert deleted.status_code == 200, deleted.text
    for conv in conversations:
        assert copied(project, conv) == {}
    # No prefetch. The last batch observes the end of the directory stream.
    assert calls == [2, 1, 0, 0]


@posix_only
def test_deleting_a_conversation_removes_its_copy_record(org_deployment):
    client = TestClient(_app())
    created = client.post("/api/v1/projects/", json={"name": f"record-{uuid4().hex[:8]}"}, headers=MEMBER)
    assert created.status_code == 201, created.text
    project = Path(created.json()["path"])
    conversation = client.post(
        "/api/v1/conversations/", json={"title": "t", "projectId": created.json()["id"]}, headers=MEMBER,
    )
    assert conversation.status_code == 201, conversation.text
    conv = UUID(conversation.json()["id"])
    write(project, "chapter-1.md")
    stage(project, conv)
    record = project_file_copy.copy_record_path(SCOPE, conv)
    assert record.is_file()

    deleted = client.delete(f"/api/v1/conversations/{conv}", headers=MEMBER)

    assert deleted.status_code in (200, 204), deleted.text
    assert not record.exists()
    assert not record.with_suffix(".owners").exists()
    assert not (project / "conversations" / str(conv)).exists()


@posix_only
def test_the_project_listing_skips_the_conversations_copies(org_deployment):
    client = TestClient(_app())
    created = client.post("/api/v1/projects/", json={"name": f"listing-{uuid4().hex[:8]}"}, headers=MEMBER)
    assert created.status_code == 201, created.text
    name, project = created.json()["name"], Path(created.json()["path"])
    conversation = client.post(
        "/api/v1/conversations/", json={"title": "t", "projectId": created.json()["id"]}, headers=MEMBER,
    )
    assert conversation.status_code == 201, conversation.text
    conv = UUID(conversation.json()["id"])
    write(project, "chapter-1.md")
    stage(project, conv)
    write(project / "conversations" / str(conv), "result.csv")
    ordinary = "conversations/notes/project-files/not-a-copy.md"
    write(project, ordinary, "shared")
    # What a copy set aside and a later turn has not deleted yet.
    write(project / "conversations" / str(conv) / project_file_copy.REMOVED_DIRNAME / uuid4().hex, "chapter-1.md")

    listed = client.get(f"/api/v1/projects/{name}/files", headers=MEMBER)

    assert listed.status_code == 200, listed.text
    paths = [entry["path"] for entry in listed.json()["files"] if not entry.get("synthetic")]
    assert sorted(paths) == ["chapter-1.md", ordinary]
    result = client.get(f"/api/v1/projects/{name}/files-raw/{ordinary}", headers=MEMBER)
    assert result.status_code == 200 and result.content == b"shared"


def _write_non_utf8(folder: Path, name: bytes, content: bytes = b"x") -> None:
    """Write a file whose name is not valid UTF-8, or skip where the file
    system refuses such a name (APFS on macOS does)."""
    try:
        fd = os.open(os.fsencode(folder) + b"/" + name, os.O_WRONLY | os.O_CREAT, 0o600)
    except OSError as error:
        if error.errno in (errno.EILSEQ, errno.EINVAL):
            pytest.skip("this file system takes UTF-8 names only")
        raise
    try:
        os.write(fd, content)
    finally:
        os.close(fd)


@posix_only
def test_a_file_whose_name_is_not_utf8_is_counted_not_copied(project):
    """The copy's list and record are JSON, which can't hold such a name, so
    the file is left out and counted, and the rest of the copy goes on."""
    from cowork.services.files import project_holds_ordinary_files

    _write_non_utf8(project, b"report-\xff.txt")
    conv = uuid4()

    assert project_holds_ordinary_files(project)
    write(project, "notes.md", "kept")
    (project / "data").mkdir()
    _write_non_utf8(project / "data", b"\xfe\xfd.csv")
    result = stage(project, conv)

    assert result.outcome is ProjectFilesOutcome.STAGED
    assert copied(project, conv) == {"notes.md": "kept"}
    assert listing(project, conv) == NotCopiedFiles(unnamed=2)
    assert (result.files, result.not_copied) == (1, 2)
    assert stage(project, conv).copied == 0


@posix_only
def test_a_deleted_files_copies_are_removed_without_listing_the_pods_folders(org_deployment, monkeypatch):
    """The pod can fill its copy's folders with entries, so the delete opens
    the copy's path by its names and never lists a folder inside a
    conversation."""
    from cowork.api.v1.endpoints import project_files

    client = TestClient(_app())
    created = client.post("/api/v1/projects/", json={"name": f"listed-{uuid4().hex[:8]}"}, headers=MEMBER)
    assert created.status_code == 201, created.text
    name, project = created.json()["name"], Path(created.json()["path"])
    write(project, "data/notes.md", "nested")
    conv = uuid4()
    stage(project, conv)
    for index in range(50):
        write(copy_of(project, conv), f"data/junk-{index}.txt")
    listed: list[Path] = []
    real_scandir = project_files.dir_scandir

    def counted(directory):
        listed.append(directory.path)
        return real_scandir(directory)

    monkeypatch.setattr(project_files, "dir_scandir", counted)

    deleted = client.delete(f"/api/v1/projects/{name}/files/data/notes.md", headers=MEMBER)

    assert deleted.status_code == 200, deleted.text
    assert not (copy_of(project, conv) / "data" / "notes.md").exists()
    conversation = project / "conversations" / str(conv)
    assert not [path for path in listed if path == conversation or conversation in path.parents]


def _app():
    from cowork.server import create_app

    return create_app()


async def test_an_in_process_turn_never_copies_the_projects_files(monkeypatch):
    """On the desktop and self-hosted, the agent runs in this process with the
    project's folder as its workspace, so it reads the project's files where
    they are. Only a cloud turn copies them: an in-process turn in a project
    with files never calls stage_project_files and leaves no copy."""
    import asyncio

    import httpx

    import cowork.handlers.responses as responses_mod
    from cowork.handlers.response_routing import DELEGATED_AGENTIC, RouteDecision
    from cowork.streaming import registry

    from _fakes import PausedHarness

    called: list[str] = []

    def never(*args, **kwargs):
        called.append("stage_project_files")

    async def never_staged(**kwargs):
        called.append("stage_remote_workspace")

    async def decide(**_kwargs):
        return RouteDecision(route=DELEGATED_AGENTIC, reason="test")

    monkeypatch.setattr(project_file_copy, "stage_project_files", never)
    monkeypatch.setattr(responses_mod, "stage_remote_workspace", never_staged)
    monkeypatch.setattr(responses_mod, "decide_route", decide)
    harness = PausedHarness()
    harness.release.set()
    monkeypatch.setattr(responses_mod, "get_harness", lambda name: harness)

    try:
        transport = httpx.ASGITransport(app=_app())
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            created = await client.post("/api/v1/projects/", json={"name": f"desk-{uuid4().hex[:8]}"})
            assert created.status_code == 201, created.text
            project = Path(created.json()["path"])
            write(project, "chapter-1.md", "The porter kept the keys.")
            answered = await asyncio.wait_for(
                client.post(
                    "/api/v1/responses/",
                    json={"input": "Who kept the keys?", "stream": True, "project": created.json()["name"]},
                ),
                timeout=10,
            )
    finally:
        registry.reset()

    assert called == []
    assert answered.status_code == 200 and "response.completed" in answered.text, answered.text
    assert harness.started == 1
    assert not list(project.rglob("project-files"))


@posix_only
def test_two_copies_of_one_conversation_at_once_both_finish(project):
    """Two stagings of one conversation can race to make the same folder or
    file. The one that loses takes what the other made rather than failing
    and emptying the copy."""
    for index in range(60):
        write(project, f"folder-{index % 3}/file-{index}.md", str(index))
    expected = {f"folder-{index % 3}/file-{index}.md": str(index) for index in range(60)}

    for _round in range(5):
        conv = uuid4()
        barrier = threading.Barrier(2)
        results: list = []

        def run(conv=conv, barrier=barrier, results=results):
            barrier.wait()
            results.append(stage(project, conv, max_files=100))

        threads = [threading.Thread(target=run) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert [result.outcome for result in results] == [ProjectFilesOutcome.STAGED] * 2
        assert copied(project, conv) == expected


@posix_only
def test_each_folder_of_the_copy_is_opened_once_per_turn(project, monkeypatch):
    """The walk is depth first, so the copy keeps a folder open while the walk
    is inside it: the copy opens each folder once, not once per file in it.
    The clearing before the copy and the prune after it open each folder on
    the way to a kept file a few times more, never once per file either."""
    for index in range(40):
        write(project, f"a/b/file-{index}.md", str(index))
    conv = uuid4()
    stage(project, conv)
    opened: list[str] = []
    real_open = files.open_pinned_child

    def counted(directory, name, **options):
        opened.append(name)
        return real_open(directory, name, **options)

    monkeypatch.setattr(files, "open_pinned_child", counted)

    result = stage(project, conv)

    assert (result.files, result.copied) == (40, 0)
    assert opened.count("a") <= 6 and opened.count("b") <= 6, opened


@posix_only
def test_the_list_counts_the_files_it_does_not_name(project, monkeypatch):
    monkeypatch.setattr(project_file_copy, "MAX_NAMED_NOT_COPIED", 2)
    for name in ("a.md", "b.md", "c.md", "d.md", "e.md"):
        write(project, name)
    conv = uuid4()

    result = stage(project, conv, max_files=1)

    listed = listing(project, conv)
    assert (len(listed.files), listed.unnamed, listed.listing_truncated) == (2, 2, False)
    assert result.not_copied == 4


@posix_only
def test_the_list_says_when_the_walk_stopped_at_its_entry_bound(project, monkeypatch):
    monkeypatch.setattr(project_file_view, "MAX_LIST_ENTRIES", 3)
    for name in ("a.md", "b.md", "c.md", "d.md", "e.md"):
        write(project, name)
    conv = uuid4()

    result = stage(project, conv)

    assert listing(project, conv) == NotCopiedFiles(listing_truncated=True)
    # The conversations folder the copy lives in is one of the entries seen.
    assert 0 < result.files < 5


@posix_only
def test_the_list_says_when_the_walk_stopped_at_its_depth(project, monkeypatch):
    monkeypatch.setattr(project_file_view, "MAX_DEPTH", 2)
    write(project, "a/near.md", "near")
    write(project, "a/b/deep.md", "deep")
    conv = uuid4()

    stage(project, conv)

    assert copied(project, conv) == {"a/near.md": "near"}
    assert listing(project, conv) == NotCopiedFiles(listing_truncated=True)


def test_the_copy_limits_default_to_the_decided_values(monkeypatch):
    """50 MiB a file, 200 files and 128 MiB a conversation, 10 seconds a
    turn; each can be set from the environment."""
    for name in ("MAX_FILE_BYTES", "MAX_FILES", "MAX_TOTAL_BYTES", "COPY_SECONDS"):
        monkeypatch.delenv(f"COWORK_TURN_PROJECT_FILES_{name}", raising=False)

    assert ProjectFileCopyLimits.from_settings() == ProjectFileCopyLimits(
        max_file_bytes=50 * 1024 * 1024, max_files=200, max_total_bytes=128 * 1024 * 1024, seconds=10.0,
    )
    monkeypatch.setenv("COWORK_TURN_PROJECT_FILES_MAX_FILES", "7")
    monkeypatch.setenv("COWORK_TURN_PROJECT_FILES_COPY_SECONDS", "2.5")
    assert ProjectFileCopyLimits.from_settings()[1:] == (7, 128 * 1024 * 1024, 2.5)


def test_the_servers_project_folders_are_never_ordinary():
    """Every folder the server keeps at a project's root is not ordinary
    there, in any case, or routing and the copy would treat a new one as the
    user's."""
    from cowork.services.artifact_roots import SERVER_PROJECT_FOLDERS

    for name in SERVER_PROJECT_FOLDERS:
        assert not project_file_view.ordinary_component(name, at_root=True)
        assert not project_file_view.ordinary_component(name.upper(), at_root=True)


@posix_only
def test_a_file_that_shrinks_while_it_is_copied_is_left_for_the_next_turn(project, monkeypatch):
    """A file whose bytes run out before its size was read is not the file
    the walk saw: its partial copy is removed, every descriptor is closed,
    and the next turn copies it whole."""
    write(project, "notes.md", "abcdefghijkl")
    conv = uuid4()
    real_read_bounded = project_file_copy.read_bounded

    def shrunk(fd, size, chunk_size=1 << 16):
        yield from real_read_bounded(fd, size - 4, chunk_size)

    monkeypatch.setattr(project_file_copy, "read_bounded", shrunk)
    open_before = len(os.listdir("/dev/fd"))

    result = stage(project, conv)

    assert len(os.listdir("/dev/fd")) == open_before
    assert (result.files, result.outcome) == (0, ProjectFilesOutcome.STAGED)
    assert copied(project, conv) == {}
    monkeypatch.setattr(project_file_copy, "read_bounded", real_read_bounded)
    assert stage(project, conv).files == 1
    assert copied(project, conv) == {"notes.md": "abcdefghijkl"}


@posix_only
@pytest.mark.parametrize(
    "planted",
    [
        "project-files/a\\b",
        "project-files/a\\b/inside.md",
        "project-files/data/a\\b",
        "project-files/pod-made/a\\b",
        f"{project_file_copy.REMOVED_DIRNAME}/a\\b",
        f"{project_file_copy.REMOVED_DIRNAME}/x\\y/inside.md",
    ],
)
def test_a_name_with_a_backslash_the_pod_writes_never_fails_a_later_turn(project, planted):
    """A name holding a backslash is a valid name on the shared store, and
    the pod can make one in its conversation's folder, at the top of its copy
    or in a folder, for one by unzipping an archive made on Windows. The copy
    removes it through the folder it listed it in, so every later turn copies
    as before and nothing of it is left."""
    write(project, "data/notes.md", "kept")
    conv = uuid4()
    stage(project, conv)
    conversation = copy_of(project, conv).parent
    write(conversation, planted, "the pod's")

    results = [stage(project, conv), stage(project, conv)]

    assert [result.outcome for result in results] == [ProjectFilesOutcome.STAGED] * 2
    assert copied(project, conv) == {"data/notes.md": "kept"}
    assert [path for path in conversation.rglob("*") if "\\" in path.name] == []
    assert not (conversation / project_file_copy.REMOVED_DIRNAME).exists()


@posix_only
@pytest.mark.parametrize("squatter", ["file", "link"])
def test_a_squatter_where_a_backslash_named_folders_copy_goes_is_replaced(project, tmp_path, squatter):
    """A project folder's name may hold a backslash. When the pod puts a file
    or a link where that folder's copy goes, the copy removes it through the
    folder's descriptor, where the backslash is an ordinary character, and the
    same turn copies the folder in its place."""
    write(project, "a\\b/notes.md", "kept")
    conv = uuid4()
    stage(project, conv)
    copy = copy_of(project, conv)
    shutil.rmtree(copy / "a\\b")
    outside = write(tmp_path, "outside/secret.txt", "secret")
    if squatter == "file":
        write(copy, "a\\b", "the pod's")
    else:
        (copy / "a\\b").symlink_to(outside.parent, target_is_directory=True)

    result = stage(project, conv)

    assert result.outcome == ProjectFilesOutcome.STAGED
    assert copied(project, conv) == {"a\\b/notes.md": "kept"}
    assert (copy / "a\\b").is_dir() and not (copy / "a\\b").is_symlink()
    assert outside.read_text() == "secret" and sorted(p.name for p in outside.parent.iterdir()) == ["secret.txt"]


@posix_only
def test_a_backslash_name_keeps_the_rest_of_the_direct_child_check(tmp_path):
    """Only the backslash rule is lifted, and only through a descriptor: a
    name that also holds a separator is refused before anything is removed,
    and the path fallback, which has no descriptor, refuses a backslash."""
    from cowork.common.paths import PinnedDir, pinned_dir

    (tmp_path / "x\\y").mkdir()
    write(tmp_path, "z", "kept")
    write(tmp_path, "a\\b", "kept")
    with pinned_dir(tmp_path) as parent:
        with pytest.raises(ValueError, match="direct-child"):
            files._secure_workspace_child(parent, "x\\y/../z")
    with pytest.raises(ValueError, match="direct-child"):
        files._secure_workspace_child(PinnedDir(None, tmp_path), "a\\b")

    assert (tmp_path / "z").read_text() == (tmp_path / "a\\b").read_text() == "kept"


@posix_only
def test_a_removed_folder_wider_than_the_budget_empties_over_the_next_turns(project, monkeypatch):
    """Listing the removed folder spends nothing of the removal budget, so
    however many names its top level holds, the budget empties some of them
    on every turn until none are left. A listing that spent the budget left
    nothing to empty the first folder with, and the folder never shrank."""
    write(project, "notes.md", "kept")
    conv = uuid4()
    stage(project, conv)
    removed = copy_of(project, conv).parent / project_file_copy.REMOVED_DIRNAME
    for index in range(60):
        write(removed, f"folder-{index}/junk.txt", "the pod's")
    monkeypatch.setattr(project_file_copy, "_REMOVAL_MAX_ENTRIES", 50)

    left = [120]
    for _turn in range(10):
        assert stage(project, conv).outcome is ProjectFilesOutcome.STAGED
        left.append(len(list(removed.rglob("*"))) if removed.exists() else 0)
        if left[-1] == 0:
            break

    assert left[-1] == 0, left
    assert all(later < earlier for earlier, later in zip(left, left[1:])), left
    assert copied(project, conv) == {"notes.md": "kept"}


def _deep_file(root: Path, components: list[str], content: bytes) -> None:
    """Write a file below ``root`` at ``components``, making each folder from
    its parent's descriptor, so the path can run past what one system call
    takes."""
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root, os.O_RDONLY)
    try:
        for name in components[:-1]:
            os.mkdir(name, dir_fd=fd)
            child = os.open(name, os.O_RDONLY, dir_fd=fd)
            os.close(fd)
            fd = child
        out = os.open(components[-1], os.O_WRONLY | os.O_CREAT, 0o600, dir_fd=fd)
        try:
            os.write(out, content)
        finally:
            os.close(out)
    finally:
        os.close(fd)


@posix_only
def test_the_list_names_files_only_while_it_fits_what_anton_reads(project):
    """anton reads at most 1 MiB of the list and calls a longer one
    unreadable, so 1,000 left-out files with long paths, which named by count
    alone make a list past 256 KiB, are named while the list fits in 256 KiB
    and counted after that."""
    folder = "f" * 200
    for index in range(1001):
        write(project, f"{folder}/{index:04d}-{'n' * 70}.md")
    conv = uuid4()

    result = stage(project, conv, max_files=1)

    path = copy_of(project, conv) / NOT_COPIED_FILENAME
    listed = listing(project, conv)
    assert result.not_copied == 1000
    assert path.stat().st_size <= project_file_copy.MAX_NOT_COPIED_LIST_BYTES
    assert 0 < len(listed.files) < 1000
    assert len(listed.files) + listed.unnamed == 1000
    assert {entry.reason for entry in listed.files} == {NotCopiedReason.TOO_MANY_FILES}


@posix_only
def test_a_path_longer_than_anton_reads_is_counted_not_named(project):
    """anton refuses the whole list when one path in it is longer than 4,096
    characters, so such a file is counted, and the rest are still named."""
    components = ["d" * 200] * 21 + ["deep.csv"]
    _deep_file(project, components, b"x" * 2000)
    write(project, "big.csv", "x" * 2000)
    conv = uuid4()

    result = stage(project, conv)

    assert len("/".join(components)) > project_file_copy.MAX_NOT_COPIED_PATH_CHARS
    assert result.not_copied == 2
    assert listing(project, conv) == NotCopiedFiles(
        files=[project_file_copy.NotCopiedFile(path="big.csv", size=2000, reason=NotCopiedReason.TOO_LARGE)],
        unnamed=1,
    )


@posix_only
def test_a_set_aside_counts_what_both_passes_wrote(project, monkeypatch):
    """When the pod left more in the copy than one turn removes, the first
    pass's copies are set aside with the folder and the copy runs again. The
    turn's log line counts what both passes wrote, so the cost the pod forces
    shows."""
    source = write(project, "notes.md", "first")
    conv = uuid4()
    stage(project, conv)
    source.write_text("third")
    for index in range(40):
        write(copy_of(project, conv), f"junk-{index}.txt", "the pod's")
    monkeypatch.setattr(project_file_copy, "_REMOVAL_MAX_ENTRIES", 10)

    result = stage(project, conv)

    assert result.outcome is ProjectFilesOutcome.STAGED
    assert copied(project, conv) == {"notes.md": "third"}
    assert (result.files, result.bytes, result.copied, result.copied_bytes) == (1, 5, 2, 10)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("COPY_SECONDS", "nan"),
        ("COPY_SECONDS", "inf"),
        ("COPY_SECONDS", "0"),
        ("COPY_SECONDS", "-1"),
        ("COPY_SECONDS", "61"),
        ("MAX_FILES", "-1"),
        ("MAX_FILES", "2001"),
        ("MAX_FILE_BYTES", "-5"),
        ("MAX_TOTAL_BYTES", "0"),
        ("COPY_SLOTS", "0"),
    ],
)
def test_a_copy_setting_out_of_its_bounds_is_refused(monkeypatch, name, value):
    """NaN never passes a deadline, so it would turn the copy's time budget
    off; a copy past 2,000 files is more than anton's scan of it reads."""
    from pydantic import ValidationError

    from cowork.common.settings.app_settings import TurnQueueSettings

    monkeypatch.setenv(f"COWORK_TURN_PROJECT_FILES_{name}", value)

    with pytest.raises(ValidationError):
        TurnQueueSettings()


@posix_only
def test_a_copy_limit_of_no_files_empties_each_copy_on_its_next_turn(project, monkeypatch):
    """COWORK_TURN_PROJECT_FILES_MAX_FILES=0 turns the copy off without a
    code change: the server starts, and a conversation's next turn names
    every file as not copied and leaves none in its copy."""
    write(project, "chapter-1.md", "The porter kept the keys.")
    write(project, "data/sales.csv", "a,b\n1,2\n")
    conv = uuid4()
    stage(project, conv)
    assert copied(project, conv) == {"chapter-1.md": "The porter kept the keys.", "data/sales.csv": "a,b\n1,2\n"}
    monkeypatch.setenv("COWORK_TURN_PROJECT_FILES_MAX_FILES", "0")

    result = stage_project_files(project, conv, scope=SCOPE, limits=ProjectFileCopyLimits.from_settings())

    assert copied(project, conv) == {}
    assert not_copied(project, conv) == {
        "chapter-1.md": NotCopiedReason.TOO_MANY_FILES,
        "data/sales.csv": NotCopiedReason.TOO_MANY_FILES,
    }
    assert (result.files, result.copied, result.outcome) == (0, 0, ProjectFilesOutcome.STAGED)
