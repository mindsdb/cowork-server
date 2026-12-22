"""Sandboxed Git reads that use a private index, through the real Windows sandbox.

A configured filter sends ``git diff`` into the sandbox, which runs under
another Windows account. Git for Windows configures ``filter.lfs`` itself, so
this is the usual case on a customer's computer.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from cowork.coding.contracts import PermissionMode
from cowork.coding.workspace import WorkspaceManager, _shared_scratch

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows sandbox accounts and access lists")


def git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def repository(path: Path, *, commit: bool = True) -> Path:
    path.mkdir(parents=True)
    git(path, "init", "-q")
    git(path, "config", "user.email", "cowork@example.invalid")
    git(path, "config", "user.name", "Cowork Test")
    git(path, "config", "maintenance.auto", "false")
    (path / "README.md").write_text("base\n", encoding="utf-8")
    git(path, "add", ".")
    if commit:
        git(path, "commit", "-q", "-m", "base")
    return path


@pytest.fixture
def manager(monkeypatch: pytest.MonkeyPatch) -> Iterator[WorkspaceManager]:
    # A filter no file uses: Git never runs it, but its presence sends reads
    # into the sandbox whatever the machine's own Git configuration holds.
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "filter.cowork-test.clean")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "cat")
    def retry_writable(function, failed: str, _exc: BaseException) -> None:
        os.chmod(failed, stat.S_IWRITE)
        function(failed)

    # Under the user profile like the app's home, not under pytest's temp
    # folder, so the folders inherit the access they have in production.
    root = Path.home() / f".cowork-sandbox-index-{uuid.uuid4().hex[:8]}"
    root.mkdir()
    try:
        manager = WorkspaceManager(root / "coding")
        probe = repository(root / "probe")
        assert manager.git._filter_settings(probe)[1], "the reads would not run in the sandbox"
        yield manager
    finally:
        shutil.rmtree(root, onexc=retry_writable)


def test_apply_locally_reads_the_handoff_index_in_the_sandbox(manager: WorkspaceManager) -> None:
    repo = repository(manager.root.parent / "apply")
    prepared = manager.prepare("apply", str(repo))
    (prepared.workspace_path / "README.md").write_text("from task\n", encoding="utf-8")
    (prepared.workspace_path / "added.txt").write_text("new\n", encoding="utf-8")

    manager.apply_to_source("apply", str(repo), str(prepared.workspace_path), prepared.base_revision)

    assert (repo / "README.md").read_text(encoding="utf-8") == "from task\n"
    assert (repo / "added.txt").read_text(encoding="utf-8") == "new\n"


def test_local_changes_are_read_through_a_private_index_and_object_store(manager: WorkspaceManager) -> None:
    repo = repository(manager.root.parent / "local-changes")
    (repo / "README.md").write_text("local edit\n", encoding="utf-8")
    (repo / "untracked.txt").write_text("local\n", encoding="utf-8")

    prepared = manager.prepare("local-changes", str(repo), include_local_changes=True)

    assert (prepared.workspace_path / "README.md").read_text(encoding="utf-8") == "local edit\n"
    assert (prepared.workspace_path / "untracked.txt").read_text(encoding="utf-8") == "local\n"
    # The private object store held read-only Git objects; it is gone.
    assert list(manager.scratch_root.iterdir()) == []


def test_a_repository_without_commits_starts_from_its_staged_files(manager: WorkspaceManager) -> None:
    repo = repository(manager.root.parent / "no-commits", commit=False)

    prepared = manager.prepare("no-commits", str(repo))

    assert (prepared.workspace_path / "README.md").read_text(encoding="utf-8") == "base\n"


def staged_diff(manager: WorkspaceManager, repo: Path, folder: Path) -> subprocess.CompletedProcess[str]:
    index = folder / "index"
    shutil.copyfile(repo / ".git" / "index", index)
    return manager.git.run(repo, "diff", "--cached", "--quiet", environment={"GIT_INDEX_FILE": str(index)}, check=False)


def test_only_a_sandboxed_read_needs_its_index_outside_tempfile(
    manager: WorkspaceManager, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The control for this file: without the first failure, the reads above
    # did not run under the sandbox account and prove nothing.
    repo = repository(manager.root.parent / "control")
    with tempfile.TemporaryDirectory() as private:
        refused = staged_diff(manager, repo, Path(private))
        assert refused.returncode not in (0, 1), refused.stderr
        with _shared_scratch(manager.scratch_root) as shared:
            assert staged_diff(manager, repo, shared).returncode == 0

        # With no filter configured, Git reads as the server's own account.
        empty = manager.root.parent / "gitconfig"
        empty.write_text("", encoding="utf-8")
        monkeypatch.delenv("GIT_CONFIG_COUNT")
        monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
        assert not manager.git._filter_settings(repo)[1]
        assert staged_diff(manager, repo, Path(private)).returncode == 0


def test_a_sandboxed_commit_respects_custom_global_ignore_rules(
    manager: WorkspaceManager, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = repository(manager.root.parent / "global-ignore")
    config = manager.root.parent / "custom-config"
    (config / "git").mkdir(parents=True)
    (config / "git/ignore").write_text("cowork-ignore-me.txt\n", encoding="utf-8")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    monkeypatch.delenv("GIT_CONFIG_GLOBAL", raising=False)
    (repo / "cowork-ignore-me.txt").write_text("ignored", encoding="utf-8")
    (repo / "added.txt").write_text("included", encoding="utf-8")

    manager.commit(str(repo), "Change", manager.check_policy("commit", PermissionMode.workspace, False))

    names = subprocess.check_output(["git", "ls-tree", "--name-only", "HEAD"], cwd=repo, text=True)
    assert names.splitlines() == ["README.md", "added.txt"]


def test_a_sandboxed_commit_records_what_the_sandbox_staged(manager: WorkspaceManager) -> None:
    # Staging runs in the sandbox and writes Git objects the app copies in
    # afterwards. Git marks them read-only, which Windows refuses to delete.
    repo = repository(manager.root.parent / "commit")
    (repo / "README.md").write_text("changed\n", encoding="utf-8")
    (repo / "added.txt").write_text("new\n", encoding="utf-8")

    manager.commit(str(repo), "Change", manager.check_policy("commit", PermissionMode.workspace, False))

    def output(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout

    assert output("show", "HEAD:README.md") == "changed\n"
    assert output("show", "HEAD:added.txt") == "new\n"
    assert output("status", "--porcelain") == ""
    output("fsck", "--no-dangling")
    assert list(manager.scratch_root.iterdir()) == []


def test_a_hook_may_stash_but_not_move_a_branch(manager: WorkspaceManager) -> None:
    # Stash-backed formatters such as lint-staged create refs/stash. The
    # sandbox cannot grant that file before it exists, so the refs folder is
    # writable while the branches already in it stay read-only.
    repo = repository(manager.root.parent / "stash")
    git(repo, "branch", "protected")
    git(repo, "commit", "--allow-empty", "-m", "second")

    def revision(ref: str) -> str:
        return subprocess.check_output(["git", "rev-parse", ref], cwd=repo, text=True).strip()

    original = revision("refs/heads/protected")
    assert original != revision("HEAD")
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.write_text(
        "#!/bin/sh\n"
        # lint-staged's backup: create a stash, store it, drop it at the end.
        "backup=$(git stash create) && [ -n \"$backup\" ] || exit 1\n"
        "git stash store --quiet --message 'lint-staged automatic backup' \"$backup\" || exit 1\n"
        "git stash drop --quiet || exit 1\n"
        "git update-ref refs/heads/protected HEAD 2>/dev/null\n"
        "git update-ref refs/heads/moved HEAD 2>/dev/null\n"
        "exit 0\n",
        encoding="utf-8",
        newline="\n",
    )
    (repo / "README.md").write_text("changed\n", encoding="utf-8")

    manager.commit(str(repo), "Change", manager.check_policy("commit", PermissionMode.workspace, False))

    def output(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout

    assert output("log", "-1", "--format=%s") == "Change\n"
    assert revision("refs/heads/protected") == original
    assert not (repo / ".git" / "refs" / "heads" / "moved").exists()
    assert output("status", "--porcelain") == ""
