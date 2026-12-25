"""The branch and commit Factory health names: read once from the git files of
the sidecar's own checkout, and None wherever that isn't a git checkout of its
own."""

from __future__ import annotations

import functools
import logging
import subprocess
from pathlib import Path

import pytest

from cowork.factory import checkout, lineage

NO_REVISION = checkout.CheckoutRevision(branch=None, commit=None)


def _git(*, cwd: Path, args: list[str]) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def _commit(*, cwd: Path, message: str) -> None:
    identity = ["-c", "user.email=t@example.test", "-c", "user.name=t"]
    _git(cwd=cwd, args=[*identity, "commit", "-q", "--allow-empty", "-m", message])


def _warnings(caplog) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.name == "cowork.factory.checkout" and record.levelno == logging.WARNING
    ]


def _read_from(*, monkeypatch, folder: Path) -> None:
    """Point the read at ``folder`` in place of the folder that holds the
    running ``cowork`` package."""
    monkeypatch.setattr(checkout, "checkout_head", functools.partial(lineage.checkout_head, folder=folder))
    checkout.read_checkout_revision.cache_clear()


@pytest.fixture(autouse=True)
def _fresh_cache():
    checkout.read_checkout_revision.cache_clear()
    yield
    checkout.read_checkout_revision.cache_clear()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A git repository whose top level holds the package folder, as an editable
    install of a cowork-server checkout has it. Its branch is a loose ref."""
    # The git commands that build the fixtures act on the folders they name.
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR"):
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "cowork-server"
    (root / "cowork").mkdir(parents=True)
    (root / "cowork" / "__init__.py").write_text("")
    _git(cwd=root, args=["init", "-q", "-b", "factory-m0"])
    _commit(cwd=root, message="init")
    _read_from(monkeypatch=monkeypatch, folder=root)
    return root


def test_a_loose_branch_ref_answers_its_branch_and_full_commit(repo, caplog):
    caplog.set_level(logging.WARNING)
    assert (repo / ".git" / "refs" / "heads" / "factory-m0").is_file()

    revision = checkout.read_checkout_revision()

    assert revision == checkout.CheckoutRevision(
        branch="factory-m0", commit=_git(cwd=repo, args=["rev-parse", "HEAD"])
    )
    assert _warnings(caplog) == []


def test_a_packed_branch_ref_answers_its_branch_and_commit(repo):
    _git(cwd=repo, args=["pack-refs", "--all", "--prune"])
    assert not (repo / ".git" / "refs" / "heads" / "factory-m0").exists()

    assert checkout.read_checkout_revision() == checkout.CheckoutRevision(
        branch="factory-m0", commit=_git(cwd=repo, args=["rev-parse", "HEAD"])
    )


def test_a_linked_worktree_answers_its_own_branch_and_commit(repo, tmp_path, monkeypatch):
    """A branch name keeps every part after ``refs/heads/``, slashes included."""
    worktree = tmp_path / "worktree"
    _git(cwd=repo, args=["worktree", "add", "-q", "-b", "feature/health", str(worktree)])
    _commit(cwd=worktree, message="on the feature branch")
    assert (worktree / ".git").is_file()
    _read_from(monkeypatch=monkeypatch, folder=worktree)

    assert checkout.read_checkout_revision() == checkout.CheckoutRevision(
        branch="feature/health", commit=_git(cwd=worktree, args=["rev-parse", "HEAD"])
    )


def test_a_detached_head_answers_no_branch(repo):
    _git(cwd=repo, args=["checkout", "-q", "--detach"])

    revision = checkout.read_checkout_revision()

    assert revision == checkout.CheckoutRevision(branch=None, commit=_git(cwd=repo, args=["rev-parse", "HEAD"]))


def test_a_tag_named_like_the_branch_leaves_the_branch_name_alone(repo):
    """``git rev-parse --abbrev-ref HEAD`` prints ``heads/factory-m0`` once a
    tag ``factory-m0`` exists."""
    _git(cwd=repo, args=["tag", "factory-m0"])

    assert checkout.read_checkout_revision().branch == "factory-m0"


def test_the_answer_is_read_once_per_process(repo):
    first = checkout.read_checkout_revision()
    _commit(cwd=repo, message="pulled")

    assert checkout.read_checkout_revision() == first


def test_an_inherited_git_dir_leaves_the_answer_unchanged(repo, tmp_path, monkeypatch):
    """No git runs, so ``GIT_DIR``, ``GIT_WORK_TREE`` and ``GIT_COMMON_DIR``
    can't point the read at another repository."""
    other = tmp_path / "other"
    other.mkdir()
    _git(cwd=other, args=["init", "-q", "-b", "elsewhere"])
    _commit(cwd=other, message="another repository")
    expected = checkout.CheckoutRevision(branch="factory-m0", commit=_git(cwd=repo, args=["rev-parse", "HEAD"]))
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    monkeypatch.setenv("GIT_COMMON_DIR", str(other / ".git"))

    assert checkout.read_checkout_revision() == expected


def test_a_folder_with_no_git_answers_none_and_logs_nothing(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    _read_from(monkeypatch=monkeypatch, folder=tmp_path)

    assert checkout.read_checkout_revision() == NO_REVISION
    assert _warnings(caplog) == []


def test_a_package_inside_another_repository_answers_none(repo, monkeypatch, caplog):
    """A published sidecar under a home folder kept in git must not report
    that repository's commit as its own."""
    caplog.set_level(logging.WARNING)
    nested = repo / "site-packages"
    (nested / "cowork").mkdir(parents=True)
    _read_from(monkeypatch=monkeypatch, folder=nested)

    assert checkout.read_checkout_revision() == NO_REVISION
    assert _warnings(caplog) == []


def _non_utf8_head(repo: Path) -> None:
    (repo / ".git" / "HEAD").write_bytes(b"ref: refs/heads/fix-\xff\n")


def _non_utf8_packed_refs(repo: Path) -> None:
    """The branch HEAD names sits in packed-refs beside a branch whose name
    holds a byte that isn't UTF-8."""
    _git(cwd=repo, args=["pack-refs", "--all", "--prune"])
    commit = _git(cwd=repo, args=["rev-parse", "HEAD"])
    with (repo / ".git" / "packed-refs").open("ab") as packed:
        packed.write(commit.encode() + b" refs/heads/fix-\xff\n")


def _missing_ref(repo: Path) -> None:
    """HEAD names a branch that neither a loose ref nor packed-refs holds."""
    _git(cwd=repo, args=["pack-refs", "--all", "--prune"])
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/gone\n")


@pytest.mark.parametrize(
    "break_checkout, error_type",
    [
        (_non_utf8_head, "UnicodeDecodeError"),
        (_non_utf8_packed_refs, "UnicodeDecodeError"),
        (_missing_ref, "CheckoutUnreadable"),
    ],
    ids=["non-utf8-head", "non-utf8-packed-refs", "missing-ref"],
)
def test_a_git_folder_with_no_readable_commit_answers_none_and_logs_why(repo, caplog, break_checkout, error_type):
    caplog.set_level(logging.WARNING)
    break_checkout(repo)

    assert checkout.read_checkout_revision() == NO_REVISION
    [warning] = _warnings(caplog)
    assert (warning.event, warning.reason, warning.error_type) == (
        "factory_checkout_read_failed",
        "unreadable",
        error_type,
    )


def test_a_sha256_commit_answers_no_commit_and_logs_nothing(tmp_path, monkeypatch, caplog):
    """The body carries a 40-digit commit, so a SHA-256 repository's 64-digit
    commit answers None. It was read, so nothing is logged."""
    caplog.set_level(logging.WARNING)
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("c" * 64 + "\n")
    _read_from(monkeypatch=monkeypatch, folder=tmp_path)

    assert checkout.read_checkout_revision() == NO_REVISION
    assert _warnings(caplog) == []
