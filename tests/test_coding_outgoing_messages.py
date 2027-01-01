from __future__ import annotations

from pathlib import Path

import pytest

from tests.support.coding.service_fakes import git, repository

from cowork.coding import delivery
from cowork.coding.delivery import ProjectDeliveryService
from cowork.coding.workspace import GitRunner, WorkspaceError

pytestmark = pytest.mark.usefixtures("desktop_project_catalogue")


@pytest.fixture
def history(tmp_path: Path) -> tuple[Path, Path]:
    repo = repository(tmp_path)
    remote = tmp_path / "destination.git"
    git(tmp_path, "init", "--bare", str(remote))
    git(repo, "push", "--no-verify", str(remote), "HEAD:refs/heads/published")
    return repo, remote


def _head(*, repo: Path) -> str:
    return GitRunner().run(repo, "rev-parse", "HEAD").stdout.strip()


def _messages(*, repo: Path, remote: Path, revision: str) -> list[tuple[str, str]]:
    seen: list[tuple[str, str]] = []
    ProjectDeliveryService().check_outgoing_messages(
        workspace_path=str(repo), revision=revision, remote_url=str(remote), environment={},
        check_message=lambda oid, message: seen.append((oid, message)),
    )
    return seen


def test_pinned_commit_includes_all_merge_parents_and_full_messages(history: tuple[Path, Path]) -> None:
    repo, remote = history
    git(repo, "checkout", "-b", "work")
    git(repo, "commit", "--allow-empty", "-m", "First change")
    first = _head(repo=repo)
    git(repo, "checkout", "-b", "side", "HEAD^")
    body = "Second change\n\nRésumé\n\n" + "a" * 8192 + "\n\nTrailer: retained"
    git(repo, "commit", "--allow-empty", "-m", body)
    second = _head(repo=repo)
    git(repo, "checkout", "work")
    git(repo, "merge", "--no-ff", "-m", "Join", "side")
    revision = _head(repo=repo)
    git(repo, "commit", "--allow-empty", "-m", "Later change")

    assert sorted(_messages(repo=repo, remote=remote, revision=revision)) == sorted([
        (first, "First change\n"), (second, body + "\n"), (revision, "Join\n"),
    ])


def test_push_checks_again_if_an_old_message_would_now_be_published(history: tuple[Path, Path]) -> None:
    repo, remote = history
    base = _head(repo=repo)
    git(repo, "commit", "--allow-empty", "-m", "Earlier")
    earlier = _head(repo=repo)
    git(repo, "push", "--no-verify", str(remote), "HEAD:refs/heads/other")
    git(repo, "commit", "--allow-empty", "-m", "Latest")
    revision = _head(repo=repo)
    assert _messages(repo=repo, remote=remote, revision=revision) == [(revision, "Latest\n")]

    git(remote, "update-ref", "refs/heads/other", base)

    def reject(oid: str, message: str) -> None:
        if oid == earlier:
            assert message == "Earlier\n"
            raise ValueError("Refused by caller")

    with pytest.raises(ValueError, match="Refused by caller"):
        ProjectDeliveryService().push_commit(str(repo), revision, "review", str(remote), {}, check_message=reject)
    assert GitRunner().run(remote, "for-each-ref", "--format=%(refname)").stdout.splitlines() == [
        "refs/heads/other", "refs/heads/published",
    ]


def test_replacements_and_url_rewrites_cannot_hide_a_message(
    history: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, remote = history
    base = _head(repo=repo)
    git(repo, "commit", "--allow-empty", "-m", "Original message")
    revision = _head(repo=repo)
    decoy = tmp_path / "decoy.git"
    git(tmp_path, "init", "--bare", str(decoy))
    git(repo, "push", "--no-verify", str(decoy), "HEAD:refs/heads/other")
    git(repo, "replace", revision, base)
    git(repo, "config", f"url.{decoy}.insteadOf", str(remote))
    monkeypatch.setenv("GIT_DIR", str(decoy))
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.{decoy}.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", str(remote))

    assert _messages(repo=repo, remote=remote, revision=revision) == [(revision, "Original message\n")]


def test_unicode_line_separator_in_a_ref_name_cannot_fabricate_an_advertised_tip(
    history: tuple[Path, Path],
) -> None:
    repo, remote = history
    base = _head(repo=repo)
    git(repo, "commit", "--allow-empty", "-m", "New message")
    revision = _head(repo=repo)
    git(remote, "update-ref", f"refs/heads/other\u2028{revision}", base)

    assert _messages(repo=repo, remote=remote, revision=revision) == [(revision, "New message\n")]


@pytest.mark.parametrize("limit", ["_MAX_OUTGOING_COMMITS", "_MAX_OUTGOING_COMMIT_BYTES"])
def test_excessive_history_fails_before_any_partial_result(
    history: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, limit: str,
) -> None:
    repo, remote = history
    git(repo, "commit", "--allow-empty", "-m", "One")
    git(repo, "commit", "--allow-empty", "-m", "Two")
    monkeypatch.setattr(delivery, limit, 1)
    with pytest.raises(WorkspaceError, match="check every message"):
        ProjectDeliveryService().check_outgoing_messages(
            workspace_path=str(repo), revision=_head(repo=repo), remote_url=str(remote), environment={},
            check_message=lambda oid, message: pytest.fail("partial history"),
        )


def test_unreadable_parent_prevents_approval(history: tuple[Path, Path], tmp_path: Path) -> None:
    repo, remote = history
    git(repo, "commit", "--allow-empty", "-m", "New commit")
    shallow = tmp_path / "shallow"
    git(tmp_path, "clone", "--depth=1", repo.as_uri(), str(shallow))
    with pytest.raises(WorkspaceError):
        _messages(repo=shallow, remote=remote, revision=_head(repo=repo))


def test_unsupported_message_encoding_fails_closed(history: tuple[Path, Path]) -> None:
    repo, remote = history
    git(repo, "-c", "i18n.commitEncoding=ISO-8859-1", "commit", "--allow-empty", "-m", "Body")
    with pytest.raises(WorkspaceError, match="Could not read every outgoing commit message"):
        _messages(repo=repo, remote=remote, revision=_head(repo=repo))
