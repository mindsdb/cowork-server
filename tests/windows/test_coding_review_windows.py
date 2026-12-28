"""Run the versioned Review read through the real Windows Git sandbox."""

import sys
from pathlib import Path

import pytest

from tests.support.coding.service_fakes import git, repository

from cowork.coding.workspace import WorkspaceError, WorkspaceManager


@pytest.mark.skipif(sys.platform != "win32", reason="Windows sandbox account")
def test_sandboxed_review_refuses_later_edits(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    base = manager.git.run(repo, "rev-parse", "HEAD").stdout.strip()
    # As with a machine-wide LFS installation, the presence of a configured
    # filter sends status and diff through the sandbox even for a text file.
    git(repo, "config", "filter.review-test.clean", "cat")
    assert manager.git._filter_settings(repo)[1]
    file = repo / "README.md"
    file.write_text("reviewed\n", encoding="utf-8")
    row, = manager.diff(str(repo), base)
    assert row.review_version and "reviewed" in row.patch
    file.write_text("later edit\n", encoding="utf-8")
    with pytest.raises(WorkspaceError, match="changed since review"):
        manager.review_file_action(
            str(repo), row.path, "discard", base_revision=base, expected_version=row.review_version,
        )
    assert file.read_text(encoding="utf-8") == "later edit\n"
