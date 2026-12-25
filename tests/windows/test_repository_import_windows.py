"""Native discovery and Add use Windows' directory identities and reparse-point attributes."""

import os
from uuid import UUID

import pytest

from cowork.factory.project_extra_folders import ExtraFolderRefused
from cowork.factory.repository_import import RepositoryImportRefused, add_repositories, preview_repositories
from cowork.factory.repository_import_contract import RepositoryImportSelection
from tests.factory.conftest import (
    factory_database_template as factory_database_template,
    factory_db_uri as factory_db_uri,
    factory_home as factory_home,
    factory_work_item_project as factory_work_item_project,
    migrated_factory_database as migrated_factory_database,
)
from tests.factory.test_repository_import import _code
from tests.factory.test_worktrees import git
from tests.support.coding.service_fakes import repository

pytestmark = pytest.mark.skipif(os.name != "nt", reason="native Windows directory identities and junctions")


def test_checkout_linked_worktree_junction_and_changed_selection(tmp_path, factory_home, factory_work_item_project):
    import _winapi

    project_id = UUID(factory_work_item_project)
    checkouts = tmp_path / "checkouts"
    checkouts.mkdir()
    source = repository(tmp_path)
    git(source, "branch", "-M", "release")
    git(checkouts, "clone", str(source), "ordinary")
    ordinary = checkouts / "ordinary"
    git(ordinary, "remote", "set-url", "origin", "https://example.org/group/ordinary.git")
    git(ordinary, "worktree", "add", "--detach", str(checkouts / "linked"))
    _winapi.CreateJunction(str(ordinary), str(checkouts / "junction"))
    preview = preview_repositories(db_uri=factory_home.db_uri, project_id=project_id, folder=str(checkouts))
    rows = {row.name: row for row in preview.rows}
    assert rows["ordinary"].status == rows["linked"].status == "available"
    assert "junction" not in rows or rows["junction"].status == "unavailable"
    with pytest.raises(ExtraFolderRefused, match="inside_private_storage"):
        preview_repositories(db_uri=factory_home.db_uri, project_id=project_id, folder=str(factory_home.home))

    before = _code(home=factory_home, project_id=factory_work_item_project)
    body = RepositoryImportSelection(folder=str(checkouts), names=["ordinary"],
                                     row_revisions={"ordinary": rows["ordinary"].revision},
                                     preview_revision=preview.preview_revision, expected_settings_revision=before.settings_revision)
    ordinary.rename(checkouts / "old")
    git(checkouts, "clone", str(source), "ordinary")
    git(ordinary, "remote", "set-url", "origin", "https://example.org/group/ordinary.git")
    with pytest.raises(RepositoryImportRefused, match="selection_changed"):
        add_repositories(db_uri=factory_home.db_uri, project_id=project_id, body=body)
    assert _code(home=factory_home, project_id=factory_work_item_project).resources == []
