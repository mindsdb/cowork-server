from uuid import uuid4

import pytest

from cowork.coding.project_models import LocalFolderResource, RepositoryResource
from cowork.factory.event_stream import stream_position
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.work_item_contracts import RepositorySelection, WorkItemCreate, WorkItemPatch
from cowork.factory.work_item_repositories import (
    RepositoryWithoutRemote, WorkItemProjectNotFound, WorkItemRepositoryError, refusal_detail,
    resolve_work_item_repositories,
)
from cowork.factory.work_items import create_work_item, get_work_item, patch_work_item
from cowork.factory.write_path import read_transaction


@pytest.fixture
def project_resources(factory_work_item_project, factory_home, add_work_item_project_resources):
    def resolve(selection=None, project_id=factory_work_item_project):
        with read_transaction(db_uri=factory_home.db_uri) as session:
            return resolve_work_item_repositories(session=session, project_id=project_id, selection=selection)

    return add_work_item_project_resources, resolve


def test_copy_project_order_and_selected_branch_overrides(project_resources):
    add, resolve = project_resources
    add(LocalFolderResource(id="files", name="Files", path="/work/files", computer_id="desktop"))
    assert resolve() == []
    add(
        RepositoryResource(id="srv", name="Server", source_url="git@github.com:sample/server.git", default_branch="staging"),
        RepositoryResource(id="ui", name="App", source_url="https://gitlab.com/team/web/app.git", default_branch="main"),
    )
    defaults = resolve()
    assert [(repo.resource_id, repo.repo, repo.base_branch, repo.branch_created_at) for repo in defaults] == [
        ("srv", "sample/server", "staging", None), ("ui", "team/web/app", "main", None),
    ]
    assert resolve([]) == []
    picked = resolve([RepositorySelection(resource_id="ui", base_branch="release")])
    assert [(repo.repo, repo.base_branch) for repo in picked] == [("team/web/app", "release")]
    assert resolve()[1].base_branch == "main"


@pytest.mark.parametrize(("row", "missing"), [
    ({"source_url": "/Users/example/checkouts/private", "default_branch": "main"}, "remote repository identity"),
    ({"source_url": "https://github.com/sample/api"}, "default branch"),
])
def test_only_selected_rows_require_a_remote_identity_and_a_default_branch(project_resources, row, missing):
    add, resolve = project_resources
    add(
        RepositoryResource(id="old", name="Older checkout", **row),
        RepositoryResource(id="ok", name="Ready", source_url="https://github.com/sample/ok", default_branch="dev"),
    )
    for selection in (None, [RepositorySelection(resource_id="old", base_branch="release")]):
        with pytest.raises(WorkItemRepositoryError, match=r"Older checkout \(old\).*" + missing):
            resolve(selection)
    assert [item.repo for item in resolve([RepositorySelection(resource_id="ok")])] == ["sample/ok"]
    assert resolve([]) == []


def test_a_checkout_with_no_remote_stays_a_folder_and_a_selection_of_it_names_the_missing_remote(project_resources):
    add, resolve = project_resources
    add(
        RepositoryResource(id="scratch", name="Scratch", local_path="/checkout/scratch", computer_id="desktop"),
        RepositoryResource(id="ok", name="Ready", source_url="https://github.com/sample/ok", default_branch="dev"),
    )
    assert [item.resource_id for item in resolve()] == ["ok"]
    with pytest.raises(RepositoryWithoutRemote) as refused:
        resolve([RepositorySelection(resource_id="scratch")])
    assert refusal_detail(error=refused.value) == {
        "code": "repository_without_remote", "repository": "Scratch",
        "message": "Repository Scratch (scratch) is missing its remote repository identity",
    }
    assert refusal_detail(error=WorkItemRepositoryError("Repository x is selected twice")) == "Repository x is selected twice"


def test_a_selection_must_name_distinct_repository_rows_in_its_project(project_resources):
    add, resolve = project_resources
    add(
        LocalFolderResource(id="files", name="Files", path="/work/files", computer_id="desktop"),
        RepositoryResource(id="srv", name="Server", source_url="https://github.com/sample/server", default_branch="main"),
    )
    for invalid in ("files", "another-project-row"):
        with pytest.raises(WorkItemRepositoryError, match=invalid):
            resolve([RepositorySelection(resource_id=invalid)])
    with pytest.raises(WorkItemRepositoryError, match="selected twice"):
        resolve([RepositorySelection(resource_id="srv")] * 2)
    with pytest.raises(WorkItemProjectNotFound):
        resolve([], project_id=str(uuid4()))


def test_project_ssh_identities_work_for_new_and_previously_saved_rows(project_resources):
    add, resolve = project_resources
    fresh = RepositoryResource(
        id="new", name="New", source_url="deploy@gitlab.com:team/sub/lib.git", default_branch="main",
    )
    assert (fresh.provider, fresh.repository) == ("gitlab", "team/sub/lib")
    legacy = RepositoryResource(id="old", name="Old", source_url="bot@git.example:team/api.git", default_branch="main")
    # Serialize the derived identity that older releases recorded on disk.
    legacy = legacy.model_copy(update={"repository": "bot@git.example:team/api", "provider": "git"})
    custom = RepositoryResource(
        id="alias", name="Alias", source_url="deploy@git.example:mirrors/fork.git",
        provider="gitlab", repository="upstream/lib", default_branch="main",
    )
    add(fresh, legacy, custom)
    assert [row.repo for row in resolve()] == ["team/sub/lib", "team/api", "upstream/lib"]


def test_invalid_branches_roll_back_draft_or_edit(
    factory_home, factory_work_item_project, add_work_item_project_resources,
):
    scope = {"db_uri": factory_home.db_uri, "owner_user_id": "owner"}
    run_factory_migrations(db_uri=factory_home.db_uri)
    add_work_item_project_resources(
        RepositoryResource(
            id="bad", name="Broken default", source_url="ssh://deploy@git.example/team/bad.git",
            default_branch="release candidate",
        ),
        RepositoryResource(
            id="ok", name="Usable", source_url="https://git.example/team/ok.git", default_branch="feature/v2.0",
        ),
    )
    for selection in (None, [RepositorySelection(resource_id="bad", base_branch="main")]):
        draft = WorkItemCreate(title="Draft", repositories=selection)
        with pytest.raises(WorkItemRepositoryError, match=r"Broken default \(bad\).*invalid default branch"):
            create_work_item(**scope, project_id=factory_work_item_project, item=draft)
    assert stream_position(db_uri=factory_home.db_uri).last_seq == 0
    selected = RepositorySelection(resource_id="ok", base_branch="release/café-v2")
    item = create_work_item(
        **scope, project_id=factory_work_item_project, item=WorkItemCreate(title="Draft", repositories=[selected]),
    )
    # The refused creates left no work item behind.
    assert factory_home.rows(sql="SELECT id FROM factory_work_items") == [(item.id,)]
    assert item.repositories[0].base_branch == "release/café-v2"
    for invalid in ("release candidate", "release..v2", "-option", "refs/.private", "feature.lock/topic", "HEAD", "@{-1}"):
        patch = WorkItemPatch(title="Renamed", repositories=[RepositorySelection(resource_id="ok", base_branch=invalid)])
        with pytest.raises(WorkItemRepositoryError, match=r"Usable \(ok\).*invalid base branch"):
            patch_work_item(**scope, work_item_id=item.id, patch=patch)
    assert get_work_item(**scope, work_item_id=item.id) == item
    assert stream_position(db_uri=factory_home.db_uri).last_seq == 1
