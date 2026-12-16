"""The Repositories card's preview and atomic Add against real Git checkouts and the signed-in sidecar."""

import asyncio
import os
from pathlib import Path
from uuid import UUID

import pytest

from cowork.coding.project_models import MAX_PROJECT_RESOURCES, RepositoryResource
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER
from cowork.factory.repository_import_contract import (
    REPOSITORY_IMPORT_ADD_PATH, REPOSITORY_IMPORT_PREVIEW_PATH, RepositoryImportRow,
)
from cowork.factory.work_item_contracts import RepositorySelection, WorkItemCreate
from cowork.factory.work_items import create_work_item
from cowork.factory.worktrees import prepare_worktrees
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.services.project_repositories import ProjectRepositoryService
from cowork.services.projects import ProjectService
from tests.factory import test_start_box
from tests.factory.test_launch_go import BEARER, OWNER, WINDOW
from tests.factory.test_start_box import START
from tests.factory.test_worktrees import git

api = test_start_box.api


def _project(*, session, project_id):
    scoped = ScopedSession(session, LOCAL_SCOPE)
    return ProjectService(scoped).get_project(UUID(project_id)), ProjectRepositoryService(scoped)


def _code(*, home, project_id):
    with read_transaction(db_uri=home.db_uri) as session:
        project, service = _project(session=session, project_id=project_id)
        return service.code_project_for(project)


@pytest.fixture
def folder(tmp_path):
    parent = tmp_path / "checkouts"
    parent.mkdir()
    for name in ("a", "b", "c", "local"):
        repo = parent / name
        repo.mkdir()
        git(repo, "init", "-q", "-b", "release")
        if name != "local":
            git(repo, "commit", "--allow-empty", "-qm", "base")
            git(repo, "remote", "add", "origin", f"https://example.org/team/{name}.git")
            git(repo, "update-ref", "refs/remotes/origin/release", "HEAD")
            git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/release")
            git(repo, "checkout", "-qb", "feature")
            git(repo, "commit", "--allow-empty", "-qm", "local change")
    (parent / "empty").mkdir()
    return parent


@pytest.fixture
def paths(factory_work_item_project):
    return (REPOSITORY_IMPORT_PREVIEW_PATH.format(project_id=factory_work_item_project),
            REPOSITORY_IMPORT_ADD_PATH.format(project_id=factory_work_item_project))


async def _preview(*, client, path, folder):
    answer = await client.post(path, headers=START, json={"folder": str(folder)})
    assert answer.status_code == 200, answer.text
    return answer.json()


async def test_select_repeat_and_launch_from_the_existing_checkout(api, paths, folder, factory_home, factory_work_item_project):
    preview_path, add_path = paths
    project_id = factory_work_item_project
    before = _code(home=factory_home, project_id=project_id)
    async with api as client:
        preview = await _preview(client=client, path=preview_path, folder=folder)
        assert preview["rows"] == [
            RepositoryImportRow(name=n, remote=f"https://example.org/team/{n}.git", default_branch="release",
                                status="available").model_dump() for n in ("a", "b", "c")
        ] + [
            {"name": "empty", "remote": None, "default_branch": None, "status": "not_checkout"},
            {"name": "local", "remote": None, "default_branch": None, "status": "no_remote"},
        ]
        select = dict(folder=str(folder), names=["a", "b"], preview_revision=preview["preview_revision"],
                      expected_settings_revision=before.settings_revision)
        first, retry = await asyncio.gather(*(client.post(add_path, headers=START, json=select) for _ in range(2)))
        assert first.status_code == retry.status_code == 200, (first.text, retry.text)
        assert first.json() == retry.json()
        saved = first.json()
        assert [(r["name"], r["local_path"], r["default_branch"], r["checkout_strategy"], r["commands"])
                for r in saved["resources"]] == [(n, str(folder / n), "release", "worktree", []) for n in ("a", "b")]
        again = await _preview(client=client, path=preview_path, folder=folder)
        assert [r["status"] for r in again["rows"]] == ["added", "added", "available", "not_checkout", "no_remote"]
        third = await client.post(add_path, headers=START, json={
            **select, "names": ["c"], "expected_settings_revision": saved["settings_revision"],
            "preview_revision": again["preview_revision"],
        })
        assert third.status_code == 200, third.text
        assert [r["name"] for r in third.json()["resources"]] == ["a", "b", "c"]
        stale_replay = await client.post(add_path, headers=START, json=select)
        assert (stale_replay.status_code, stale_replay.json()["detail"]["code"]) == (409, "stale_settings")

    item = create_work_item(
        db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=project_id,
        item=WorkItemCreate(title="Read the checkout", repositories=[RepositorySelection(resource_id=saved["resources"][1]["id"])]),
    )
    prepared = prepare_worktrees(
        db_uri=factory_home.db_uri, owner_user_id=OWNER, session_id="import-session", work_item_id=item.id,
        flow_agent="start_work", environment={"PATH": os.environ["PATH"]},
    )
    [worktree] = prepared.worktrees
    path = Path(worktree.path)
    assert path != folder / "b"
    assert worktree.commit == git(folder / "b", "rev-parse", "release") != git(folder / "b", "rev-parse", "HEAD")
    assert f"worktree {path}" in git(folder / "b", "worktree", "list", "--porcelain").splitlines()


@pytest.mark.parametrize("problem", ["changed_branch", "changed_remote", "invalid_name", "ineligible", "capacity", "stale_settings"])
async def test_refusals_leave_the_whole_project_as_it_was(api, paths, folder, factory_home, factory_work_item_project,
                                                          problem):
    project_id = factory_work_item_project
    preview_path, add_path = paths
    if problem == "capacity":
        with write_transaction(db_uri=factory_home.db_uri) as session:
            project, service = _project(session=session, project_id=project_id)
            service.stage_added_resources(project=project, resources=[
                RepositoryResource(id=f"existing-{i}", name=f"existing-{i}", source_url=f"https://example.org/team/old-{i}")
                for i in range(MAX_PROJECT_RESOURCES - 1)
            ])
    before = _code(home=factory_home, project_id=project_id)
    async with api as client:
        preview = await _preview(client=client, path=preview_path, folder=folder)
        names = ["a", "b"]
        if problem == "changed_branch":
            git(folder / "a", "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")
        if problem == "changed_remote":
            git(folder / "a", "remote", "set-url", "origin", "https://example.org/team/changed")
        if problem == "invalid_name":
            names[1] = "../other"
        if problem == "ineligible":
            names[1] = "local"
        if problem == "stale_settings":
            with write_transaction(db_uri=factory_home.db_uri) as session:
                project, _ = _project(session=session, project_id=project_id)
                project.display_name = "Changed by another window"
                session.add(project)
        answer = await client.post(add_path, headers=START, json=dict(folder=str(folder), names=names,
            expected_settings_revision=before.settings_revision, preview_revision=preview["preview_revision"]))
    code = problem if problem in ("capacity", "stale_settings") else "selection_changed"
    assert answer.status_code == (409 if code == "stale_settings" else 422), answer.text
    assert answer.json()["detail"] == {"code": code, "folder": str(folder)}
    assert answer.headers["X-MindsHub-Error-Code"] == code
    assert _code(home=factory_home, project_id=project_id).resources == before.resources


@pytest.mark.parametrize("action", ["preview", "add"])
async def test_preview_and_add_require_the_signed_in_window_and_refuse_the_data_folder(api, paths, factory_home, action):
    body = dict(folder=str(factory_home.home))
    if action == "add":
        body.update(names=["a"], expected_settings_revision="f"*64, preview_revision="0"*64)
    path = paths[0] if action == "preview" else paths[1]
    async with api as client:
        no_proof = await client.post(path, json=body, headers={**BEARER, FACTORY_SIGNED_IN_HEADER: "1"})
        assert (no_proof.status_code, no_proof.json()["detail"]) == (403, "window_proof_required")
        signed_out = await client.post(path, json=body, headers=WINDOW)
        assert (signed_out.status_code, signed_out.json()["detail"]) == (401, "signed_in_account_required")
        refused = await client.post(path, json=body, headers=START)
    assert refused.status_code == 422
    assert refused.json()["detail"] == {"code": "inside_private_storage", "folder": str(factory_home.home)}


async def test_registered_checkout_and_remote_keep_their_added_badge_without_git_defaults(
    api, paths, folder, factory_home, factory_work_item_project, add_work_item_project_resources,
):
    # A remote-only row entered in SSH form and a row for the local checkout added by this picker.
    add_work_item_project_resources(RepositoryResource(
        id="existing-b", name="remote B", source_url="git@example.org:team/b", default_branch="release",
    ))
    before = _code(home=factory_home, project_id=factory_work_item_project)
    preview_path, add_path = paths
    async with api as client:
        preview = await _preview(client=client, path=preview_path, folder=folder)
        answer = await client.post(add_path, headers=START, json={
            "folder": str(folder), "names": ["a"], "expected_settings_revision": before.settings_revision,
            "preview_revision": preview["preview_revision"],
        })
        assert answer.status_code == 200, answer.text
        git(folder / "a", "remote", "remove", "origin")
        git(folder / "b", "symbolic-ref", "--delete", "refs/remotes/origin/HEAD")
        again = await _preview(client=client, path=preview_path, folder=folder)
        assert [row["status"] for row in again["rows"][:3]] == ["added", "added", "available"]


async def test_one_add_registers_forty_clones_and_a_work_item_can_select_the_last(
    tmp_path, api, paths, factory_home, factory_work_item_project,
):
    seed = tmp_path / "seed"
    seed.mkdir()
    git(seed, "init", "-q", "-b", "release")
    git(seed, "commit", "--allow-empty", "-qm", "seed")
    parent = tmp_path / "checkouts"
    parent.mkdir()
    names = [f"repo-{number:02d}" for number in range(1, 41)]
    for name in names:
        git(parent, "clone", "-q", "--local", str(seed), name)
        git(parent / name, "remote", "set-url", "origin", f"https://example.org/team/{name}.git")

    project_id = factory_work_item_project
    preview_path, add_path = paths
    before = _code(home=factory_home, project_id=project_id)
    async with api as client:
        preview = await _preview(client=client, path=preview_path, folder=parent)
        assert [row["name"] for row in preview["rows"] if row["status"] == "available"] == names
        answer = await client.post(add_path, headers=START, json={
            "folder": str(parent), "names": names, "preview_revision": preview["preview_revision"],
            "expected_settings_revision": before.settings_revision,
        })
        assert answer.status_code == 200, answer.text

    saved = _code(home=factory_home, project_id=project_id).resources
    assert [(row.name, row.local_path) for row in saved] == [(name, str(parent / name)) for name in names]
    item = create_work_item(
        db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=project_id,
        item=WorkItemCreate(title="Use the last checkout", repositories=[RepositorySelection(resource_id=saved[-1].id)]),
    )
    [selected] = item.repositories
    assert (selected.resource_id, selected.repo, selected.base_branch) == (saved[-1].id, "team/repo-40", "release")
