"""The Repositories card's preview and atomic Add against real Git checkouts and the signed-in sidecar."""

import asyncio
import os
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from cowork.coding.project_models import MAX_PROJECT_RESOURCES, RepositoryResource
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER, ExtraFoldersWrite
from cowork.factory.project_extra_folders import save_extra_folders
from cowork.factory.repository_import_contract import (
    REPOSITORY_IMPORT_ADD_PATH, REPOSITORY_IMPORT_PREVIEW_PATH,
)
from cowork.factory.repository_import_grant import FOLDER_GRANT_HEADER, folder_grant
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


def _grant_headers(project_id, folder):
    grant = folder_grant(project_id=UUID(str(project_id)), folder=str(folder))
    assert grant is not None
    return {**START, FOLDER_GRANT_HEADER: grant}


async def _post(client, path, *, json):
    project_id = path.split("/")[-3]
    return await client.post(path, headers=_grant_headers(project_id, json["folder"]), json=json)


def _selection(preview, *names):
    revisions = {row["name"]: row["revision"] for row in preview["rows"]}
    return {
        "names": list(names), "preview_revision": preview["preview_revision"],
        "row_revisions": {name: revisions.get(name, "0" * 64) for name in names},
    }


async def _preview(*, client, path, folder):
    answer = await _post(client, path, json={"folder": str(folder)})
    assert answer.status_code == 200, answer.text
    return answer.json()


async def test_select_repeat_and_launch_from_the_existing_checkout(api, paths, folder, factory_home, factory_work_item_project):
    preview_path, add_path = paths
    project_id = factory_work_item_project
    before = _code(home=factory_home, project_id=project_id)
    async with api as client:
        preview = await _preview(client=client, path=preview_path, folder=folder)
        assert all(len(row["revision"]) == 64 for row in preview["rows"])
        assert [{key: value for key, value in row.items() if key != "revision"} for row in preview["rows"]] == [
            dict(name=n, remote=f"https://example.org/team/{n}.git", default_branch="release",
                 status="available") for n in ("a", "b", "c")
        ] + [
            {"name": "empty", "remote": None, "default_branch": None, "status": "not_checkout"},
            {"name": "local", "remote": None, "default_branch": None, "status": "no_remote"},
        ]
        select = dict(folder=str(folder), **_selection(preview, "a", "b"),
                      expected_settings_revision=before.settings_revision)
        first, retry = await asyncio.gather(*(_post(client, add_path, json=select) for _ in range(2)))
        assert first.status_code == retry.status_code == 200, (first.text, retry.text)
        assert first.json() == retry.json()
        saved = first.json()
        assert [(r["name"], r["local_path"], r["default_branch"], r["checkout_strategy"], r["commands"])
                for r in saved["resources"]] == [(n, str(folder / n), "release", "worktree", []) for n in ("a", "b")]
        again = await _preview(client=client, path=preview_path, folder=folder)
        assert [r["status"] for r in again["rows"]] == ["added", "added", "available", "not_checkout", "no_remote"]
        third = await _post(client, add_path, json={
            **select, **_selection(again, "c"), "expected_settings_revision": saved["settings_revision"],
        })
        assert third.status_code == 200, third.text
        assert [r["name"] for r in third.json()["resources"]] == ["a", "b", "c"]
        stale_replay = await _post(client, add_path, json=select)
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


@pytest.mark.parametrize("problem", ["changed_branch", "changed_remote", "changed_checkout", "invalid_name", "ineligible", "capacity", "stale_settings"])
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
        if problem == "changed_checkout":
            old = folder / "original-a"
            (folder / "a").rename(old)
            git(folder, "clone", "-q", str(old), "a")
            git(folder / "a", "remote", "set-url", "origin", "https://example.org/team/a.git")
            git(folder / "a", "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/release")
        if problem == "invalid_name":
            names[1] = "../other"
        if problem == "ineligible":
            names[1] = "local"
        if problem == "stale_settings":
            with write_transaction(db_uri=factory_home.db_uri) as session:
                project, _ = _project(session=session, project_id=project_id)
                project.display_name = "Changed by another window"
                session.add(project)
        answer = await _post(client, add_path, json=dict(folder=str(folder), **_selection(preview, *names),
            expected_settings_revision=before.settings_revision))
    code = problem if problem in ("capacity", "stale_settings") else "selection_changed"
    assert answer.status_code == (409 if code == "stale_settings" else 422), answer.text
    assert answer.json()["detail"] == {"code": code, "folder": str(folder)}
    assert answer.headers["X-MindsHub-Error-Code"] == code
    assert _code(home=factory_home, project_id=project_id).resources == before.resources


@pytest.mark.parametrize("action", ["preview", "add"])
async def test_preview_and_add_require_the_signed_in_window_and_refuse_the_data_folder(api, paths, factory_home, action):
    body = dict(folder=str(factory_home.home))
    if action == "add":
        body.update(names=["a"], row_revisions={"a": "0"*64}, expected_settings_revision="f"*64, preview_revision="0"*64)
    path = paths[0] if action == "preview" else paths[1]
    async with api as client:
        no_proof = await client.post(path, json=body, headers={**BEARER, FACTORY_SIGNED_IN_HEADER: "1"})
        assert (no_proof.status_code, no_proof.json()["detail"]) == (403, "window_proof_required")
        signed_out = await client.post(path, json=body, headers=WINDOW)
        assert (signed_out.status_code, signed_out.json()["detail"]) == (401, "signed_in_account_required")
        refused = await _post(client, path, json=body)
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
        answer = await _post(client, add_path, json={
            "folder": str(folder), **_selection(preview, "a"), "expected_settings_revision": before.settings_revision,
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
        answer = await _post(client, add_path, json={
            "folder": str(parent), **_selection(preview, *names),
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


@pytest.mark.parametrize("action", ["preview", "add"])
async def test_import_requires_the_native_pick_for_this_project_and_folder(api, paths, folder, factory_work_item_project, action):
    body = {"folder": str(folder)}
    if action == "add":
        body.update(names=["a"], row_revisions={"a": "0" * 64}, expected_settings_revision="0" * 64, preview_revision="0" * 64)
    path = paths[0] if action == "preview" else paths[1]
    async with api as client:
        for headers in (START, _grant_headers(uuid4(), folder), _grant_headers(factory_work_item_project, folder / "a")):
            response = await client.post(path, headers=headers, json=body)
            assert response.status_code == 403, response.text


@pytest.mark.parametrize("pick", ["a", "b"])
async def test_two_clones_offer_either_checkout_and_never_silently_drop_one(
    api, paths, folder, factory_home, factory_work_item_project, pick,
):
    git(folder / "b", "remote", "set-url", "origin", "git@example.org:team/a")
    before = _code(home=factory_home, project_id=factory_work_item_project)
    async with api as client:
        preview = await _preview(client=client, path=paths[0], folder=folder)
        assert [row["status"] for row in preview["rows"][:2]] == ["available", "available"]
        body = {"folder": str(folder), "expected_settings_revision": before.settings_revision}
        rejected = await _post(client, paths[1], json={**body, **_selection(preview, "a", "b")})
        assert rejected.status_code == 422
        assert rejected.json()["detail"]["code"] == "duplicate_checkout"
        assert _code(home=factory_home, project_id=factory_work_item_project).resources == []
        for _ in range(2):
            added = await _post(client, paths[1], json={**body, **_selection(preview, pick)})
            assert added.status_code == 200, added.text
            assert [row["local_path"] for row in added.json()["resources"]] == [str(folder / pick)]
        again = await _preview(client=client, path=paths[0], folder=folder)
        assert {r["name"]: r["status"] for r in again["rows"][:2]} == {
            n: "added" if n == pick else "other_checkout" for n in ("a", "b")
        }


@pytest.mark.parametrize("other_project", [False, True])
async def test_import_preserves_a_saved_extra_folder_and_refuses_the_whole_selection(
    api, paths, folder, factory_home, factory_work_item_project, add_factory_project, other_project,
):
    project_id = factory_work_item_project
    owner = add_factory_project(name="another") if other_project else project_id
    before = _code(home=factory_home, project_id=project_id)
    async with api as client:
        preview = await _preview(client=client, path=paths[0], folder=folder)
        # A grant made while the picker is open must be respected as well.
        saved = save_extra_folders(db_uri=factory_home.db_uri, project_id=UUID(owner), write=ExtraFoldersWrite(folders=[str(folder / "b")]))
        added = await _post(client, paths[1], json={
            "folder": str(folder), **_selection(preview, "a", "b"), "expected_settings_revision": before.settings_revision,
        })
        assert added.status_code == 422
        assert added.json()["detail"] == {"code": "extra_folder_overlap", "folder": saved.folders[0]}
    assert _code(home=factory_home, project_id=project_id).resources == []


async def test_only_selected_checkout_is_rescanned_after_the_folder_changes(
    api, paths, folder, factory_home, factory_work_item_project, monkeypatch,
):
    from cowork.factory import repository_import_discovery as discovery

    before = _code(home=factory_home, project_id=factory_work_item_project)
    async with api as client:
        preview = await _preview(client=client, path=paths[0], folder=folder)
        (folder / "build").mkdir()
        (folder / "a").rename(folder / "renamed-a")
        scanned = []
        inspect_child = discovery._scan_child

        def inspect(parent, name, computer_id, worktree_roots):
            scanned.append(name)
            return inspect_child(parent, name, computer_id, worktree_roots)

        monkeypatch.setattr(discovery, "_scan_child", inspect)
        added = await _post(client, paths[1], json={
            "folder": str(folder), **_selection(preview, "b"), "expected_settings_revision": before.settings_revision,
        })
        assert added.status_code == 200, added.text
        assert scanned == ["b"]
        assert [r["name"] for r in added.json()["resources"]] == ["b"]


async def test_a_bare_backed_linked_checkout_imports_and_launches(
    api, paths, folder, tmp_path, factory_home, factory_work_item_project,
):
    bare = tmp_path / "team.git"
    git(tmp_path, "clone", "--bare", str(folder / "a"), str(bare))
    git(bare, "remote", "set-url", "origin", "https://example.org/team/bare.git")
    git(bare, "update-ref", "refs/remotes/origin/release", "release")
    git(bare, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/release")
    git(bare, "worktree", "add", "--detach", str(folder / "linked"), "release")
    before = _code(home=factory_home, project_id=factory_work_item_project)
    async with api as client:
        preview = await _preview(client=client, path=paths[0], folder=folder)
        added = await _post(client, paths[1], json={
            "folder": str(folder), **_selection(preview, "linked"), "expected_settings_revision": before.settings_revision,
        })
        assert added.status_code == 200, added.text
    [row] = added.json()["resources"]
    assert row["local_path"] == str(folder / "linked")
    item = create_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=factory_work_item_project,
                            item=WorkItemCreate(title="Read bare-backed checkout", repositories=[RepositorySelection(resource_id=row["id"])]))
    prepared = prepare_worktrees(db_uri=factory_home.db_uri, owner_user_id=OWNER, session_id="bare-linked", work_item_id=item.id,
                                 flow_agent="start_work", environment={"PATH": os.environ["PATH"]})
    assert [entry.commit for entry in prepared.worktrees] == [git(bare, "rev-parse", "release")]


@pytest.mark.parametrize("new_root_unresolvable", [False, True])
def test_extra_folder_save_detects_an_import_that_commits_after_its_initial_checks(
    folder, factory_home, factory_work_item_project, monkeypatch, new_root_unresolvable,
):
    from cowork.factory import project_extra_folders
    from cowork.factory.repository_import import add_repositories, preview_repositories
    from cowork.factory.repository_import_contract import RepositoryImportSelection

    project_id = UUID(factory_work_item_project)
    before = _code(home=factory_home, project_id=factory_work_item_project)
    preview = preview_repositories(db_uri=factory_home.db_uri, project_id=project_id, folder=str(folder))
    body = RepositoryImportSelection(
        folder=str(folder), **_selection(preview.model_dump(), "a"), expected_settings_revision=before.settings_revision,
    )
    check = project_extra_folders._checked

    def check_then_import(**kwargs):
        checked = check(**kwargs)
        add_repositories(db_uri=factory_home.db_uri, project_id=project_id, body=body)
        if new_root_unresolvable:
            resolve = Path.resolve

            def resolve_except_checkout(path, *args, **kwargs):
                if path == folder / "a":
                    raise OSError("volume unavailable")
                return resolve(path, *args, **kwargs)

            monkeypatch.setattr(Path, "resolve", resolve_except_checkout)
        return checked

    monkeypatch.setattr(project_extra_folders, "_checked", check_then_import)
    with pytest.raises(project_extra_folders.ExtraFolderRefused, match="overlaps_project_folder"):
        save_extra_folders(db_uri=factory_home.db_uri, project_id=project_id, write=ExtraFoldersWrite(folders=[str(folder)]))
    assert project_extra_folders.get_extra_folders(db_uri=factory_home.db_uri, project_id=project_id).folders == []
    assert len(_code(home=factory_home, project_id=factory_work_item_project).resources) == 1
