"""Real Git worktrees remain attached to their creation root when either folder setting changes."""

import os
import threading
from pathlib import Path
from uuid import UUID

import pytest

from cowork.coding.contracts import TaskWorkspace, WorkspaceKind
from cowork.coding.project_models import RepositoryResource
from cowork.factory.worktree_folder_settings import save_setting
from cowork.factory.worktrees import managed_engine_workspace_paths
from tests.factory import test_start_box, test_worktrees
from tests.factory.test_branch_worktrees import ROUTE
from tests.factory.test_handoff_answers import (
    _branch_start,
    _gate,
    _only_card,
    _start_item,
)
from tests.factory.test_launch_go import WINDOW
from tests.factory.test_start_box import PICK
from tests.factory.test_worktrees import git, make_repository, worktree_list

reader_api = test_worktrees.api


_SIGHTINGS: list[str] = []
_WATCHED: list[Path] = []


def _note(line: str) -> None:
    import sys

    _SIGHTINGS.append(line)
    # The CI log shows this even when every test passes.
    print(f"diagnostic-git-watch {os.getpid()}: {line}", file=sys.__stderr__, flush=True)


def _watch_ancestors() -> None:
    """Diagnostic only: note each time a .git appears in a folder above this worker's temp root."""
    import time

    seen: set[Path] = set()
    while True:
        for folder in list(_WATCHED):
            entry = folder / ".git"
            present = os.path.lexists(entry)
            if present and entry not in seen:
                seen.add(entry)
                try:
                    inside = sorted(os.listdir(entry))[:30] if entry.is_dir() else entry.read_text()[:300]
                except OSError as exc:
                    inside = repr(exc)
                try:
                    beside = sorted(os.listdir(folder))[:60]
                except OSError as exc:
                    beside = repr(exc)
                config = ""
                try:
                    config = (entry / "config").read_text()[:400] if entry.is_dir() else ""
                except OSError:
                    pass
                _note(f"{time.time():.3f} {entry} inside={inside} config={config!r} beside={beside}")
            elif not present and entry in seen:
                seen.discard(entry)
                _note(f"{time.time():.3f} {entry} gone")
        time.sleep(0.005)


@pytest.fixture(autouse=True)
def _report_git_above_the_temp_root(tmp_path):
    """Diagnostic only: pytest shows this output when a test fails."""
    if not _WATCHED:
        _WATCHED.extend(tmp_path.parents)
        threading.Thread(target=_watch_ancestors, name="diagnostic-git-watch", daemon=True).start()
    print(f"[setup] watching {[str(p) for p in _WATCHED]}; sightings so far: {_SIGHTINGS}")
    yield
    print(f"[teardown] sightings: {_SIGHTINGS}")
writer_api = test_start_box.api
body = test_start_box.body


def workspace(entry):
    path = entry["path"]
    return TaskWorkspace(
        folder_id=entry["resource_id"] or "folder", folder_name=Path(path).name, source_path=path,
        workspace_path=path, workspace_kind=WorkspaceKind.direct_folder, base_revision=entry["commit"],
    )


@pytest.mark.parametrize("setting", ["default", "project"])
@pytest.mark.parametrize("kind", ["detached", "coordinator", "private"])
def test_a_folder_change_preserves_restore_grants_and_release(reader_api, tmp_path, setting, kind):
    api = reader_api
    source = api.repository("alpha")
    own = tmp_path / "worktrees"
    own.mkdir(mode=0o750)
    previous_mode = own.stat().st_mode
    personal = own / "my-checkout"
    git(source, "worktree", "add", "-b", "my-branch", str(personal))
    (personal / "notes.txt").write_text("unfinished work\n")
    project = UUID(api.project_id) if setting == "project" else None
    save_setting(db_uri=api.db_uri, owner="owner", project=project, folder=str(own))
    if kind == "coordinator":
        api.launch_coordinator(session_id="session-1")
        prepared = api.prepare(None, flow_agent="coordinator")
    else:
        prepared = api.prepare(api.work_item(select_none=kind == "private"))
    assert prepared.status_code == 200, prepared.text
    [entry] = prepared.json()["worktrees"]
    path = Path(entry["path"])
    assert path.parent.parent == own / "_cowork-factory" / "workspaces"
    assert all(directory.stat().st_mode & 0o777 == 0o700 for directory in (path, *path.parents[:3]))
    assert own.stat().st_mode == previous_mode
    (path / "before-restart.txt").write_text("working copy\n")

    save_setting(db_uri=api.db_uri, owner="owner", project=project, folder=None)
    # A restart reopens the stored folder without losing an agent's edits.
    test_worktrees.worktrees_module._managers.clear()
    [restored] = api.restore().json()["worktrees"]
    assert restored["path"] == str(path)
    assert (path / "before-restart.txt").read_text() == "working copy\n"
    assert managed_engine_workspace_paths("session-1", [workspace(entry)], db_uri=api.db_uri) == (str(path),)
    assert managed_engine_workspace_paths("another-session", [workspace(entry)], db_uri=api.db_uri) == ()
    assert api.release().json()["removed"] == [entry["worktree_id"]]
    assert not path.exists()
    assert managed_engine_workspace_paths("session-1", [workspace(entry)], db_uri=api.db_uri) == ()
    recreated = api.restore()
    assert recreated.status_code == 200, recreated.text
    assert recreated.json()["worktrees"][0]["path"] == str(path)
    assert api.delete(entry["worktree_id"]).status_code == 200
    assert not path.exists()
    assert (personal / "notes.txt").read_text() == "unfinished work\n"
    assert any(row["worktree"] == str(personal) for row in worktree_list(source))


def test_pre_migration_row_keeps_the_original_root_after_a_pick(reader_api, factory_home, tmp_path):
    api = reader_api
    api.repository("alpha")
    item = api.work_item()
    [entry] = api.prepare(item).json()["worktrees"]
    connection = factory_home.connect()
    try:
        connection.execute("UPDATE factory_worktrees SET root_path = NULL")
        connection.commit()
    finally:
        connection.close()
    chosen = tmp_path / "new-folder"
    chosen.mkdir()
    save_setting(db_uri=api.db_uri, owner="owner", project=None, folder=str(chosen))
    assert api.delete(entry["worktree_id"]).json()["removed"]
    [restored] = api.restore().json()["worktrees"]
    assert restored["path"] == entry["path"]
    [fresh] = api.prepare(item, session_id="session-2").json()["worktrees"]
    assert Path(fresh["path"]).is_relative_to(chosen / "_cowork-factory")


@pytest.mark.parametrize("setting", ["default", "project"])
async def test_branch_retry_takeover_and_recreation_use_the_saved_root(
    writer_api, body, factory_home, factory_work_item_project, tmp_path, add_work_item_project_resources, setting,
):
    source = make_repository(tmp_path, "alpha")
    add_work_item_project_resources(RepositoryResource(
        id="alpha", name="alpha", source_url="https://github.com/example/alpha", local_path=str(source),
        default_branch="staging",
    ))
    chosen = tmp_path / "trees"
    chosen.mkdir()
    settings = "/api/v1/factory/" + (
        f"projects/{factory_work_item_project}/worktrees-folder" if setting == "project" else "worktrees-folder"
    )
    async with writer_api as client:
        assert (await client.put(settings, json={"folder": str(chosen)}, headers=WINDOW)).status_code == 200
        item, _ = await _start_item(client, body, "feature")
        ask = await _gate(client, item)
        card = _only_card(factory_home)
        assert (await _branch_start(client, card, pick=PICK, name="folder-test")).status_code == 200
        opening = {"ask_id": ask, "opened_seq": card.opened_seq, "work_item_id": item, "flow_agent": "build"}
        request = {**opening, "session_id": "first", "env": {}, "expected_holder_session_id": None}
        prepared = await client.post(ROUTE, json=request, headers=WINDOW)
        assert prepared.status_code == 200, prepared.text
        [entry] = prepared.json()["worktrees"]
        path = Path(entry["path"])
        assert path.is_relative_to(chosen / "_cowork-factory" / "workspaces")
        (path / "in-progress.txt").write_text("retain this file\n")

        assert (await client.put(settings, json={"folder": None}, headers=WINDOW)).status_code == 200
        assert managed_engine_workspace_paths("first", [workspace(entry)], db_uri=factory_home.db_uri) == (str(path),)
        preview = await client.post(f"{ROUTE}/preview", json=opening, headers=WINDOW)
        assert preview.status_code == 200, preview.text
        retry = await client.post(ROUTE, json=request, headers=WINDOW)
        [same] = retry.json()["worktrees"]
        assert same["path"] == str(path) and same["uncommitted"] == ["in-progress.txt"]
        assert (await client.post(f"{ROUTE}/release", json={"session_id": "first"}, headers=WINDOW)).status_code == 200
        assert managed_engine_workspace_paths("first", [workspace(entry)], db_uri=factory_home.db_uri) == ()
        # Once the holder releases it, the next preparation takes the same dirty branch folder.
        request["session_id"] = "second"
        takeover = await client.post(ROUTE, json=request, headers=WINDOW)
        assert takeover.status_code == 200, takeover.text
        assert takeover.json()["worktrees"][0]["path"] == str(path)
        assert (path / "in-progress.txt").read_text() == "retain this file\n"
        assert (await client.post(f"{ROUTE}/release", json={"session_id": "second"}, headers=WINDOW)).status_code == 200
        assert (await client.delete(f"{ROUTE}/{entry['worktree_id']}", headers=WINDOW)).status_code == 200
        assert not path.exists()
        recreated = await client.post(ROUTE, json=request, headers=WINDOW)
        assert recreated.status_code == 200, recreated.text
        assert recreated.json()["worktrees"][0]["path"] == str(path)
        assert any(row["worktree"] == str(path) for row in worktree_list(source))


@pytest.mark.parametrize("level", ["namespace", "workspaces", "session", "pending-removal"])
def test_release_and_restore_refuse_a_redirected_root_or_ancestor(reader_api, tmp_path, level):
    api = reader_api
    api.repository("alpha")
    selected = tmp_path / "selected"
    selected.mkdir()
    save_setting(db_uri=api.db_uri, owner="owner", project=None, folder=str(selected))
    prepared = api.prepare(api.work_item())
    assert prepared.status_code == 200, prepared.text
    [entry] = prepared.json()["worktrees"]
    root = selected / "_cowork-factory"
    original = {
        "namespace": root, "workspaces": root / "workspaces", "session": Path(entry["path"]).parent,
        "pending-removal": root / "pending-removal",
    }[level]
    alternate = tmp_path / "elsewhere"
    original.rename(alternate)
    original.symlink_to(alternate, target_is_directory=True)
    note = alternate / "my-work.txt"
    note.write_text("keep\n")
    before = sorted(alternate.iterdir())

    assert api.restore().status_code == 422
    assert api.delete(entry["worktree_id"]).status_code == 422
    assert api.release().status_code == 422
    assert sorted(alternate.iterdir()) == before
    assert note.read_text() == "keep\n"


def test_engine_grant_resolves_the_legacy_linked_home_only(reader_api, monkeypatch, tmp_path):
    api = reader_api
    api.repository("alpha")
    linked = tmp_path / "linked-home"
    linked.symlink_to(api.home)
    monkeypatch.setenv("COWORK_HOME", str(linked))
    [entry] = api.prepare(api.work_item()).json()["worktrees"]
    assert Path(entry["path"]).is_relative_to(linked)
    canonical = str(Path(entry["path"]).resolve())
    grant = workspace({**entry, "path": canonical})
    assert managed_engine_workspace_paths("session-1", [grant], db_uri=api.db_uri) == (canonical,)


@pytest.mark.parametrize("setting", ["default", "project"])
@pytest.mark.parametrize("level", ["workspaces", "session"])
def test_start_names_the_setting_with_an_invalid_internal_folder(reader_api, tmp_path, setting, level):
    api = reader_api
    api.repository("alpha")
    item = api.work_item()
    selected = tmp_path / "picked"
    selected.mkdir()
    save_setting(db_uri=api.db_uri, owner="owner", project=UUID(api.project_id) if setting == "project" else None,
                 folder=str(selected))
    workspace = selected / "_cowork-factory" / "workspaces"
    invalid = workspace if level == "workspaces" else workspace / "session-1"
    invalid.parent.mkdir(parents=True)
    invalid.write_text("keep")

    denied = api.prepare(item)

    assert (denied.status_code, denied.json()["error"]) == (422, f"worktrees_folder_{setting}_unavailable")
    assert invalid.read_text() == "keep"
    assert not (api.home / "factory" / "worktrees" / "workspaces" / "session-1").exists()
