"""Factory stores a worktree location on this computer and keeps each Project's choice separate."""

import json
import os
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from cowork import app_secret
from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.models import FactoryProjectLibraryFolder
from cowork.factory.worktree_folder_settings import effective_root
from cowork.factory.worktree_roots import legacy_root
from cowork.factory.worktrees import WorktreeRefused
from cowork.factory.write_path import write_transaction
from cowork.server import create_app
from tests._launch_handoff import PROOF, TOKEN

DEFAULT = "/api/v1/factory/worktrees-folder"
WINDOW = {app_secret.WINDOW_PROOF_HEADER: PROOF}


def project_url(project: str) -> str:
    return f"/api/v1/factory/projects/{project}/worktrees-folder"


@pytest.fixture
def client(factory_home, factory_work_item_project, monkeypatch, handoff_held):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "one")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    monkeypatch.setattr(db_session.settings.database, "uri", factory_home.db_uri)
    api = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    api.headers["Authorization"] = f"Bearer {TOKEN}"
    try:
        yield api
    finally:
        api.close()


def write(client, url, folder):
    return client.put(url, json={"folder": str(folder) if folder is not None else None}, headers=WINDOW)


def test_precedence_persistence_and_reset(client, factory_home, factory_work_item_project, add_factory_project, tmp_path):
    project = factory_work_item_project
    second = add_factory_project(name="second")
    shared, own = tmp_path / "shared", tmp_path / "own"
    shared.mkdir()
    own.mkdir()
    def root(project_id, owner="one"):
        return effective_root(db_uri=factory_home.db_uri, owner=owner, project_id=project_id)
    assert root(project) == legacy_root()
    assert client.get(project_url(project)).json() == {"folder": None, "default_folder": None}
    assert write(client, DEFAULT, shared).json() == {"folder": str(shared), "default_folder": str(shared)}
    assert write(client, project_url(project), own).json() == {"folder": str(own), "default_folder": str(shared)}
    assert root(project) == own / "_cowork-factory"
    assert root(second) == shared / "_cowork-factory"
    assert root(project, "another") == legacy_root()
    assert client.get(project_url(second)).json() == {"folder": None, "default_folder": str(shared)}
    assert write(client, project_url(project), None).json() == {"folder": None, "default_folder": str(shared)}
    assert root(project) == shared / "_cowork-factory"
    assert write(client, DEFAULT, None).json() == {"folder": None, "default_folder": None}
    assert root(project) == legacy_root()
    assert write(client, project_url(str(uuid4())), shared).status_code == 404


@pytest.mark.parametrize("per_project", [False, True])
def test_refused_pick_and_missing_root(client, factory_home, factory_work_item_project, tmp_path, per_project):
    project = factory_work_item_project
    url = project_url(project) if per_project else DEFAULT
    folder = tmp_path / "chosen"
    folder.mkdir()
    assert write(client, url, folder).status_code == 200
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / ".git").mkdir()
    refused_picks = [
        (factory_home.home, "worktrees_folder_private"),
        (checkout, "worktrees_folder_git"),
        (tmp_path / "missing", "worktrees_folder_unwritable"),
    ]
    readonly = tmp_path / "read-only"
    readonly.mkdir(mode=0o555)
    if not os.access(readonly, os.W_OK):
        refused_picks.append((readonly, "worktrees_folder_unwritable"))
    for picked, reason in refused_picks:
        refused = write(client, url, picked)
        assert refused.status_code == 422
        assert refused.json()["detail"]["code"] == reason
        assert client.get(url).json()["folder"] == str(folder)
    folder.rmdir()
    with pytest.raises(WorktreeRefused) as failure:
        effective_root(db_uri=factory_home.db_uri, owner="one", project_id=project)
    assert failure.value.code == (
        "worktrees_folder_project_unavailable" if per_project else "worktrees_folder_default_unavailable"
    )
    assert not legacy_root().exists()


@pytest.mark.parametrize(("named", "status"), [(False, 200), (True, 422)], ids=["unset", "named"])
def test_a_pick_in_the_shared_home_desktop_main_names_is_refused_as_private(
    client, factory_work_item_project, tmp_path, monkeypatch, named, status,
):
    """Desktop main runs a second account's sidecar on ``accounts/<id>`` in its shared home and names the
    shared home in COWORK_SHARED_HOME. The shared home holds the first account's original worktrees root.
    Every build's home is refused by its name. A home a developer put elsewhere is refused through the
    variable alone."""
    shared = tmp_path / "qa-home"
    picked = shared / "factory"
    picked.mkdir(parents=True)
    if named:
        monkeypatch.setenv("COWORK_SHARED_HOME", str(shared))
    else:
        monkeypatch.delenv("COWORK_SHARED_HOME", raising=False)

    for url in [DEFAULT, project_url(factory_work_item_project)]:
        response = write(client, url, picked)
        assert response.status_code == status
        if named:
            assert response.json()["detail"]["code"] == "worktrees_folder_private"
            assert client.get(url).json()["folder"] is None


def test_each_write_needs_window_proof(client, factory_work_item_project, tmp_path):
    for url in [DEFAULT, project_url(factory_work_item_project)]:
        response = client.put(url, json={"folder": str(tmp_path)})
        assert (response.status_code, response.headers["X-Cowork-Reason"]) == (403, "window_proof_required")
        assert client.get(url).json()["folder"] is None


def test_generic_settings_cannot_change_the_default(client, factory_home, tmp_path):
    assert write(client, DEFAULT, tmp_path).status_code == 200
    [(key,)] = factory_home.rows(sql="SELECT key FROM settings WHERE value = ?", parameters=(str(tmp_path),))
    endpoint = "/api/v1/settings"
    assert client.put(f"{endpoint}/{key}", json={"value": "/invalid"}, headers=WINDOW).status_code == 400
    assert client.put(f"{endpoint}/", json={"values": {key: "/invalid"}}, headers=WINDOW).status_code == 400
    assert client.delete(f"{endpoint}/{key}", headers=WINDOW).status_code == 400
    assert client.get(DEFAULT).json()["folder"] == str(tmp_path)


def test_saved_extra_folder_cannot_cover_worktrees(client, factory_home, tmp_path):
    chosen = tmp_path / "chosen"
    chosen.mkdir()
    sibling = chosen / "notes"
    sibling.mkdir()
    # This companion Factory revision can land before or after the worktree settings.
    with factory_home.connect() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS factory_project_extra_folders "
                     "(project_id CHAR(32) PRIMARY KEY, folders JSON NOT NULL, updated_at DATETIME NOT NULL)")
        conn.execute("INSERT INTO factory_project_extra_folders VALUES (?, ?, CURRENT_TIMESTAMP)",
                     (uuid4().hex, json.dumps([str(sibling)])))
    assert write(client, DEFAULT, chosen).status_code == 200
    for extra in (chosen, chosen / "_cowork-factory" / "nested"):
        with factory_home.connect() as conn:
            conn.execute("UPDATE factory_project_extra_folders SET folders = ?", (json.dumps([str(extra)]),))
        refusal = write(client, DEFAULT, chosen)
        assert refusal.status_code == 422
        assert refusal.json()["detail"]["code"] == "worktrees_folder_overlap"
        with pytest.raises(WorktreeRefused, match="worktrees_folder_default_unavailable"):
            effective_root(db_uri=factory_home.db_uri, owner="one", project_id=None)


@pytest.mark.parametrize("per_project", [False, True])
def test_a_projects_library_folder_cannot_cover_worktrees(
    client, factory_home, factory_work_item_project, tmp_path, per_project,
):
    """A Project's own Library folder is listed and watched at any depth, so a pick whose worktrees
    would equal, sit inside or hold one is refused with ``worktrees_folder_library``, and the setting
    stays as it was. A saved folder whose worktrees came to overlap one is refused at a launch with
    the setting's own ``unavailable`` code."""
    project = factory_work_item_project
    url = project_url(project) if per_project else DEFAULT
    chosen, picked = tmp_path / "chosen", tmp_path / "picked"
    (chosen / "notes").mkdir(parents=True)
    picked.mkdir()
    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.add(FactoryProjectLibraryFolder(
            project_id=UUID(project), owner_user_id="one", folder=str(chosen / "notes"), saved_at=datetime.now(UTC),
        ))

    def move_library_folder(folder):
        with factory_home.connect() as conn:
            conn.execute("UPDATE factory_project_library_folders SET folder = ?", (str(folder),))

    # A Library folder beside the worktrees leaves the pick as it is.
    assert write(client, url, chosen).status_code == 200
    for library in (picked, picked / "_cowork-factory", picked / "_cowork-factory" / "nested"):
        move_library_folder(library)
        refusal = write(client, url, picked)
        assert (refusal.status_code, refusal.json()["detail"]) == (422, {
            "code": "worktrees_folder_library",
            "message": "Choose a worktrees folder outside each Project’s Library folder.",
        })
        assert client.get(url).json()["folder"] == str(chosen)
    for library in (chosen, chosen / "_cowork-factory" / "nested"):
        move_library_folder(library)
        with pytest.raises(WorktreeRefused) as failure:
            effective_root(db_uri=factory_home.db_uri, owner="one", project_id=project)
        assert failure.value.code == (
            "worktrees_folder_project_unavailable" if per_project else "worktrees_folder_default_unavailable"
        )
