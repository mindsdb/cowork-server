"""The Projects and Code HTTP entry points use one desktop catalogue."""

import json
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from cowork.coding.project_import import import_code_projects
from cowork.coding.service import close_cached_coding_service, get_coding_service
from cowork.server import create_app


@pytest.fixture
def desktop(desktop_project_catalogue):
    get_coding_service.cache_clear()
    app = create_app()
    client = TestClient(app, base_url="http://127.0.0.1:26866", client=("127.0.0.1", 54321))
    try:
        yield client
    finally:
        client.close()
        close_cached_coding_service()
        get_coding_service.cache_clear()


def remote(identifier="source"):
    return {"kind": "repository", "id": identifier, "name": identifier,
            "source_url": "https://github.com/example/source"}


def test_create_with_checkout_uses_the_same_loopback_guard_as_choosing_a_folder(desktop, tmp_path):
    url = "/api/v1/projects/"
    body = {"name": "checkout", "repositories": [{**remote(), "local_path": str(tmp_path / "checkout")}]}
    client = TestClient(create_app(), base_url="http://127.0.0.1:26866", client=("192.0.2.10", 54321))
    try:
        denied = client.post(url, json=body)
        assert denied.status_code == 403, denied.text
        assert client.get("/api/v1/coding/projects").status_code == 403
        assert all(p["name"] != "checkout" for p in desktop.get(url).json())
        accepted = desktop.post(url, json=body)
        assert accepted.status_code == 201, accepted.text
    finally:
        client.close()


def test_creation_from_projects_is_atomic_and_visible_in_code(desktop):
    project_url = "/api/v1/projects/"
    invalid = desktop.post(project_url, json={"name": "alpha", "repositories": [remote(), remote()]})
    assert invalid.status_code in {400, 422}, invalid.text
    assert all(row["name"] != "alpha" for row in desktop.get(project_url).json())

    result = desktop.post(project_url, json={"name": "alpha", "repositories": [remote()]})
    assert result.status_code == 201, result.text
    identifier = result.json()["id"]
    page = desktop.get("/api/v1/coding/projects").json()
    assert page["unified_projects"] is True
    assert {item["id"] for item in page["items"]} == {row["id"] for row in desktop.get(project_url).json()}
    assert desktop.get(f"/api/v1/coding/projects/{identifier}").json()["resources"][0]["id"] == "source"
    assert desktop.delete(f"/api/v1/coding/projects/{identifier}").status_code == 204
    assert desktop.get(f"/api/v1/coding/projects/{identifier}").json()["resources"] == []
    assert any(row["id"] == identifier for row in desktop.get(project_url).json())


def test_uuid_alias_names_the_chosen_folder_project_in_both_apis(desktop_project_catalogue, tmp_path):
    # Seed the two old catalogues before starting the new server.
    chosen = tmp_path / "work"
    chosen.mkdir()
    app = create_app()
    args = dict(base_url="http://127.0.0.1:26866", client=("127.0.0.1", 54321))
    setup = TestClient(app, **args)
    original = setup.post("/api/v1/projects/", json={"name": "alpha", "path": str(chosen)})
    assert original.status_code == 201, original.text
    identifier = original.json()["id"]
    old = str(uuid4())
    catalogue = tmp_path / "coding" / "projects"
    catalogue.mkdir(parents=True, exist_ok=True)
    resource = {**remote(), "local_path": str(chosen)}
    (catalogue / f"{old}.json").write_text(json.dumps({"schema_version": 2, "id": old,
        "name": "alpha-code", "resources": [resource]}))
    get_coding_service.cache_clear()
    try:
        assert import_code_projects() == 1
        assert setup.get(f"/api/v1/coding/projects/legacy/{old}").json() == {"id": identifier}
        assert setup.get(f"/api/v1/coding/projects/{old}").json()["id"] == identifier
        renamed = setup.patch(f"/api/v1/projects/{old}", json={"name": "New label"})
        assert renamed.status_code == 200, renamed.text
        assert renamed.json()["id"] == identifier
        assert renamed.json()["path"] == str(chosen)
        assert setup.get(f"/api/v1/coding/projects/{old}").json()["name"] == "New label"
        assert setup.post("/api/v1/coding/projects/import-notice/consume").json() == {"count": 1}
        assert setup.post("/api/v1/coding/projects/import-notice/consume").json() == {"count": 0}
    finally:
        setup.close()
        close_cached_coding_service()
        get_coding_service.cache_clear()


def test_unrelated_project_cannot_remove_the_imported_playbook_cache(desktop, tmp_path):
    chat = desktop.post("/api/v1/projects/", json={"name": "chat"}).json()
    old_id = chat["id"]
    coding = tmp_path / "coding"
    cache = coding / "playbooks" / old_id
    cache.mkdir(parents=True)
    guidance = cache / "AGENTS.md"
    guidance.write_text("Run the repository tests before submitting a change.\n")
    catalogue = coding / "projects"
    catalogue.mkdir(parents=True)
    (catalogue / f"{old_id}.json").write_text(json.dumps({
        "schema_version": 2, "id": old_id, "name": "different code project",
        "resources": [remote()],
        "playbook": {"repository": "https://github.com/example/playbook", "cache_path": str(cache)},
    }))

    assert import_code_projects() == 1
    root = "/api/v1/coding/projects"
    imported = desktop.get(f"{root}/legacy/{old_id}").json()["id"]
    assert imported != old_id
    status = desktop.get(f"{root}/{imported}/playbook")
    assert status.status_code == 200, status.text
    assert [item["path"] for item in status.json()["items"]] == ["AGENTS.md"]
    assert desktop.delete(f"{root}/{old_id}").status_code == 204
    assert guidance.is_file()
    assert desktop.delete(f"{root}/{imported}/playbook").status_code == 204
    assert not cache.exists()
