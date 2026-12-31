"""Give back distinguishes an unavailable file store from an absent source."""
from __future__ import annotations

import errno
import json
from pathlib import Path
from uuid import uuid4

import pytest

from cowork.api.v1.endpoints import artifacts as artifacts_ep
from cowork.api.v1.endpoints import projects as projects_ep
from cowork.services import artifact_identity, artifact_move
from test_private_projects import (  # noqa: F401 - fixtures
    ALICE,
    BOB,
    _create,
    _h,
    _personal_projects,
    _project_root_artifact,
    _raises,
    _share_row,
    client,
    org,
)


def _member_artifact(client, org):  # noqa: F811
    project = _create(client, org, ALICE)
    _share_row(org, project["id"], ALICE, everyone=True)
    _project_root_artifact(project, org, BOB, "chart")
    folder = Path(project["path"]) / ".anton" / "artifacts" / "chart"
    artifact_id = uuid4().hex
    metadata = folder / "metadata.json"
    metadata.write_text(json.dumps({**json.loads(metadata.read_text()), "id": artifact_id}))
    return project, folder, artifact_id


@pytest.mark.parametrize("failure", ["name-scan", "id-scan", "id-metadata"])
def test_return_lookup_storage_failure_leaves_the_artifact_and_retry_works(client, org, monkeypatch, failure):  # noqa: F811
    project, folder, artifact_id = _member_artifact(client, org)
    ref = "chart" if failure == "name-scan" else artifact_id
    path = f"/api/v1/projects/{project['id']}/artifacts/{ref}/remove"
    with monkeypatch.context() as failing:
        module = artifacts_ep if failure == "name-scan" else artifact_identity
        operation = "read_full_id" if failure == "id-metadata" else "dir_scandir"
        failing.setattr(module, operation, _raises(errno.EIO))
        # The project owner check still precedes any file store lookup.
        denied = client.post(path, headers=_h(org, BOB), json={"action": "return"})
        assert denied.status_code == 403, denied.text
        unavailable = client.post(path, headers=_h(org, ALICE), json={"action": "return"})
        assert unavailable.status_code == 503, unavailable.text
        assert unavailable.json()["detail"] == projects_ep._RETURN_FAILED

    assert _personal_projects(org, BOB, project) == []
    assert (folder / "index.html").is_file()
    retried = client.post(path, headers=_h(org, ALICE), json={"action": "return"})
    assert retried.status_code == 200, retried.text
    [personal] = _personal_projects(org, BOB, project)
    assert (Path(personal.path) / ".anton" / "artifacts" / "chart" / "index.html").is_file()


@pytest.mark.parametrize("ref", ["gone", uuid4().hex], ids=["name", "id"])
def test_return_lookup_missing_artifact_remains_not_found(client, org, ref):  # noqa: F811
    project, folder, _ = _member_artifact(client, org)
    response = client.post(
        f"/api/v1/projects/{project['id']}/artifacts/{ref}/remove",
        headers=_h(org, ALICE),
        json={"action": "return"},
    )
    assert response.status_code == 404, response.text
    assert response.json()["detail"] == "Artifact not found"
    assert _personal_projects(org, BOB, project) == []
    assert (folder / "index.html").is_file()


def test_return_conflict_does_not_recommend_deleting_work(client, org, monkeypatch):  # noqa: F811
    project, folder, _ = _member_artifact(client, org)
    monkeypatch.setattr(artifact_move, "dir_rename", _raises(errno.EXDEV))
    response = client.post(
        f"/api/v1/projects/{project['id']}/artifacts/chart/remove",
        headers=_h(org, ALICE),
        json={"action": "return"},
    )
    assert response.status_code == 409, response.text
    detail = response.json()["detail"].lower()
    assert "delete" not in detail and "try again" in detail
    assert (folder / "index.html").is_file()
