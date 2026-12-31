"""An artifact's housekeeping files, reached through the generic project-file
routes in org mode.

The artifact routes answer 404 for them. The publish record among them holds
the link password in plain text, so the listing, the read, the download and the
preview refuse the same names, to the artifact's owner too.
"""
from __future__ import annotations

from pathlib import Path

import anyio
import pytest
from _artifact_sharing import artifacts_shared_with_the_org  # noqa: F401
from sqlmodel import Session

from cowork.api.v1.endpoints import project_files, projects
from cowork.db.scoped import ScopedSession, TenantScope
from cowork.schemas.projects import ProjectCreateRequest
from test_org_list_scaling import (  # noqa: F401  (fixtures)
    ALICE,
    BOB,
    _engine,
    _headers,
    _project_root_artifact,
    _write_artifact,
    client,
    org,
)
from test_project_files_artifact_roots import _conversation, _project
from tests.support.pinned_responses import served_body

pytestmark = pytest.mark.usefixtures("artifacts_shared_with_the_org", "granted_product_permissions")

SECRET = "the-link-password"
ARTIFACTS = ".anton/artifacts"
DECK = f"{ARTIFACTS}/deck"

HOUSEKEEPING = [
    f"{DECK}/.published.json",
    f"{DECK}/sub/.published.json",
    f"{DECK}/.Published.JSON",
    # What a publish that died before its rename leaves behind.
    f"{DECK}/.published.json.4242.tmp",
    f"{DECK}/..published.json.0f0f.tmp",
    f"{DECK}/metadata.json",
    f"{DECK}/.revisions/journal.json",
    f"{DECK}/.revisions/draft-review.json",
    f"{DECK}/.anton_state.db",
    f"{DECK}/backend.log",
    f"{DECK}/prd.md",
    f"{DECK}/README.md",
    # Older publishes kept one record for every artifact in the root itself.
    f"{ARTIFACTS}/.published.json",
    # Its name is the slug of an artifact being published, "Only me" or not.
    f"{ARTIFACTS}/.locks/deck.lock",
]
CONTENT = [
    f"{DECK}/index.html",
    f"{DECK}/data.json",
    f"{DECK}/q3.published.json",
    f"{DECK}/docs/README.md",
    f"{DECK}/docs/prd.md",
    # The same names outside an artifact are ordinary project files.
    "README.md",
    "metadata.json",
    "docs/.published.json",
]


def _write(project_path: Path, rel: str) -> None:
    file = project_path / rel
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(SECRET)


def _shared_artifact(api, org_id: str) -> Path:
    path = _project(api, org_id)
    _project_root_artifact(org_id, path, ALICE, "deck")
    (path / "page.html").write_text("<html></html>")
    return path


def _get(api, org_id: str, user: str, path: str):
    return api.get(f"/api/v1/projects/{path}", headers=_headers(org_id, user))


def _listed(api, org_id: str, user: str, project_path: Path) -> set[str]:
    response = _get(api, org_id, user, f"{project_path.name}/files")
    assert response.status_code == 200, response.text
    return {file["path"] for file in response.json()["files"]}


def _mount(api, org_id: str, user: str, project_path: Path, page: str):
    return api.post(
        "/api/v1/projects/preview-mount-file",
        json={"name": project_path.name, "path": page},
        headers=_headers(org_id, user),
    )


def _served(api, org_id: str, user: str, project_path: Path, rel: str) -> dict[str, object]:
    """What each route that serves one file answers for `rel`; the preview is
    mounted on a page at the project root, which reaches every folder."""
    token = _mount(api, org_id, user, project_path, "page.html").json()["token"]
    return {
        "files": _get(api, org_id, user, f"{project_path.name}/files/{rel}"),
        "files-raw": _get(api, org_id, user, f"{project_path.name}/files-raw/{rel}"),
        "preview-asset": _get(api, org_id, user, f"preview-asset/{token}/{rel}"),
    }


@pytest.mark.parametrize("user", [ALICE, BOB], ids=["owner", "member"])
@pytest.mark.parametrize("rel", HOUSEKEEPING)
def test_nobody_reads_an_artifacts_housekeeping_file(client, org, rel, user):  # noqa: F811
    path = _shared_artifact(client, org)
    _write(path, rel)

    served = _served(client, org, user, path, rel)

    assert {route: response.status_code for route, response in served.items()} == dict.fromkeys(served, 404)
    assert not any(SECRET in response.text for response in served.values())
    assert rel not in _listed(client, org, user, path)


@pytest.mark.parametrize("user", [ALICE, BOB], ids=["owner", "member"])
@pytest.mark.parametrize("rel", CONTENT)
def test_other_files_are_served_as_before(client, org, rel, user):  # noqa: F811
    path = _shared_artifact(client, org)
    _write(path, rel)

    served = _served(client, org, user, path, rel)

    assert {route: response.status_code for route, response in served.items()} == dict.fromkeys(served, 200)
    assert all(SECRET in response.text for response in served.values())
    assert rel in _listed(client, org, user, path)


def test_a_preview_mounted_on_the_artifacts_own_page_refuses_them_too(client, org):  # noqa: F811
    path = _shared_artifact(client, org)
    _write(path, f"{DECK}/.published.json")
    token = _mount(client, org, BOB, path, f"{DECK}/index.html").json()["token"]

    page = _get(client, org, BOB, f"preview-asset/{token}/index.html")
    record = _get(client, org, BOB, f"preview-asset/{token}/.published.json")

    assert (page.status_code, record.status_code) == (200, 404)


def test_a_kept_revision_is_not_previewed(client, org):  # noqa: F811
    path = _shared_artifact(client, org)
    _write(path, f"{DECK}/.revisions/r1/index.html")

    assert _mount(client, org, BOB, path, f"{DECK}/.revisions/r1/index.html").status_code == 404


def test_a_link_to_the_record_is_refused(client, org):  # noqa: F811
    path = _shared_artifact(client, org)
    _write(path, f"{DECK}/.published.json")
    (path / DECK / "data.json").symlink_to(".published.json")

    served = _served(client, org, BOB, path, f"{DECK}/data.json")

    assert {route: response.status_code for route, response in served.items()} == dict.fromkeys(served, 404)


def test_a_conversations_own_artifacts_follow_the_same_rule(client, org):  # noqa: F811
    path = _shared_artifact(client, org)
    workspace = f"conversations/{_conversation(org, path, ALICE)}"
    _write_artifact(path / workspace / ARTIFACTS, "deck")
    _write(path, f"{workspace}/{DECK}/.published.json")

    page = _get(client, org, ALICE, f"{path.name}/files/{workspace}/{DECK}/index.html")
    record = _get(client, org, ALICE, f"{path.name}/files/{workspace}/{DECK}/.published.json")

    assert (page.status_code, record.status_code) == (200, 404)


def test_the_desktop_still_reads_them():
    """One person owns every file there, and the working folder is theirs."""
    with Session(_engine()) as db:
        session = ScopedSession(db, TenantScope())
        project = projects._create_project(
            session, body=ProjectCreateRequest(name="desktop-housekeeping"), principal=None
        )
        rel = f"{DECK}/.published.json"
        _write(Path(project["path"]), rel)
        _write(Path(project["path"]), "page.html")
        mount = project_files._preview_mount_file(
            session, req=project_files._PreviewMountRequest(name=project["name"], path="page.html")
        )

        read = project_files._read_project_file(session, project_name=project["name"], path=rel, principal=None)
        raw = project_files._download_project_file(session, project_name=project["name"], path=rel)
        asset = project_files._preview_asset(token=mount["token"], rel_path=rel, scope=session.scope)
        listing = project_files._list_project_files(session, project_name=project["name"], principal=None)

    assert read["content"] == SECRET
    assert anyio.run(served_body, raw) == anyio.run(served_body, asset) == SECRET.encode()
    assert rel in {file["path"] for file in listing["files"]}
