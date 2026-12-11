"""Moving an artifact from Cowork Desktop to the person's Cowork Cloud (ENG-4938).

The bundle rules (what moves, what stays, what is refused), the desktop's
half over HTTP against a mock cloud (sent as the person, then removed with no
page taken down; kept on any failure), and the cloud's import over HTTP in org
tenancy (checked again, pages kept only when the person's publisher lists
them, written under the artifact's own id, owned by the caller).
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path, PurePosixPath

import httpx
import pytest
from fastapi.testclient import TestClient

import cowork.services.cloud_proxy as cloud_proxy
from cowork.api.v1.endpoints import artifact_move as move_ep
from cowork.common.paths import pinned_dir
from cowork.common.settings import runtime_credential
from cowork.common.settings.app_settings import get_app_settings
from cowork.services import artifact_move
from cowork.services import artifacts as artifacts_service
from cowork.services.artifact_bundle import BundleFile, CopyRefused
from cowork.services.artifact_metadata import ArtifactMetadata
from cowork.services.artifacts import ProjectArtifacts
from _async_stub import awaitable
from test_org_list_scaling import (  # noqa: F401  (client and org are fixtures)
    ALICE,
    BOB,
    _headers,
    client as org_client,
    org,
)

pytestmark = pytest.mark.usefixtures("cleanup_tmp_projects")

ARTIFACT_ID = "0123456789abcdef0123456789abcdef"
REPORT_ID = "rep-1"
LINK = "https://view.staging.mindshub.ai/r/rep-1"


def _jwt() -> str:
    header = base64.urlsafe_b64encode(json.dumps({"alg": "RS256"}).encode()).rstrip(b"=").decode()
    return f"{header}.eyJzdWIiOiJ1In0.sig"


def _build(folder: Path, *, published: dict | None = None) -> Path:
    """An artifact folder with content, internals, secrets and a link."""
    folder.mkdir(parents=True)
    (folder / "metadata.json").write_text(
        json.dumps({"id": ARTIFACT_ID, "name": "Report", "type": "document", "datasources": [{"name": "warehouse"}]})
    )
    (folder / "README.md").write_text("# Report")
    (folder / "index.html").write_text("<h1>hi</h1>")
    (folder / "assets").mkdir()
    (folder / "assets" / "chart.png").write_bytes(b"\x89PNG")
    (folder / "prd.md").write_text("the brief")
    (folder / ".env").write_text("SECRET=1")
    (folder / ".revisions").mkdir()
    (folder / ".revisions" / "r1").write_text("old")
    (folder / "backend.log").write_text("log")
    (folder / "__pycache__").mkdir()
    (folder / "__pycache__" / "x.pyc").write_bytes(b"pyc")
    os.symlink("/etc/hosts", folder / "hosts")
    if published is not None:
        (folder / ".published.json").write_text(json.dumps(published))
    return folder


PUBLISHED = {"index.html": {"report_id": REPORT_ID, "url": LINK, "mode": "public", "publisher_origin": "x"}}


# ── the bundle rules ─────────────────────────────────────────────────────────


def test_read_for_move_sends_content_and_leaves_the_rest(tmp_path):
    folder = _build(tmp_path / "report", published=PUBLISHED)

    with pinned_dir(folder) as pinned:
        bundle = artifact_move.read_for_move(pinned)

    assert sorted(str(f.path) for f in bundle.files) == [
        "README.md", "assets/chart.png", "index.html", "metadata.json", "prd.md",
    ]
    # Only what the person should hear about is listed.
    assert sorted(bundle.left_behind) == [".env", "hosts"]
    assert json.loads(bundle.published) == PUBLISHED


def test_a_hard_linked_file_refuses_the_whole_move(tmp_path):
    folder = _build(tmp_path / "report")
    os.link(folder / "index.html", tmp_path / "second-name")

    with pinned_dir(folder) as pinned, pytest.raises(CopyRefused, match="hard link"):
        artifact_move.read_for_move(pinned)


def test_a_folder_without_metadata_is_refused(tmp_path):
    folder = tmp_path / "report"
    folder.mkdir()
    (folder / "index.html").write_text("x")

    with pinned_dir(folder) as pinned, pytest.raises(CopyRefused, match="metadata.json"):
        artifact_move.read_for_move(pinned)


@pytest.mark.parametrize(
    "paths",
    [
        ["metadata.json", "../x"],
        ["metadata.json", "/etc/passwd"],
        ["metadata.json", ".env"],
        ["metadata.json", "assets/.env"],
        ["metadata.json", ".published.json"],
        ["metadata.json", ".revisions/r1"],
        ["metadata.json", "backend.log"],
        ["metadata.json", "a/__pycache__/x.pyc"],
        ["metadata.json", "a\\b"],
        ["metadata.json", "a//b"],
        ["metadata.json", "index.html", "index.html"],
        ["index.html"],
    ],
)
def test_the_cloud_checks_the_paths_again(paths):
    with pytest.raises(CopyRefused):
        artifact_move.check_moved_paths(paths)


def test_only_pages_the_publisher_lists_for_the_person_are_kept():
    entries = artifact_move.published_entries(json.dumps({
        "index.html": {"report_id": REPORT_ID, "url": LINK, "publisher_origin": "x"},
        "other.html": {"report_id": "someone-elses", "url": "https://view/r/other"},
        "moved.html": {"report_id": "rep-2", "url": "https://view/r/old-link"},
    }).encode())

    kept = artifact_move.proven_published(
        entries,
        [{"report_id": REPORT_ID, "view_url": LINK}, {"report_id": "rep-2", "view_url": "https://view/r/new"}],
    )

    assert kept == {"index.html": {"report_id": REPORT_ID, "url": LINK}}


def test_the_artifact_id_comes_from_its_metadata():
    files = [BundleFile(PurePosixPath("metadata.json"), json.dumps({"id": ARTIFACT_ID}).encode())]
    assert artifact_move.moved_artifact_id(files) == ARTIFACT_ID
    with pytest.raises(CopyRefused):
        artifact_move.moved_artifact_id([BundleFile(PurePosixPath("metadata.json"), b"{}")])


# ── the desktop's half ───────────────────────────────────────────────────────


class _Cloud:
    """A mock Cowork Cloud for the move: the project list, the project create
    and the import, each recorded."""

    def __init__(self, *, import_status: int = 201):
        self.import_status = import_status
        self.calls: list[tuple[str, str, bytes, httpx.Headers]] = []

    async def handler(self, request: httpx.Request) -> httpx.Response:
        body = await request.aread()
        self.calls.append((request.method, request.url.path, body, request.headers))
        if request.url.path.endswith("/projects/") and request.method == "GET":
            return httpx.Response(200, json=[{"id": "p-general", "name": "general"}])
        if request.url.path.endswith("/projects/") and request.method == "POST":
            return httpx.Response(201, json={"id": "p-desktop", "name": "from-desktop"})
        if request.url.path.endswith("/artifacts/import"):
            if self.import_status != 201:
                return httpx.Response(
                    self.import_status, json={"detail": {"code": "bundle_refused", "message": "no"}}
                )
            return httpx.Response(
                201, json={"cloudProjectId": "p-desktop", "artifactId": ARTIFACT_ID, "slug": "report", "link": LINK}
            )
        return httpx.Response(404)


@pytest.fixture
def desktop(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.delenv("COWORK_TRUST_IDENTITY_HEADERS", raising=False)
    get_app_settings.cache_clear()
    project = tmp_path / "project"
    base = project / ".anton" / "artifacts"
    folder = _build(base / "report", published=PUBLISHED)
    source = ProjectArtifacts(
        base=base, project_id=None, project_name="project", trusted_anchor=project, root_parts=(".anton", "artifacts")
    )
    metadata = ArtifactMetadata.model_validate(json.loads((folder / "metadata.json").read_text()))
    monkeypatch.setattr(move_ep, "review_artifact_for_request", awaitable(lambda *_a: (source, folder, metadata, True)))
    monkeypatch.setattr(move_ep, "require_artifact_owner", lambda *_a, **_k: {"canEdit": True})
    monkeypatch.setattr(move_ep, "require_product_permission", awaitable(lambda *_a: None))
    monkeypatch.setattr(cloud_proxy, "desktop_minds_api_origin", lambda: "https://api.staging.mindshub.ai")
    monkeypatch.setattr(runtime_credential, "get_minds_credential", _jwt)

    def take_down(*_a, **_k):
        raise AssertionError("a move must never take a page down")

    monkeypatch.setattr(artifacts_service, "_unpublish_identifier", take_down)
    monkeypatch.setattr(artifacts_service, "_unpublish_protected_pages", take_down)
    from cowork.server import create_app

    client = TestClient(create_app(), client=("127.0.0.1", 40000))
    try:
        yield folder, client
    finally:
        client.close()
        get_app_settings.cache_clear()


def _use_cloud(monkeypatch, cloud: _Cloud) -> None:
    http = httpx.AsyncClient(transport=httpx.MockTransport(cloud.handler))
    monkeypatch.setattr(cloud_proxy, "get_proxy_client", lambda: http)


BODY = {"projectId": "local", "artifactId": ARTIFACT_ID}


def test_preview_lists_what_moves_and_what_stays(desktop, monkeypatch):
    folder, client = desktop
    cloud = _Cloud()
    _use_cloud(monkeypatch, cloud)

    r = client.post("/api/v1/artifacts/move-to-cloud/preview", json=BODY)

    assert r.status_code == 200, r.text
    preview = r.json()
    assert preview["files"] == 5
    assert sorted(preview["leftBehind"]) == [".env", "hosts"]
    assert preview["localConnectors"] == ["warehouse"]
    assert (preview["published"], preview["link"]) == (True, LINK)
    assert cloud.calls == []
    assert folder.is_dir()


def test_move_sends_as_the_person_then_removes_the_folder_without_a_take_down(desktop, monkeypatch):
    folder, client = desktop
    cloud = _Cloud()
    _use_cloud(monkeypatch, cloud)

    r = client.post("/api/v1/artifacts/move-to-cloud", json=BODY)

    assert r.status_code == 200, r.text
    assert r.json() == {
        "cloudProjectId": "p-desktop", "artifactId": ARTIFACT_ID, "slug": "report", "link": LINK, "localRemoved": True,
    }
    assert not folder.exists()
    methods = [(method, path.rsplit("/api/v1/", 1)[1]) for method, path, _b, _h in cloud.calls]
    # No "From Desktop" project yet, so it is made through the cloud's own route.
    assert methods == [("GET", "projects/"), ("POST", "projects/"), ("POST", "artifacts/import")]
    _m, _p, sent, headers = cloud.calls[-1]
    assert headers["authorization"] == f"Bearer {_jwt()}"
    assert b"SECRET=1" not in sent and b"old" not in sent and b"pyc" not in sent
    assert b'"publisher_origin"' in sent  # the cloud, not the desktop, drops desktop-only fields
    assert b"<h1>hi</h1>" in sent


def test_a_cloud_refusal_keeps_the_folder_as_it_was(desktop, monkeypatch):
    folder, client = desktop
    before = sorted(p.name for p in folder.iterdir())
    _use_cloud(monkeypatch, _Cloud(import_status=422))

    r = client.post("/api/v1/artifacts/move-to-cloud", json={**BODY, "cloudProjectId": None})

    assert r.status_code == 422
    assert r.json()["detail"]["code"] == "bundle_refused"
    assert sorted(p.name for p in folder.iterdir()) == before


def test_an_unreachable_cloud_keeps_the_folder(desktop, monkeypatch):
    folder, client = desktop

    def refuse(request):
        raise httpx.ConnectError("down", request=request)

    http = httpx.AsyncClient(transport=httpx.MockTransport(refuse))
    monkeypatch.setattr(cloud_proxy, "get_proxy_client", lambda: http)

    r = client.post("/api/v1/artifacts/move-to-cloud", json=BODY)

    assert r.status_code == 502
    assert folder.is_dir()


@pytest.mark.parametrize(
    ("origin", "credential", "status", "code"),
    [
        (None, _jwt(), 404, "cloud_unavailable"),
        ("https://api.staging.mindshub.ai", None, 409, "cloud_sign_in_required"),
        ("https://api.staging.mindshub.ai", "mdb_typed_in", 409, "cloud_sign_in_required"),
    ],
)
def test_no_cloud_or_no_session_reads_nothing(desktop, monkeypatch, origin, credential, status, code):
    folder, client = desktop
    cloud = _Cloud()
    _use_cloud(monkeypatch, cloud)
    monkeypatch.setattr(cloud_proxy, "desktop_minds_api_origin", lambda: origin)
    monkeypatch.setattr(runtime_credential, "get_minds_credential", lambda: credential)

    r = client.post("/api/v1/artifacts/move-to-cloud", json=BODY)

    assert (r.status_code, r.json()["detail"]["code"]) == (status, code)
    assert cloud.calls == [] and folder.is_dir()


def test_the_move_routes_need_the_desktop(desktop, monkeypatch):
    _folder, client = desktop
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()

    assert client.post("/api/v1/artifacts/move-to-cloud", json=BODY).status_code in (401, 403, 404)


# ── the cloud's half ─────────────────────────────────────────────────────────


def _import(org_client, org, project_id, files: dict[str, bytes], *, published: dict | None = None, user=ALICE, slug="report"):  # noqa: F811
    multipart = [("files", (Path(path).name, content, "application/octet-stream")) for path, content in files.items()]
    if published is not None:
        multipart.append(("published", (".published.json", json.dumps(published).encode(), "application/json")))
    return org_client.post(
        "/api/v1/artifacts/import",
        data={"project_id": project_id, "slug": slug, "paths": json.dumps(list(files))},
        files=multipart,
        headers=_headers(org, user),
    )


def _general(org_client, org, user=ALICE) -> tuple[str, Path]:  # noqa: F811
    listed = org_client.get("/api/v1/projects/", headers=_headers(org, user)).json()
    return listed[0]["id"], Path(listed[0]["path"])


FILES = {
    "metadata.json": json.dumps({"id": ARTIFACT_ID, "name": "Report", "type": "document"}).encode(),
    "index.html": b"<h1>hi</h1>",
    "assets/chart.png": b"\x89PNG",
}


def test_import_writes_the_artifact_as_the_callers_and_keeps_proven_pages(
    org_client, org, granted_product_permissions, monkeypatch  # noqa: F811
):
    project_id, project_path = _general(org_client, org)
    monkeypatch.setattr(move_ep, "list_own_pages", awaitable(lambda _scope: [{"report_id": REPORT_ID, "view_url": LINK}]))
    recorded = []
    monkeypatch.setattr(move_ep, "record_moved_sharing", lambda **kwargs: recorded.append(kwargs))

    r = _import(org_client, org, project_id, FILES, published={
        **PUBLISHED, "stolen.html": {"report_id": "not-alices", "url": "https://view/r/x"},
    })

    assert r.status_code == 201, r.text
    assert r.json() == {"cloudProjectId": project_id, "artifactId": ARTIFACT_ID, "slug": "report", "link": LINK}
    folder = project_path / ".anton" / "artifacts" / "report"
    assert (folder / "index.html").read_bytes() == b"<h1>hi</h1>"
    assert (folder / "assets" / "chart.png").read_bytes() == b"\x89PNG"
    assert json.loads((folder / "metadata.json").read_text())["id"] == ARTIFACT_ID
    # Only the page Alice's own publisher list confirms, without desktop-only fields.
    assert json.loads((folder / ".published.json").read_text()) == {
        "index.html": {"report_id": REPORT_ID, "url": LINK, "mode": "public"}
    }
    assert recorded and recorded[0]["entries"] == {"index.html": {"report_id": REPORT_ID, "url": LINK, "mode": "public"}}
    # Alice owns it: the artifacts list shows it to her as hers.
    listed = org_client.get(f"/api/v1/artifacts/?project_id={project_id}", headers=_headers(org, ALICE))
    assert listed.status_code == 200
    assert ARTIFACT_ID in listed.text


def test_import_refuses_an_artifact_the_project_already_holds(org_client, org, granted_product_permissions):  # noqa: F811
    project_id, _path = _general(org_client, org)
    assert _import(org_client, org, project_id, FILES).status_code == 201

    again = _import(org_client, org, project_id, FILES, slug="report-again")

    assert again.status_code == 409
    assert again.json()["detail"]["code"] == "artifact_already_in_cloud"


@pytest.mark.parametrize(
    "files",
    [
        {**FILES, ".env": b"SECRET"},
        {**FILES, "../escape.html": b"x"},
        {"index.html": b"x"},
        {"metadata.json": b"{}", "index.html": b"x"},
    ],
)
def test_import_refuses_what_the_desktop_would_not_send(org_client, org, granted_product_permissions, files):  # noqa: F811
    project_id, project_path = _general(org_client, org)

    r = _import(org_client, org, project_id, files)

    assert r.status_code == 422
    assert r.json()["detail"]["code"] == "bundle_refused"
    assert not (project_path / ".anton" / "artifacts" / "report").exists()


@pytest.mark.parametrize("slug", ["../escape", "a/b", ".hidden", ".."])
def test_import_refuses_a_folder_name_that_could_escape(org_client, org, granted_product_permissions, slug):  # noqa: F811
    project_id, _path = _general(org_client, org)

    r = _import(org_client, org, project_id, FILES, slug=slug)

    assert r.status_code == 422


def test_import_into_someone_elses_project_is_not_found(org_client, org, granted_product_permissions):  # noqa: F811
    alices_project, _path = _general(org_client, org, ALICE)
    _general(org_client, org, BOB)

    r = _import(org_client, org, alices_project, FILES, user=BOB)

    assert r.status_code in (403, 404)


def test_import_keeps_no_page_when_the_publisher_cant_be_asked(org_client, org, granted_product_permissions, monkeypatch):  # noqa: F811
    project_id, project_path = _general(org_client, org)

    async def down(_scope):
        raise RuntimeError("publisher down")

    monkeypatch.setattr(move_ep, "list_own_pages", down)

    r = _import(org_client, org, project_id, FILES, published=PUBLISHED)

    assert r.status_code == 502
    assert not (project_path / ".anton" / "artifacts" / "report").exists()
