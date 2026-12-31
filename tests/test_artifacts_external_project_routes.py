"""Every artifact action, over HTTP, for a project pointed at a chosen folder.

Listing and serving find such a project through its row; the path-addressed
actions resolved by scanning the projects root only and refused it, mostly as a
404 "Artifact is not in a known artifacts directory" and elsewhere as a silent
blank answer.

These go over the route on purpose: a resolver-level test passed while the
route was still broken, because the handler never handed the resolver the
project's row.
"""
from __future__ import annotations

import asyncio
import json
import shutil
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import anton.core.artifacts.backend_launcher as backend_launcher
import anton.publisher as anton_publisher
import pytest
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from sqlmodel import select

from cowork.api.v1.endpoints import artifacts as artifacts_ep
from cowork.api.v1.endpoints import comments as comments_ep
from cowork.api.v1.endpoints import publish as publish_ep
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE
from cowork.db.session import get_open_session
from cowork.harnesses.anton_harness import tools as agent_tools
from cowork.harnesses.anton_harness.share_tools import DesktopShareBackend
from cowork.models.project import Project
from cowork.server import create_app
from cowork.services import artifact_revisions, artifact_stats
from cowork.services import artifacts as artifacts_service
from cowork.services import published_page_ownership
from cowork.services import publish as publish_service
from cowork.services import scratchpad_runtime
from cowork.schemas.artifact_access import ArtifactAccessRequest
from cowork.services.agent_share import CurrentAccess, SharePlan
from cowork.services.artifact_identity import ensure_full_id
from cowork.services.comments_scope import published_comments_route
import cowork.services.artifact_roots as artifact_roots
from tests._event_loop import on_the_event_loop

ARTIFACT_ID = "cccccccc-cccc-4ccc-8ccc-cccccccccc01"


@pytest.fixture()
def projects_root(tmp_path, monkeypatch):
    root = tmp_path / "projects"
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(root))
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path))
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    yield root
    get_app_settings.cache_clear()


@pytest.fixture(autouse=True)
def _remove_adopted_rows():
    """Adopting writes into the process-wide database from tests/conftest.py.

    Left behind, those rows are visible to every later test that resolves
    artifact roots for real.
    """
    uri = get_app_settings().database.uri
    with get_open_session(uri) as s:
        before = {row.id for row in s.exec(select(Project)).all()}
    yield
    with get_open_session(uri) as s:
        for row in s.exec(select(Project)).all():
            if row.id not in before:
                s.delete(row)
        s.commit()


def _client() -> TestClient:
    """`base_url` sets `scope["server"]`, `client` the peer; both gates read them."""
    return TestClient(
        create_app(), base_url="http://127.0.0.1:26866", client=("127.0.0.1", 54321)
    )


def _artifact_in(
    folder: Path, slug: str = "dash", *, artifact_id: str = ARTIFACT_ID, extra: dict | None = None
) -> Path:
    """An artifact on disk, shaped as the harness writes one."""
    artifact = folder / ".anton" / "artifacts" / slug
    artifact.mkdir(parents=True)
    (artifact / "index.html").write_text("<html><body>hi</body></html>")
    metadata = {
        "id": artifact_id,
        "slug": slug,
        "name": "Adopted dashboard",
        "primary": "index.html",
        "type": "html-app",
        **(extra or {}),
    }
    (artifact / "metadata.json").write_text(json.dumps(metadata))
    return artifact


def _adopt(client: TestClient, folder: Path, name: str) -> dict:
    """Point a project at a folder the user already has, over the wire.

    Adopting refuses a name already taken in the shared test database, so
    names are unique per test; `_remove_adopted_rows` drops each row after.
    """
    created = client.post("/api/v1/projects/", json={"name": name, "path": str(folder)})
    assert created.status_code == 201, created.text
    assert created.json()["capabilities"]["directoryIsExternal"] is True
    return created.json()


def _adopted(
    client: TestClient,
    tmp_path: Path,
    name: str,
    *,
    slug: str = "dash",
    artifact_id: str = ARTIFACT_ID,
    extra: dict | None = None,
) -> tuple[dict, Path, Path]:
    folder = tmp_path / "Documents" / name
    folder.mkdir(parents=True)
    artifact = _artifact_in(folder, slug, artifact_id=artifact_id, extra=extra)
    project = _adopt(client, folder, name)
    return project, folder, artifact


def _trust_identity_headers(monkeypatch) -> dict[str, str]:
    """Turn on trusted identity headers after a desktop has adopted a folder,
    and return the bearer header a request then needs. Requests carry no
    identity pair, which `audit` reads as LOCAL_SCOPE. Needs the
    `landlock_kernel` fixture: identity headers require the code sandbox."""
    monkeypatch.setenv("COWORK_TRUST_IDENTITY_HEADERS", "true")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", "routes-trusted-token")
    monkeypatch.setenv("COWORK_CODE_SANDBOX", "landlock")
    monkeypatch.setenv("COWORK_IDENTITY_ENFORCE", "audit")
    get_app_settings.cache_clear()
    return {"Authorization": "Bearer routes-trusted-token"}


def _published_record(artifact: Path, report_id: str = "uuid-pub", mode: str = "public") -> None:
    (artifact / ".published.json").write_text(
        json.dumps(
            {
                "index.html": {
                    "report_id": report_id,
                    "url": f"https://4nton.ai/a/{report_id}",
                    "last_md5": "old",
                    "published": True,
                    "mode": mode,
                    "published_mtime": 1,
                }
            }
        )
    )


def test_preview_reads_an_artifact_in_a_chosen_folder(projects_root, tmp_path):
    client = _client()
    _project, _folder, artifact = _adopted(client, tmp_path, "routes-preview")

    res = client.get("/api/v1/artifacts/preview", params={"path": str(artifact / "index.html")})

    assert res.status_code == 200, res.text
    assert "hi" in res.json()["content"]


def test_preview_mount_serves_an_artifact_in_a_chosen_folder(projects_root, tmp_path):
    client = _client()
    _project, _folder, artifact = _adopted(client, tmp_path, "routes-mount")

    res = client.post("/api/v1/artifacts/preview-mount", json={"path": str(artifact / "index.html")})

    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["kind"] == "static"
    # The mount is a private copy of the folder, so its serve URL is the mount's.
    served = client.get(payload["serveUrl"])
    assert served.status_code == 200, served.text
    assert "hi" in served.text


def test_open_accepts_an_artifact_in_a_chosen_folder(projects_root, tmp_path, monkeypatch):
    """`open` shells out, so the subprocess is stubbed; what is under test is
    that resolution no longer refuses the path before that point."""
    opened = []
    monkeypatch.setattr(artifacts_ep.subprocess, "run", lambda cmd, **kw: opened.append(cmd))
    client = _client()
    _project, _folder, artifact = _adopted(client, tmp_path, "routes-open")
    primary = artifact / "index.html"

    res = client.post("/api/v1/artifacts/open", json={"path": str(primary)})

    assert res.status_code == 200, res.text
    assert opened == [["open", str(primary.resolve())]]


def test_reveal_accepts_an_artifact_in_a_chosen_folder(projects_root, tmp_path, monkeypatch):
    revealed = []
    # Patched in the endpoint module, which binds the name at import.
    monkeypatch.setattr(artifacts_ep, "reveal_in_file_manager", lambda p: revealed.append(Path(p)))
    client = _client()
    _project, _folder, artifact = _adopted(client, tmp_path, "routes-reveal")
    primary = artifact / "index.html"

    res = client.post("/api/v1/artifacts/reveal", json={"path": str(primary)})

    assert res.status_code == 200, res.text
    assert revealed == [primary.resolve()]


def test_status_keeps_the_published_pill_for_a_chosen_folder(projects_root, tmp_path):
    """A blank status is a 200 too, so this asserts the published fields: the
    pill and the modified flag vanished every time the window regained focus."""
    client = _client()
    _project, _folder, artifact = _adopted(client, tmp_path, "routes-status")
    _published_record(artifact, "uuid-status")

    res = client.get("/api/v1/artifacts/status", params={"path": str(artifact / "index.html")})

    assert res.status_code == 200, res.text
    assert res.json()["publishedUrl"] == "https://4nton.ai/a/uuid-status"
    assert res.json()["modified"] is True


def test_status_reads_the_owner_record_of_a_live_link_in_a_chosen_folder(
    projects_root, tmp_path, monkeypatch, landlock_kernel
):
    """On a publisher Cowork protects, status says whether an owner record
    ties the live page to this artifact; with none, Stop sharing would leave
    it live. Unresolved, the folder read as unpublished and the answer was a
    silent True."""
    monkeypatch.setattr(publish_service, "_resolve_publish_endpoint", lambda settings: ("https://publish.test", "key"))
    client = _client()
    _project, _folder, artifact = _adopted(client, tmp_path, "routes-status-owner")
    _published_record(artifact, "uuid-owner")
    headers = _trust_identity_headers(monkeypatch)

    res = _client().get(
        "/api/v1/artifacts/status", params={"path": str(artifact / "index.html")}, headers=headers
    )

    assert res.status_code == 200, res.text
    assert res.json()["linkOwnerRecorded"] is False


def test_a_fullstack_backend_launches_from_a_chosen_folder(projects_root, tmp_path, monkeypatch):
    """Auto-launch answers 200 with a launchError rather than an error status,
    so the failure showed as a preview that never came up. The spawn is
    stubbed; under test is that the chosen folder reaches it as the project
    root."""
    client = _client()
    folder = tmp_path / "Documents" / "routes-fullstack"
    folder.mkdir(parents=True)
    artifact = _artifact_in(folder, "app", extra={"type": "fullstack", "port": 51999})
    _adopt(client, folder, "routes-fullstack")

    monkeypatch.setattr(artifacts_service, "_probe_port", lambda port, **kw: False)
    monkeypatch.setattr(artifacts_service, "_LAUNCHED_BACKENDS", {})
    pool_roots: list[str] = []
    launched: list[Path] = []

    class _Pool:
        def __init__(self, root: str, **_kwargs) -> None:
            pool_roots.append(root)

    async def _launch(*, slug, artifact_folder, scratchpad_pool, tracked_backends, preview_directory, **_rest):
        launched.append(artifact_folder)
        tracked_backends[slug] = {}
        return {"port": 51999, "pid": 1}

    monkeypatch.setattr(scratchpad_runtime, "WorkspaceScopedPool", _Pool)
    monkeypatch.setattr(backend_launcher, "launch_artifact_backend", _launch)

    res = client.post("/api/v1/artifacts/preview-mount", json={"path": str(artifact / "index.html")})

    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["kind"] == "proxy"
    assert payload["launchError"] == ""
    assert payload["backendRunning"] is True
    assert [Path(root).resolve() for root in pool_roots] == [folder.resolve()]
    # The backend starts from the mount's private copy, never the live folder.
    assert [path.name for path in launched] == [artifact.name]
    assert launched[0].resolve() != artifact.resolve()


def test_preview_assets_of_a_chosen_folder_serve_where_identity_headers_are_trusted(
    projects_root, tmp_path, monkeypatch, landlock_kernel
):
    """Where identity headers are trusted, each preview asset is checked
    against the caller's artifacts roots. A folder adopted before that was
    turned on keeps its row, so its mount still has to count as the caller's."""
    client = _client()
    _project, _folder, artifact = _adopted(client, tmp_path, "routes-assets")
    mounted = client.post("/api/v1/artifacts/preview-mount", json={"path": str(artifact / "index.html")})
    assert mounted.status_code == 200, mounted.text
    token = mounted.json()["token"]

    headers = _trust_identity_headers(monkeypatch)

    res = _client().get(f"/api/v1/artifacts/preview-asset/{token}/index.html", headers=headers)

    assert res.status_code == 200, res.text
    assert "hi" in res.text


def test_export_writes_beside_an_artifact_in_a_chosen_folder(projects_root, tmp_path):
    """Coverage, not a regression test: the id-addressed export resolves
    through the project row and already worked for a chosen folder."""
    client = _client()
    project, _folder, artifact = _adopted(
        client, tmp_path, "routes-export", extra={"primary": "report.md", "type": "document"}
    )
    (artifact / "report.md").write_text("# Quarterly\n\nNumbers.\n")

    res = client.post(
        f"/api/v1/artifacts/workspace/{project['id']}/{ARTIFACT_ID}/export", json={"format": "html"}
    )

    assert res.status_code == 200, res.text
    assert (artifact / res.json()["filename"]).is_file()


def _with_credential(monkeypatch) -> None:
    """A configured publish credential: without one these routes answer 400
    for every folder, chosen or allocated, before resolving the path."""
    monkeypatch.setattr(publish_service, "desktop_publish_credential", lambda: ("key", "https://4nton.ai"))
    monkeypatch.setattr(
        publish_service, "_resolve_publish_endpoint", lambda settings: ("https://4nton.ai", "key")
    )


def test_publish_resolves_an_artifact_in_a_chosen_folder(projects_root, tmp_path, monkeypatch):
    """The upload is stubbed; under test is that the artifact and its
    artifacts base resolve, which is where publish refused before."""
    seen = {}

    def _fake_publish(artifact, *, artifacts_base, api_key, publish_url, **kwargs):
        seen["artifact"] = Path(artifact)
        seen["base"] = Path(artifacts_base)
        return {"url": "https://4nton.ai/a/uuid-pub", "md5": "abc"}

    monkeypatch.setattr(publish_ep, "_publish", _fake_publish)
    _with_credential(monkeypatch)
    client = _client()
    _project, folder, artifact = _adopted(client, tmp_path, "routes-publish")
    primary = artifact / "index.html"

    res = client.post("/api/v1/publish/", json={"path": str(primary)})

    assert res.status_code == 200, res.text
    assert res.json()["url"] == "https://4nton.ai/a/uuid-pub"
    assert seen == {"artifact": primary.resolve(), "base": (folder / ".anton" / "artifacts").resolve()}


def test_update_republishes_an_artifact_in_a_chosen_folder(projects_root, tmp_path, monkeypatch):
    seen = {}

    def _fake_publish(artifact, *, artifacts_base, api_key, publish_url, access, **kwargs):
        seen["artifact"] = Path(artifact)
        return {"url": "https://4nton.ai/a/uuid-pub", "md5": "new"}

    monkeypatch.setattr(publish_service, "publish_artifact", _fake_publish)
    _with_credential(monkeypatch)
    client = _client()
    _project, _folder, artifact = _adopted(client, tmp_path, "routes-update")
    _published_record(artifact)
    primary = artifact / "index.html"

    res = client.post("/api/v1/publish/update", json={"path": str(primary)})

    assert res.status_code == 200, res.text
    assert seen == {"artifact": primary.resolve()}


def test_versions_lists_the_history_of_an_artifact_in_a_chosen_folder(
    projects_root, tmp_path, monkeypatch
):
    asked = []

    def _fake_list_versions(report_id, **kwargs):
        asked.append(report_id)
        return {"report_id": report_id, "current_md5": "v2", "versions": [{"md5": "v1"}, {"md5": "v2"}]}

    monkeypatch.setattr(anton_publisher, "list_versions", _fake_list_versions)
    _with_credential(monkeypatch)
    client = _client()
    _project, _folder, artifact = _adopted(client, tmp_path, "routes-versions")
    _published_record(artifact, "uuid-versions")

    res = client.get("/api/v1/publish/versions", params={"path": str(artifact / "index.html")})

    assert res.status_code == 200, res.text
    assert asked == ["uuid-versions"]
    assert [v["md5"] for v in res.json()["versions"]] == ["v2", "v1"]


def test_activate_rolls_back_an_artifact_in_a_chosen_folder(projects_root, tmp_path, monkeypatch):
    def _fake_activate(report_id, md5, **kwargs):
        return {"current_md5": md5, "view_url": f"https://4nton.ai/a/{report_id}"}

    monkeypatch.setattr(anton_publisher, "activate_version", _fake_activate)
    monkeypatch.setattr(published_page_ownership, "publication_owner", lambda *a, **kw: nullcontext())
    _with_credential(monkeypatch)
    client = _client()
    _project, _folder, artifact = _adopted(client, tmp_path, "routes-activate")
    _published_record(artifact, "uuid-activate")

    res = client.post(
        "/api/v1/publish/activate", json={"path": str(artifact / "index.html"), "md5": "v1"}
    )

    assert res.status_code == 200, res.text
    assert res.json()["url"] == "https://4nton.ai/a/uuid-activate"
    record = json.loads((artifact / ".published.json").read_text())
    assert record["index.html"]["last_md5"] == "v1"


def test_unpublish_resolves_an_artifact_in_a_chosen_folder(projects_root, tmp_path, monkeypatch):
    seen = {}

    def _fake_unpublish(artifact, *, artifacts_base, api_key, publish_url, **kwargs):
        seen["artifact"] = Path(artifact)
        return {"status": "ok"}

    monkeypatch.setattr(publish_ep, "_unpublish", _fake_unpublish)
    _with_credential(monkeypatch)
    client = _client()
    _project, _folder, artifact = _adopted(client, tmp_path, "routes-unpublish")
    _published_record(artifact)
    primary = artifact / "index.html"

    res = client.request("DELETE", "/api/v1/publish/", params={"path": str(primary)})

    assert res.status_code == 200, res.text
    assert seen == {"artifact": primary.resolve()}


def test_delete_by_path_removes_an_artifact_in_a_chosen_folder(projects_root, tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts_ep, "_delete_artifact", lambda artifact, **kw: shutil.rmtree(artifact))
    _with_credential(monkeypatch)
    client = _client()
    _project, _folder, artifact = _adopted(client, tmp_path, "routes-delete")

    res = client.request("DELETE", "/api/v1/artifacts/", params={"path": str(artifact)})

    assert res.status_code == 204, res.text
    assert not artifact.exists()


def _restricted_publication(artifact: Path) -> None:
    """Shared with restricted access, so the artifact's comments live in the cloud."""
    (artifact / ".published.json").write_text(
        json.dumps(
            {
                "index.html": {
                    "report_id": "uuid-restricted",
                    "url": "https://4nton.ai/a/uuid-restricted",
                    "published": True,
                    "mode": "restricted",
                    "lambda_artifact_key": f"artifact/{ARTIFACT_ID}",
                }
            }
        )
    )


@pytest.mark.parametrize("viewed", [False, True], ids=["unviewed", "viewed"])
@pytest.mark.parametrize("rows_readable", [True, False], ids=["rows", "rows-unreadable"])
def test_a_refresh_keeps_revisions_whose_comments_live_in_the_cloud_in_a_chosen_folder(
    projects_root, tmp_path, rows_readable, viewed
):
    """A scheduled refresh may replace an artifact's head revision only while
    its comments live in the local journal. With the chosen folder's row the
    publication is found; with the rows unreadable the revision is kept too.
    `viewed`: a viewer captured the refresh's write before the turn ended,
    which goes through a replacement of its own."""
    client = _client()
    _project, _folder, artifact = _adopted(client, tmp_path, f"routes-refresh-{rows_readable}-{viewed}")
    _restricted_publication(artifact)
    rows = asyncio.run(artifact_roots.adopted_rows_for(LOCAL_SCOPE)) if rows_readable else None

    def refresh(html: str) -> dict:
        (artifact / "index.html").write_text(html)
        if viewed:
            artifact_id, metadata = ensure_full_id(artifact)
            artifact_revisions.current_source(artifact, metadata, artifact_id)
        return artifact_revisions.capture_agent_revision(
            artifact, schedule_id="schedule-1", scope=LOCAL_SCOPE, adopted=rows
        )

    first = refresh("<p>first</p>")
    refresh("<p>second</p>")

    assert first["id"] in {revision["id"] for revision in artifact_revisions.list_revisions(artifact)}


def test_a_folder_outside_the_callers_projects_has_no_cloud_comments_route(projects_root, tmp_path):
    """The route is looked up inside the caller's own artifacts roots, so a
    publication record elsewhere on disk names no cloud thread."""
    client = _client()
    _project, _folder, artifact = _adopted(client, tmp_path, "routes-contained")
    stranger = _artifact_in(tmp_path / "Elsewhere", "dash")
    rows = asyncio.run(artifact_roots.adopted_rows_for(LOCAL_SCOPE))
    for folder in (artifact, stranger):
        _restricted_publication(folder)

    assert published_comments_route(str(artifact), scope=LOCAL_SCOPE, adopted=rows) == ("artifact", ARTIFACT_ID)
    assert published_comments_route(str(stranger), scope=LOCAL_SCOPE, adopted=rows) is None


@pytest.mark.parametrize(
    ("method", "url", "service_call", "body"),
    [
        ("GET", "/api/v1/publish/stats", "fetch_stats", None),
        ("PUT", "/api/v1/publish/stats/tracking", "set_tracking", {"enabled": True}),
        ("GET", "/api/v1/publish/stats/viewers/viewer-1", "fetch_viewer", None),
        ("DELETE", "/api/v1/publish/stats", "delete_stats", None),
    ],
    ids=["stats", "tracking", "viewer", "delete"],
)
def test_viewer_stats_reach_the_report_of_an_artifact_in_a_chosen_folder(
    projects_root, tmp_path, monkeypatch, method, url, service_call, body
):
    """The service call is stubbed and records the report id it was asked
    for: before, the path never resolved, so the panel showed no numbers."""
    asked = []
    monkeypatch.setattr(publish_ep, "_desktop_credential", lambda: ("key", "https://4nton.ai"))
    monkeypatch.setattr(
        artifact_stats, service_call, lambda *, report_id, **kwargs: asked.append(report_id) or {}
    )
    client = _client()
    _project, _folder, artifact = _adopted(client, tmp_path, f"routes-stats-{service_call}")
    _published_record(artifact, "uuid-stats")
    path = str(artifact / "index.html")

    if body is None:
        res = client.request(method, url, params={"path": path})
    else:
        res = client.request(method, url, json={"path": path, **body})

    assert res.status_code in (200, 204), res.text
    assert asked == ["uuid-stats"]


def test_the_datasource_check_answers_for_an_artifact_in_a_chosen_folder(projects_root, tmp_path):
    client = _client()
    _project, _folder, artifact = _adopted(client, tmp_path, "routes-datasources")

    res = client.get("/api/v1/publish/datasources", params={"path": str(artifact / "index.html")})

    assert res.status_code == 200, res.text
    assert res.json() == {"pending": []}


def test_the_publishable_list_includes_a_chosen_folder(projects_root, tmp_path):
    """The publish picker built its list from the scan, so a project in a
    chosen folder had nothing to offer."""
    client = _client()
    _project, _folder, artifact = _adopted(client, tmp_path, "routes-publishable")

    res = client.get("/api/v1/publish/")

    assert res.status_code == 200, res.text
    listed = [Path(a["path"]).resolve() for a in res.json()["artifacts"]]
    assert (artifact / "index.html").resolve() in listed


@pytest.mark.parametrize("route, reader", [("", "list_publishable"), ("versions", "_list_versions")])
def test_the_publish_reads_look_through_projects_off_the_event_loop(projects_root, monkeypatch, route, reader):
    """The first look at a chosen folder's .anton walks it, so on the event
    loop a large or slow folder held up every other request."""
    on_loop = []

    def read(*_args, **_kwargs):
        on_loop.append(on_the_event_loop())
        return {}

    monkeypatch.setattr(publish_ep, reader, read)

    res = _client().get(f"/api/v1/publish/{route}", params={"path": "dash/index.html"})

    assert res.status_code == 200, res.text
    assert on_loop == [False]


def test_the_project_path_list_is_not_empty_for_a_chosen_folder(projects_root, tmp_path):
    """Older desktop builds address the list by path. It answered 200 with an
    empty body, so the project read as having produced nothing."""
    client = _client()
    project, folder, _artifact = _adopted(client, tmp_path, "routes-bypath")

    res = client.get("/api/v1/artifacts/", params={"project_path": str(folder)})

    assert res.status_code == 200, res.text
    cards = res.json()
    assert [c["title"] for c in cards] == ["Adopted dashboard"]
    assert cards[0]["serveUrl"] == f"/api/v1/artifacts/serve/{project['name']}/dash/index.html"


def test_the_project_path_list_carries_the_row_name_not_the_basename(projects_root, tmp_path):
    """Adopting a folder whose basename is taken gives a row name that differs
    from it; the serve URL follows the row, while the request still matches
    the folder by its basename."""
    client = _client()
    taken = client.post("/api/v1/projects/", json={"name": "routes-clash"})
    assert taken.status_code == 201, taken.text
    folder = tmp_path / "elsewhere" / "routes-clash"
    folder.mkdir(parents=True)
    _artifact_in(folder)
    project = _adopt(client, folder, "routes-clash-2")
    assert project["name"] != folder.name

    res = client.get("/api/v1/artifacts/", params={"project_path": str(folder)})

    assert res.status_code == 200, res.text
    cards = res.json()
    assert len(cards) == 1
    assert cards[0]["serveUrl"] == f"/api/v1/artifacts/serve/{project['name']}/dash/index.html"


def test_search_finds_an_artifact_in_a_chosen_folder(projects_root, tmp_path):
    client = _client()
    _adopted(client, tmp_path, "routes-search")

    res = client.get("/api/v1/search", params={"q": "Adopted dashboard"})

    assert res.status_code == 200, res.text
    titles = [hit["title"] for hit in res.json()["results"] if hit["type"] == "artifact"]
    assert titles == ["Adopted dashboard"]


def test_comments_resolve_an_artifact_in_a_chosen_folder(projects_root, tmp_path):
    """The local journal finds the artifact folder to keep its threads, and
    refused a chosen folder with a 404 that read as a missing artifact."""
    client = _client()
    comment_artifact_id = "cccccccc-cccc-4ccc-8ccc-cccccccccc02"
    _project, _folder, artifact = _adopted(
        client, tmp_path, "routes-comments", slug="notes", artifact_id=comment_artifact_id
    )

    # "artifact" is the canonical desktop namespace; anything else proxies out.
    url = f"/api/v1/artifact-comments/artifact/{comment_artifact_id}/threads"
    created = client.post(url, json={"text": "Check the totals"})
    listed = client.get(url)

    assert created.status_code == 200, created.text
    assert listed.status_code == 200, listed.text
    journal = json.loads((artifact / ".revisions" / "comments.json").read_text())
    assert [thread["payload"]["text"] for thread in journal] == ["Check the totals"]


def test_the_comments_stream_opens_for_an_artifact_in_a_chosen_folder(projects_root, tmp_path):
    """The handler is called directly: the stream never ends, so a test client
    would wait on it. Unresolved, it answered 404."""
    client = _client()
    comment_artifact_id = "cccccccc-cccc-4ccc-8ccc-cccccccccc05"
    _adopted(client, tmp_path, "routes-comments-stream", slug="notes", artifact_id=comment_artifact_id)
    rows = asyncio.run(artifact_roots.adopted_rows_for(LOCAL_SCOPE))

    res = asyncio.run(comments_ep.comments_stream("artifact", comment_artifact_id, None, LOCAL_SCOPE, rows))

    assert res.status_code == 200
    assert res.media_type == "text/event-stream"


def test_comments_on_a_restricted_publication_in_a_chosen_folder_go_to_the_cloud(
    projects_root, tmp_path, monkeypatch
):
    """The publication record decides the route. Unread, a chosen folder's
    threads silently land in the local journal instead of the cloud thread
    the published page shows."""
    client = _client()
    comment_artifact_id = "cccccccc-cccc-4ccc-8ccc-cccccccccc04"
    _project, _folder, artifact = _adopted(
        client, tmp_path, "routes-comments-cloud", slug="notes", artifact_id=comment_artifact_id
    )
    (artifact / ".published.json").write_text(
        json.dumps(
            {
                "index.html": {
                    "report_id": "c675003f",
                    "url": "https://view.dev.mindshub.ai/view/b9996ebec/c675003f",
                    "published": True,
                    "mode": "restricted",
                }
            }
        )
    )
    forwarded: list[tuple[str, str, str]] = []

    async def _forward(request, user_dir, report_id, subpath):
        forwarded.append((user_dir, report_id, subpath))
        return JSONResponse([])

    monkeypatch.setattr(comments_ep, "forward_comments_rest", _forward)

    res = client.get(f"/api/v1/artifact-comments/artifact/{comment_artifact_id}/threads")

    assert res.status_code == 200, res.text
    assert forwarded == [("b9996ebec", "c675003f", "threads")]


class _ToolSession:
    """What the publish tool reads from the agent's session: its workspace."""

    def __init__(self, base: Path) -> None:
        self._workspace = SimpleNamespace(base=str(base), artifacts_dir=base / ".anton" / "artifacts")


def test_the_agent_publish_tool_publishes_from_a_chosen_folder(projects_root, tmp_path, monkeypatch):
    """Not a route, but the same refusal: the agent could not publish the
    artifact it had just written into the user's own folder."""
    seen = {}

    def _fake_publish(artifact, *, artifacts_base, api_key, publish_url, **kwargs):
        seen["artifact"] = Path(artifact)
        seen["base"] = Path(artifacts_base)
        return {"url": "https://4nton.ai/a/uuid-tool", "result": {"report_id": "uuid-tool"}}

    monkeypatch.setattr(publish_service, "publish_artifact", _fake_publish)
    monkeypatch.setattr(publish_service, "desktop_publish_credential", lambda: ("key", "https://4nton.ai"))
    client = _client()
    _project, folder, artifact = _adopted(client, tmp_path, "routes-agent-tool")
    primary = artifact / "index.html"

    out = asyncio.run(
        agent_tools._cowork_publish_or_preview(
            _ToolSession(folder),
            {"file_path": str(primary), "action": "publish", "title": "Dash", "access_mode": "public"},
        )
    )

    assert "https://4nton.ai/a/uuid-tool" in getattr(out, "content", str(out))
    assert seen == {"artifact": primary.resolve(), "base": (folder / ".anton" / "artifacts").resolve()}


def test_the_agent_publish_tool_reads_the_publication_of_a_chosen_folder(
    projects_root, tmp_path, monkeypatch
):
    """Asked, it reports the live link; re-publishing with no access fields
    keeps the password the page has. Unresolved, it reported the page as
    never published and re-published it without its password."""
    seen = {}

    def _fake_publish(artifact, *, artifacts_base, api_key, publish_url, access=None, **kwargs):
        seen["access"] = access
        return {"url": "https://4nton.ai/a/uuid-pw", "result": {"report_id": "uuid-pw"}}

    monkeypatch.setattr(publish_service, "publish_artifact", _fake_publish)
    monkeypatch.setattr(publish_service, "desktop_publish_credential", lambda: ("key", "https://4nton.ai"))
    client = _client()
    _project, folder, artifact = _adopted(client, tmp_path, "routes-agent-password")
    (artifact / ".published.json").write_text(
        json.dumps(
            {
                "index.html": {
                    "report_id": "uuid-pw",
                    "url": "https://4nton.ai/a/uuid-pw",
                    "published": True,
                    "mode": "password",
                    "access_password": "synthetic-pw",
                    "last_md5": "x",
                    "published_mtime": 1,
                }
            }
        )
    )
    primary = str(artifact / "index.html")

    asked = asyncio.run(
        agent_tools._cowork_publish_or_preview(
            _ToolSession(folder), {"file_path": primary, "action": "ask", "title": "Dash"}
        )
    )
    asyncio.run(
        agent_tools._cowork_publish_or_preview(
            _ToolSession(folder), {"file_path": primary, "action": "publish", "title": "Dash"}
        )
    )

    assert "already published at https://4nton.ai/a/uuid-pw" in getattr(asked, "content", str(asked))
    assert seen["access"].mode == "password"


@pytest.mark.parametrize("action, reads", [("ask", 2), ("publish", 1)])
def test_the_agent_publish_tool_reads_the_publication_off_the_event_loop(
    projects_root, tmp_path, monkeypatch, action, reads
):
    """The tool runs on the event loop, and each read may walk the chosen
    folder's .anton."""
    client = _client()
    _project, folder, artifact = _adopted(client, tmp_path, f"routes-agent-loop-{action}")
    on_loop = []

    def read(raw_path, adopted):
        on_loop.append(on_the_event_loop())
        return {"mode": "website", "published": True, "url": "https://4nton.ai/a/site"}

    monkeypatch.setattr(agent_tools, "_published_state", read)
    monkeypatch.setattr(agent_tools, "_published_owner_state", read)

    asyncio.run(
        agent_tools._cowork_publish_or_preview(
            _ToolSession(folder), {"file_path": str(artifact / "index.html"), "action": action, "title": "Dash"}
        )
    )

    assert on_loop == [False] * reads


def test_the_agent_share_tool_keeps_the_people_of_a_chosen_folders_page(projects_root, tmp_path):
    """The tool saves the current people plus the new ones. Unresolved, the
    page read as not shared, so adding one person dropped everyone else."""
    client = _client()
    _project, folder, artifact = _adopted(client, tmp_path, "routes-agent-share")
    (artifact / ".published.json").write_text(
        json.dumps(
            {
                "index.html": {
                    "report_id": "uuid-share",
                    "url": "https://4nton.ai/a/uuid-share",
                    "published": True,
                    "mode": "restricted",
                    "emails": ["pat@client.example"],
                }
            }
        )
    )

    current = asyncio.run(DesktopShareBackend(_ToolSession(folder)).current(str(artifact / "index.html")))

    assert current.mode == "restricted"
    assert current.emails == ["pat@client.example"]
    assert current.url == "https://4nton.ai/a/uuid-share"


def test_a_share_from_a_chosen_folder_answers_its_link_without_reading_after_the_publish(
    projects_root, tmp_path, monkeypatch
):
    """Once the page is live, a database read that failed would answer that
    nothing was shared."""
    client = _client()
    _project, folder, artifact = _adopted(client, tmp_path, "routes-agent-share-save")
    primary = artifact / "index.html"
    rows = asyncio.run(artifact_roots.adopted_rows_for(LOCAL_SCOPE))
    published = False

    async def rows_before_the_publish():
        assert not published, "the rows were read after the publish"
        return rows

    async def publish(session, tc_input):
        nonlocal published
        published = True
        _published_record(artifact, "uuid-saved", mode="restricted")
        return SimpleNamespace(ok=True)

    monkeypatch.setattr(agent_tools, "_turn_adopted_rows", rows_before_the_publish)
    monkeypatch.setattr(agent_tools, "_cowork_publish_or_preview", publish)
    plan = SharePlan(
        access=ArtifactAccessRequest(mode="restricted", allowed_emails=["pat@client.example"]),
        members={}, outside=["pat@client.example"], org_added=False, notify=False,
    )

    answer = asyncio.run(
        DesktopShareBackend(_ToolSession(folder)).save(str(primary), CurrentAccess(title="Dash", mode=None), plan)
    )

    assert "https://4nton.ai/a/uuid-saved" in answer


def test_an_unbound_turn_reads_no_operator_rows_where_identity_headers_are_trusted(
    projects_root, monkeypatch
):
    """There LOCAL_SCOPE is the operator view of every person's rows, so a
    turn with no bound scope must not read through it."""
    async def no_database(fn, *, scope):
        raise AssertionError("an unbound turn read rows under the operator view")

    monkeypatch.setattr(artifact_roots, "run_db", no_database)
    monkeypatch.setenv("COWORK_TRUST_IDENTITY_HEADERS", "true")
    get_app_settings.cache_clear()

    assert asyncio.run(agent_tools._turn_adopted_rows()) == ()
