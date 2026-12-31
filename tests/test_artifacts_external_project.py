"""Artifact discovery for a project pointed at a folder the user chose.

The desktop scan only sees direct children of the projects root, so an adopted
folder is invisible to it: the agent writes artifacts into the user's own
folder and they then disappear from the artifact list and do not serve.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest
from pydantic import BaseModel
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

from cowork.db.personal_resources import PersonalResource
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession, TenantScope
from cowork.models.project import Project
import cowork.services.artifact_roots as artifact_roots
from cowork.services.artifact_roots import ProjectRow, adopted_rows_for, desktop_adopted_rows
from cowork.services.artifacts import resolve_artifact_path
from cowork.services.projects import (
    GENERAL_PROJECT,
    GENERAL_PROJECT_ID,
    ProjectService,
)
from _linked_folders import SECRET, LoggedRefusal, linked_folder_refusals, replace_with_link

pytestmark = pytest.mark.usefixtures("cleanup_tmp_projects")


@pytest.fixture()
def projects_root(tmp_path, monkeypatch):
    root = tmp_path / "projects"
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(root))
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path))
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    from cowork.common.settings.app_settings import get_app_settings

    get_app_settings.cache_clear()
    yield root
    get_app_settings.cache_clear()


@pytest.fixture()
def engine(projects_root):
    eng = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    SQLModel.metadata.create_all(eng)
    with Session(eng) as seed:
        seed.add(
            Project(
                id=GENERAL_PROJECT_ID,
                name=GENERAL_PROJECT,
                path=str(projects_root / "general"),
                is_active=True,
            )
        )
        seed.commit()
    return eng


def _scoped(engine) -> ScopedSession:
    return ScopedSession(Session(engine), LOCAL_SCOPE)


def _artifacts_dir(folder: Path) -> Path:
    target = folder / ".anton" / "artifacts"
    target.mkdir(parents=True)
    return target


# -- discovery ---------------------------------------------------------------


def test_an_adopted_folder_is_a_discoverable_artifacts_source(engine, tmp_path):
    from cowork.services.artifact_roots import artifacts_sources_for_scope

    folder = tmp_path / "Documents" / "notes"
    folder.mkdir(parents=True)
    base = _artifacts_dir(folder)
    svc = ProjectService(_scoped(engine))
    svc.create_project("notes", path=folder)

    session = _scoped(engine)
    bases = {Path(s.base).resolve() for s in artifacts_sources_for_scope(session)}
    assert base.resolve() in bases


def test_the_source_carries_the_row_name_not_the_folder_basename(engine, tmp_path):
    """The project's name is what the user typed, not the folder's basename,
    so the two differ whenever they name the project something else. The scan
    reports the basename, which addresses the wrong project."""
    from cowork.services.artifact_roots import artifacts_sources_for_scope

    folder = tmp_path / "notes"
    folder.mkdir()
    base = _artifacts_dir(folder)
    adopting = ProjectService(_scoped(engine))
    project = adopting.create_project("Reports", path=folder)
    assert project.name != folder.name

    session = _scoped(engine)
    match = next(
        s
        for s in artifacts_sources_for_scope(session)
        if Path(s.base).resolve() == base.resolve()
    )
    assert match.project_name == project.name


def test_an_adopted_folder_without_an_artifacts_dir_is_not_a_source(engine, tmp_path):
    from cowork.services.artifact_roots import artifacts_sources_for_scope

    folder = tmp_path / "plain"
    folder.mkdir()
    svc = ProjectService(_scoped(engine))
    svc.create_project("plain", path=folder)

    session = _scoped(engine)
    anchors = {Path(s.trusted_anchor).resolve() for s in artifacts_sources_for_scope(session)}
    assert folder.resolve() not in anchors


def test_an_in_root_project_is_still_found_by_the_scan(engine):
    """The scan is unchanged; adopted folders are added to it, not swapped in."""
    from cowork.services.artifact_roots import artifacts_sources_for_scope

    svc = ProjectService(_scoped(engine))
    project = svc.create_project("reports")
    base = _artifacts_dir(Path(project.path))

    session = _scoped(engine)
    bases = {Path(s.base).resolve() for s in artifacts_sources_for_scope(session)}
    assert base.resolve() in bases


def _adopted_page(engine, folder: Path, name: str) -> tuple[tuple[ProjectRow, ...], Path]:
    """Adopt `folder` as project `name` with one artifact page in it, and
    return the caller's adopted rows and that page."""
    folder.mkdir(parents=True)
    page = _artifacts_dir(folder) / "dash" / "index.html"
    page.parent.mkdir()
    page.write_text("<p>adopted</p>")
    ProjectService(_scoped(engine)).create_project(name, path=folder)
    return desktop_adopted_rows(_scoped(engine)), page


def test_the_adopted_rows_name_only_folders_the_user_chose(engine, tmp_path):
    ProjectService(_scoped(engine)).create_project("allocated")
    rows, _page = _adopted_page(engine, tmp_path / "Documents" / "notes", "Reports")

    assert [(row.name, row.external) for row in rows] == [("Reports", True)]


def test_a_path_in_an_adopted_folder_resolves_only_with_its_row(engine, tmp_path):
    rows, page = _adopted_page(engine, tmp_path / "Documents" / "notes", "notes")

    with pytest.raises(FileNotFoundError):
        resolve_artifact_path(str(page), scope=LOCAL_SCOPE)
    assert resolve_artifact_path(str(page), scope=LOCAL_SCOPE, adopted=rows) == page.resolve()


def test_a_relative_path_in_both_kinds_of_folder_is_ambiguous(engine, tmp_path):
    """Accepted behavior change: a relative path that named one allocated
    project's file is refused once a chosen folder holds the same path."""
    svc = ProjectService(_scoped(engine))
    allocated = svc.create_project("dashboards")
    allocated_page = _artifacts_dir(Path(allocated.path)) / "dash" / "index.html"
    allocated_page.parent.mkdir()
    allocated_page.write_text("<p>allocated</p>")
    rows, _page = _adopted_page(engine, tmp_path / "Documents" / "notes", "notes")

    assert resolve_artifact_path("dash/index.html", scope=LOCAL_SCOPE) == allocated_page.resolve()
    with pytest.raises(ValueError, match="multiple project artifact roots"):
        resolve_artifact_path("dash/index.html", scope=LOCAL_SCOPE, adopted=rows)


@pytest.mark.parametrize(
    "scope",
    [
        TenantScope(org_mode=True, org_id="org-a", user_id="sub-a"),
        TenantScope(
            org_id="partition-a",
            user_id="sub-a",
            personal=True,
            personal_resources=frozenset({PersonalResource.PROJECTS}),
        ),
    ],
    ids=["org", "projects-partition"],
)
def test_no_rows_are_read_where_no_folder_can_be_adopted(scope, monkeypatch):
    async def no_database(fn, *, scope):
        raise AssertionError("adopted rows were read from the database")

    monkeypatch.setattr(artifact_roots, "run_db", no_database)
    assert asyncio.run(adopted_rows_for(scope)) == ()


def test_the_desktop_reads_its_adopted_rows_in_a_database_unit(monkeypatch):
    units = []

    async def database_unit(fn, *, scope):
        units.append((fn, scope))
        return ()

    monkeypatch.setattr(artifact_roots, "run_db", database_unit)
    asyncio.run(adopted_rows_for(LOCAL_SCOPE))
    assert units == [(desktop_adopted_rows, LOCAL_SCOPE)]


# -- serving -----------------------------------------------------------------


def test_the_serve_url_uses_the_row_name(projects_root, tmp_path):
    from cowork.services.artifacts import serve_url_for

    base = _artifacts_dir(tmp_path / "notes")
    (base / "report").mkdir()
    target = base / "report" / "index.html"
    target.write_text("<p>x</p>")

    url = serve_url_for(target, artifacts_base=base, project_name="notes-2", scope=LOCAL_SCOPE)
    assert url == "/api/v1/artifacts/serve/notes-2/report/index.html"


def test_the_serve_route_resolves_an_adopted_folder(engine, tmp_path):
    from cowork.services.artifacts import _project_artifacts_base

    folder = tmp_path / "Documents" / "notes"
    folder.mkdir(parents=True)
    base = _artifacts_dir(folder)
    svc = ProjectService(_scoped(engine))
    project = svc.create_project("notes", path=folder)

    session = _scoped(engine)
    resolved = _project_artifacts_base(project.name, session)
    assert resolved is not None
    assert resolved.resolve() == base.resolve()


def test_an_unknown_project_name_resolves_to_nothing(engine):
    from cowork.services.artifacts import _project_artifacts_base

    session = _scoped(engine)
    assert _project_artifacts_base("no-such-project", session) is None


def test_a_traversal_attempt_still_resolves_to_nothing(engine):
    from cowork.services.artifacts import _project_artifacts_base

    session = _scoped(engine)
    for attempt in ["..", ".", "a/b", "a\\b", ""]:
        assert _project_artifacts_base(attempt, session) is None


def test_a_listed_card_from_an_adopted_folder_serves_under_the_row_name(
    engine, tmp_path
):
    """End to end: the agent writes into the user's folder, and the card the
    grid renders carries a serve URL addressed by the project's row name."""
    import json

    from cowork.services.artifact_roots import artifacts_sources_for_scope
    from cowork.services.artifacts import list_artifacts

    folder = tmp_path / "notes"
    folder.mkdir()
    base = _artifacts_dir(folder)
    adopting = ProjectService(_scoped(engine))
    project = adopting.create_project("Reports", path=folder)

    artifact = base / "dash"
    artifact.mkdir()
    (artifact / "index.html").write_text("<html></html>")
    (artifact / "metadata.json").write_text(
        json.dumps(
            {
                "id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                "slug": "dash",
                "name": "Dashboard",
                "primary": "index.html",
                "type": "html-app",
            }
        )
    )

    session = _scoped(engine)
    cards = [card.to_json() for card in list_artifacts(artifacts_sources_for_scope(session))]
    card = next(c for c in cards if c["title"] == "Dashboard")
    assert card["serveUrl"] == (
        f"/api/v1/artifacts/serve/{project.name}/dash/index.html"
    )
    assert project.name != folder.name


def test_the_artifacts_route_lists_an_adopted_folder(projects_root, tmp_path):
    """Through HTTP, not through the resolver. The unit tests above passed
    while the route's local branch still called the filesystem scan
    directly, so none of this was reachable from the route.
    """
    import json

    from fastapi.testclient import TestClient

    from cowork.server import create_app

    folder = tmp_path / "Documents" / "notes"
    folder.mkdir(parents=True)
    artifact = folder / ".anton" / "artifacts" / "dash"
    artifact.mkdir(parents=True)
    (artifact / "index.html").write_text("<html></html>")
    (artifact / "metadata.json").write_text(
        json.dumps(
            {
                "id": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb",
                "slug": "dash",
                "name": "Adopted dashboard",
                "primary": "index.html",
                "type": "html-app",
            }
        )
    )

    # base_url sets scope["server"], which the chosen-folder gate reads.
    client = TestClient(
        create_app(), base_url="http://127.0.0.1:26866", client=("127.0.0.1", 54321)
    )
    created = client.post(
        "/api/v1/projects/",
        json={"name": "adopted-dash-project", "path": str(folder)},
    )
    assert created.status_code == 201, created.text
    project_name = created.json()["name"]
    project_id = created.json()["id"]

    unfiltered = client.get("/api/v1/artifacts/")
    assert unfiltered.status_code == 200, unfiltered.text
    card = next(
        c for c in unfiltered.json() if c["title"] == "Adopted dashboard"
    )
    assert card["serveUrl"] == f"/api/v1/artifacts/serve/{project_name}/dash/index.html"

    # The rail addresses artifacts by project id, which is a different
    # resolver, and it must agree.
    by_id = client.get(f"/api/v1/artifacts/?project_id={project_id}")
    assert by_id.status_code == 200, by_id.text
    by_id_card = next(
        c for c in by_id.json() if c["title"] == "Adopted dashboard"
    )
    assert by_id_card["serveUrl"] == card["serveUrl"]

    served = client.get(card["serveUrl"])
    assert served.status_code == 200, served.text
    # Every HTML preview now carries the storage shim (see preview_html.py);
    # this route is not what's under test here, only that it resolves at all.
    assert "anton-preview" in served.text


# -- serving through links and stale rows ------------------------------------


def _local_client():
    from fastapi.testclient import TestClient

    from cowork.server import create_app

    # base_url sets scope["server"], which the chosen-folder gate reads.
    return TestClient(
        create_app(), base_url="http://127.0.0.1:26866", client=("127.0.0.1", 54321)
    )


class _Adopted(BaseModel):
    id: str
    name: str


def _adopt(client, folder: Path, name: str) -> _Adopted:
    created = client.post("/api/v1/projects/", json={"name": name, "path": str(folder)})
    assert created.status_code == 201, created.text
    return _Adopted.model_validate(created.json())


def test_serve_refuses_an_adopted_folders_artifacts_linked_to_its_anton(projects_root, tmp_path, caplog):
    folder = tmp_path / "Documents" / "notes"
    (folder / ".anton").mkdir(parents=True)
    (folder / ".anton" / ".env").write_text(SECRET)
    client = _local_client()
    adopted = _adopt(client, folder, "linked-artifacts")
    replace_with_link(folder / ".anton" / "artifacts", folder / ".anton")

    with caplog.at_level("WARNING", logger="cowork.services.artifacts"):
        served = client.get(f"/api/v1/artifacts/serve/{adopted.name}/.env")

    assert SECRET not in served.text, (served.status_code, served.text[:200])
    assert served.status_code == 404
    assert linked_folder_refusals(caplog.records) == [
        LoggedRefusal(event="artifact_folder_refused", reason="linked_folder", project_id=adopted.id)
    ]


def test_serve_refuses_an_adopted_folders_anton_linked_elsewhere(projects_root, tmp_path):
    folder = tmp_path / "Documents" / "notes"
    folder.mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    page = elsewhere / "artifacts" / "dash" / "index.html"
    page.parent.mkdir(parents=True)
    page.write_text("<html>outside the project</html>")
    client = _local_client()
    name = _adopt(client, folder, "linked-anton").name
    replace_with_link(folder / ".anton", elsewhere)

    served = client.get(f"/api/v1/artifacts/serve/{name}/dash/index.html")

    assert "outside the project" not in served.text, (served.status_code, served.text[:200])
    assert served.status_code == 404


@pytest.mark.parametrize(
    "folder_state",
    [
        "no-artifacts",
        "dangling-link",
        pytest.param(
            "unreadable-parent",
            marks=pytest.mark.skipif(
                os.name == "nt" or os.geteuid() == 0, reason="POSIX modes, enforced for non-root"
            ),
        ),
    ],
)
def test_serve_does_not_take_a_root_folder_of_the_same_name_for_an_adopted_project(
    projects_root, tmp_path, folder_state, caplog
):
    """The scan lists every directory in the projects root, so falling through
    to it would serve a leftover folder under the adopted project's name. A
    dangling link at the adopted folder's path is not a stale row either, nor
    is a folder whose parent lstat can't read. None of these is a linked
    `.anton`, so none logs the linked-folder warning."""
    import shutil

    folder = tmp_path / "Documents" / "notes"
    folder.mkdir(parents=True)
    client = _local_client()
    name = _adopt(client, folder, "same-name").name
    if folder_state == "dangling-link":
        shutil.rmtree(folder)
        folder.symlink_to(tmp_path / "nowhere", target_is_directory=True)
    else:
        shutil.rmtree(folder / ".anton", ignore_errors=True)
    page = projects_root / name / ".anton" / "artifacts" / "dash" / "index.html"
    page.parent.mkdir(parents=True)
    page.write_text("<html>leftover in the root</html>")
    if folder_state == "unreadable-parent":
        folder.parent.chmod(0)
    try:
        with caplog.at_level("WARNING", logger="cowork.services.artifacts"):
            served = client.get(f"/api/v1/artifacts/serve/{name}/dash/index.html")
    finally:
        folder.parent.chmod(0o755)

    assert "leftover in the root" not in served.text, (served.status_code, served.text[:200])
    assert served.status_code == 404
    assert linked_folder_refusals(caplog.records) == []


def test_serve_reads_an_adopted_folder_reached_through_a_link(projects_root, tmp_path):
    """Only `.anton` and `.anton/artifacts` must be real directories; the
    adopted folder itself may be an alias. Adoption stores the resolved
    path, so the folder moves after it and a link takes its stored place."""
    import shutil

    stored = tmp_path / "Documents" / "notes"
    page = stored / ".anton" / "artifacts" / "dash" / "index.html"
    page.parent.mkdir(parents=True)
    page.write_text("<html>through the alias</html>")
    client = _local_client()
    name = _adopt(client, stored, "aliased").name
    real = tmp_path / "real" / "notes"
    real.parent.mkdir(parents=True)
    shutil.move(stored, real)
    stored.symlink_to(real, target_is_directory=True)

    served = client.get(f"/api/v1/artifacts/serve/{name}/dash/index.html")

    assert served.status_code == 200, served.text
    assert "through the alias" in served.text


def test_serve_finds_a_stale_rows_project_in_the_projects_root(projects_root, tmp_path):
    """A row created before the projects root moved points at a folder that is
    gone; the project now lives under the new root, where the scan finds it.
    Passes before the fix too: a regression guard."""
    import shutil

    folder = tmp_path / "old-root" / "moved"
    folder.mkdir(parents=True)
    client = _local_client()
    name = _adopt(client, folder, "moved").name
    shutil.rmtree(folder)
    page = projects_root / name / ".anton" / "artifacts" / "dash" / "index.html"
    page.parent.mkdir(parents=True)
    page.write_text("<html>moved with the root</html>")

    served = client.get(f"/api/v1/artifacts/serve/{name}/dash/index.html")

    assert served.status_code == 200, served.text
    assert "moved with the root" in served.text


async def test_preview_mount_uses_the_adopted_project_for_its_backend(engine, tmp_path, monkeypatch):
    from starlette.requests import Request
    from cowork.api.v1.endpoints import artifacts as routes
    from cowork.services import artifacts

    folder = tmp_path / "Sales QA"
    folder.mkdir()
    session = _scoped(engine)
    ProjectService(session).create_project("Sales report", path=folder)
    artifact = _artifacts_dir(folder) / "summary"
    primary = artifact / "static" / "index.html"
    primary.parent.mkdir(parents=True)
    primary.write_text("<p>Sales</p>")
    (artifact / "metadata.json").write_text('{"port": 12345}')

    async def query(fn, *, scope):
        assert scope == session.scope
        return fn(session)

    async def launch(root, *, project_root, scope, snapshot):
        assert project_root == folder.resolve()
        assert root == snapshot.root
        assert root.name == "summary"
        assert scope == session.scope
        return artifacts.BackendStatus(True, "launched", 23456)

    monkeypatch.setattr(routes, "run_db", query)
    monkeypatch.setattr(artifacts, "_launch_backend_locked", launch)
    request = Request({"type": "http", "scheme": "http", "server": ("localhost", 8000),
                       "path": "/", "headers": [], "query_string": b""})
    result = await routes.preview_mount_endpoint(routes._PathBody(path=str(primary)), request, session.scope)
    assert result["kind"] == "proxy"
    assert result["backendRunning"]
    assert result["artifactDir"] == str(artifact)


def test_adopted_preview_requires_a_registered_real_file(engine, tmp_path):
    from cowork.api.v1.endpoints.artifacts import _adopted_preview_file
    from cowork.services.artifact_roots import plan_scope_roots

    project = tmp_path / "reports"
    project.mkdir()
    session = _scoped(engine)
    ProjectService(session).create_project("reports", path=project)
    base = _artifacts_dir(project)
    outside = _artifacts_dir(tmp_path / "unregistered") / "index.html"
    outside.write_text("other")
    (base / "linked.html").symlink_to(outside)
    plan = plan_scope_roots(session)
    assert _adopted_preview_file(str(outside), plan) is None
    assert _adopted_preview_file(str(base / "linked.html"), plan) is None


async def test_adopted_preview_refuses_replaced_directory(engine, tmp_path, monkeypatch):
    from fastapi import HTTPException
    from starlette.requests import Request
    from cowork.api.v1.endpoints import artifacts as routes
    from cowork.services import artifacts

    project = tmp_path / "Sales QA"
    project.mkdir()
    session = _scoped(engine)
    ProjectService(session).create_project("Sales report", path=project)
    artifact = _artifacts_dir(project) / "report"
    artifact.mkdir()
    primary = artifact / "index.html"
    primary.write_text("original")

    async def query(fn, *, scope):
        return fn(session)

    monkeypatch.setattr(routes, "run_db", query)
    request = Request({"type": "http", "path": "/", "headers": [], "query_string": b""})
    mount = await routes.preview_mount_endpoint(routes._PathBody(path=str(primary)), request, session.scope)
    token = mount["token"]
    assert artifacts.preview_mount_for(token, scope=session.scope) is not None

    artifact.rename(artifact.with_name("archived"))
    artifact.mkdir()
    primary.write_text("replacement")

    with pytest.raises(HTTPException) as refused:
        await routes.preview_asset(token, primary.name, request, session.scope)
    assert refused.value.status_code == 404


def test_adopted_preview_refuses_replacement_between_lookup_and_mount(engine, tmp_path):
    from cowork.api.v1.endpoints.artifacts import _adopted_preview_file
    from cowork.services.adopted_preview import PreviewSnapshot
    from cowork.services.artifact_roots import plan_scope_roots

    project = tmp_path / "Sales QA"
    project.mkdir()
    session = _scoped(engine)
    ProjectService(session).create_project("Sales report", path=project)
    artifact = _artifacts_dir(project) / "report"
    artifact.mkdir()
    primary = artifact / "index.html"
    primary.write_text("original")
    selection = _adopted_preview_file(str(primary), plan_scope_roots(session))
    assert selection is not None

    artifact.rename(artifact.with_name("archived"))
    artifact.mkdir()
    primary.write_text("replacement")
    with pytest.raises(FileNotFoundError):
        PreviewSnapshot.create(selection)


async def test_adopted_preview_cold_starts_and_serves_over_proxy(engine, tmp_path, monkeypatch):
    import asyncio
    import socket
    import sys

    import httpx
    from starlette.requests import Request
    from cowork.api.v1.endpoints import artifacts as routes
    from cowork.common.settings.app_settings import get_app_settings
    from cowork.services import artifacts, preview_proxy
    from cowork.services import scratchpad_runtime
    from cowork.desktop_sandbox import desktop_sandbox_on


    project = tmp_path / "Existing Sales"
    project.mkdir()
    session = _scoped(engine)
    ProjectService(session).create_project("Existing Sales", path=project)
    folder = _artifacts_dir(project) / "report"
    folder.mkdir()
    entry = folder / "index.html"
    entry.write_text("<html><body>Cold-start sales total 42</body></html>")
    (folder / "requirements.txt").write_text("# Standard library only\n")
    (folder / "backend.py").write_text(
        "import argparse\n"
        "from http.server import HTTPServer, SimpleHTTPRequestHandler\n"
        "parser = argparse.ArgumentParser()\n"
        "parser.add_argument('--port', type=int, required=True)\n"
        "HTTPServer(('127.0.0.1', parser.parse_args().port), SimpleHTTPRequestHandler).serve_forever()\n"
    )

    async def query(fn, *, scope):
        return fn(session)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    request = Request({"type": "http", "scheme": "http", "method": "GET", "path": "/",
                       "server": ("localhost", 8000), "headers": [], "query_string": b""}, receive)
    monkeypatch.setattr(routes, "run_db", query)
    monkeypatch.setattr(scratchpad_runtime, "_pads", {})
    monkeypatch.setattr(scratchpad_runtime, "_resolve_pad_settings",
                        lambda: scratchpad_runtime._PadSettings(("", "", "", ""), ""))
    monkeypatch.setenv("COWORK_DESKTOP_SANDBOX", "on")
    get_app_settings.cache_clear()
    if sys.platform in ("darwin", "win32"):
        assert desktop_sandbox_on()
    async with httpx.AsyncClient(trust_env=False) as client:
        monkeypatch.setattr(preview_proxy, "get_proxy_client", lambda: client)
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            stale_port = reserved.getsockname()[1]
            (folder / "metadata.json").write_text(f'{{"port": {stale_port}}}')
            try:
                result = await routes.preview_mount_endpoint(routes._PathBody(path=str(entry)), request, session.scope)
                assert result["backendRunning"], result["launchError"]
                assert result["port"] != stale_port
                response = await preview_proxy.proxy_artifact_request(result["token"], "", request, scope=session.scope)
                assert response.status_code == 200
                assert b"Cold-start sales total 42" in response.body
                again = await routes.preview_mount_endpoint(routes._PathBody(path=str(entry)), request, session.scope)
                assert again["port"] == result["port"]
                folder.rename(folder.with_name("archived"))
                folder.mkdir()
                response = await preview_proxy.proxy_artifact_request(result["token"], "", request, scope=session.scope)
                assert response.status_code == 404
            finally:
                process = artifacts._LAUNCHED_BACKENDS.get(str(project), {}).get("report", {}).get("proc")
                artifacts.stop_project_backends(project)
                if process is not None:
                    await asyncio.wait_for(process.wait(), timeout=10)
                get_app_settings.cache_clear()
