"""HTTP body limits at the upload routes, including their storage effects."""
from __future__ import annotations

import base64
import io
import json
import re
import zipfile
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from cowork.api import body_limits
from cowork.api.body_limits import BodyLimit, BodyLimitMiddleware, body_limit_for
from cowork.api.v1.endpoints import artifact_comment_images, files, project_files, skills
from cowork.api.v1.endpoints.compat import stubs
from cowork.common.settings.app_settings import get_app_settings
from cowork.models.file import File
from cowork.models.shared_resource import SharedResourceAttribution
from cowork.models.skill_access import SkillAccess
from cowork.principal import TrustedHeaderMiddleware
from cowork.server import create_app
from cowork.services.artifact_identity import ensure_full_id
from cowork.services.skill_sharing import SkillViewer
from cowork.services.skills import SkillService
from test_files_tenancy import engine, units_read_engine  # noqa: F401  (isolated DB and file store fixtures)

_CAP = 1024 * 1024
_IDENTITY = {
    "X-User-Id": "5d1b7c3e-2a4f-4e6b-9c8d-0f1e2a3b4c5d",
    "X-Organization-Id": "9e8d7c6b-5a4f-4e3d-8c2b-1a0f9e8d7c6b",
    "X-User-Email": "uploader@example.com",
}
_BOUNDARY = "body-limit-test-boundary"
_FORM = {"Content-Type": f"multipart/form-data; boundary={_BOUNDARY}"}


def _upload_body(*, size: int) -> bytes:
    """A multipart form for ``POST /api/v1/files/``, exactly ``size`` bytes long."""
    head = (
        f"--{_BOUNDARY}\r\n"
        'Content-Disposition: form-data; name="purpose"\r\n\r\n'
        "assistants\r\n"
        f"--{_BOUNDARY}\r\n"
        'Content-Disposition: form-data; name="file"; filename="a.bin"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode()
    tail = f"\r\n--{_BOUNDARY}--\r\n".encode()
    return head + b"x" * (size - len(head) - len(tail)) + tail


async def _in_two_chunks(*, body: bytes) -> AsyncIterator[bytes]:
    """``body`` as a stream, which the client sends chunked, with no Content-Length."""
    middle = len(body) // 2
    yield body[:middle]
    yield body[middle:]


def _filled(*, path: str) -> str:
    """A route's path with each of its parameters filled in, as a request names it."""
    return re.sub(r"\{[^}]+\}", "x", path)


@pytest.fixture
def org_client(org_deployment):
    # No `with`: skipping the lifespan skips the boot migrations and workers.
    return TestClient(create_app())


@pytest.fixture
def one_mib_caps(monkeypatch):
    """Every cap at 1 MiB."""
    monkeypatch.setattr(
        body_limits,
        "UPLOAD_ROUTES",
        tuple(replace(route, max_bytes=_CAP) for route in body_limits.UPLOAD_ROUTES),
    )
    monkeypatch.setattr(body_limits, "DEFAULT_BODY_MAX_BYTES", _CAP)


@pytest.fixture(params=[0, 1], ids=["at-cap", "one-byte-over"])
def excess(request):
    return request.param


def _post_upload(client, monkeypatch, path, *, files, excess, headers=_IDENTITY, data=None):
    """Set this route's cap against the entire encoded form, including its framing."""
    request = client.build_request("POST", path, headers=headers, files=files, data=data)
    length = len(request.read())
    assert int(request.headers["content-length"]) == length
    monkeypatch.setattr(
        body_limits, "UPLOAD_ROUTES",
        tuple(
            replace(route, max_bytes=length - excess) if route.path.fullmatch(path) else route
            for route in body_limits.UPLOAD_ROUTES
        ),
    )
    return client.send(request)


@pytest.mark.parametrize("attachment", [False, True], ids=["files", "attachments"])
def test_file_upload_boundary_checks_bytes_and_row(
    org_client, monkeypatch, tmp_path, units_read_engine, excess, attachment,
):
    payload = b"Notes from the meeting.\n"
    purpose = "attachment:boundary-session" if attachment else "assistants"
    url = "/api/v1/attachments/general/boundary-session/upload" if attachment else "/api/v1/files/"
    response = _post_upload(
        org_client, monkeypatch, url, excess=excess,
        files={"files" if attachment else "file": ("notes.txt", payload, "text/plain")},
        data=None if attachment else {"purpose": purpose},
    )

    root = tmp_path / _IDENTITY["X-Organization-Id"] / "files"
    with Session(units_read_engine) as session:
        rows = session.exec(select(File)).all()
        if excess:
            assert response.status_code == 413, response.text
            assert rows == []
            assert not root.exists()
        else:
            assert response.status_code == (200 if attachment else 201), response.text
            result = response.json()[0] if attachment else response.json()
            [row] = rows
            assert str(row.id) == result["id"]
            assert (row.purpose, row.size, row.filename) == (purpose, len(payload), "notes.txt")
            assert Path(row.path) == root / str(row.id) / "notes.txt"
            assert Path(row.path).read_bytes() == payload


@pytest.fixture
def upload_project(units_read_engine, org_client, tmp_path):
    response = org_client.post("/api/v1/projects/", json={"name": "upload-limits"}, headers=_IDENTITY)
    assert response.status_code == 201, response.text
    project = response.json()
    assert Path(project["path"]).resolve().is_relative_to(tmp_path.resolve())
    return project


def test_project_upload_boundary_preserves_or_replaces_the_file(org_client, upload_project, monkeypatch, excess):
    root = Path(upload_project["path"])
    target = root / "notes.txt"
    target.write_bytes(b"first version")
    entries = set(root.iterdir())
    replacement = b"revised notes"
    response = _post_upload(
        org_client, monkeypatch, f"/api/v1/projects/{upload_project['name']}/files/upload",
        files={"files": (target.name, replacement, "text/plain")}, excess=excess,
    )

    assert set(root.iterdir()) == entries
    if excess:
        assert response.status_code == 413, response.text
        assert target.read_bytes() == b"first version"
    else:
        assert response.status_code == 200, response.text
        assert response.json()["results"] == [{"name": target.name, "size": len(replacement), "ok": True}]
        assert target.read_bytes() == replacement


def test_skill_upload_boundary_checks_files_and_ownership(org_client, units_read_engine, monkeypatch, tmp_path, excess):
    slug = "boundary-skill"
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as pack:
        pack.writestr("SKILL.md", f"---\nname: {slug}\ndescription: Meeting notes.\n---\n\nWrite meeting notes.\n")
        pack.writestr("agenda.txt", b"Introductions\n")
    org_client.app.dependency_overrides[skills.get_skill_viewer] = lambda: SkillViewer(
        user_id=_IDENTITY["X-User-Id"]
    )
    response = _post_upload(
        org_client, monkeypatch, "/api/v1/skills/upload",
        files={"file": ("notes.zip", archive.getvalue(), "application/zip")}, excess=excess,
    )

    root = tmp_path / _IDENTITY["X-Organization-Id"] / "skills"
    with Session(units_read_engine) as session:
        owners = session.exec(select(SharedResourceAttribution.resource_key)).all()
        rules = session.exec(select(SkillAccess.skill_slug)).all()
    if excess:
        assert response.status_code == 413, response.text
        assert not root.exists()
        assert owners == rules == []
    else:
        assert response.status_code == 201, response.text
        assert response.json()["id"] == slug
        assert owners == rules == [slug]
        assert "Write meeting notes." in (root / slug / "SKILL.md").read_text(encoding="utf-8")
        assert (root / slug / "agenda.txt").read_bytes() == b"Introductions\n"


def test_comment_image_upload_boundary_checks_the_journal(
    org_client, upload_project, units_read_engine, monkeypatch, excess  # noqa: F811
):
    folder = Path(upload_project["path"]) / ".anton" / "artifacts" / "brief"
    folder.mkdir(parents=True)
    (folder / "metadata.json").write_text(json.dumps({"slug": "brief", "name": "Brief", "type": "html-app"}))
    (folder / "index.html").write_text("<p>Brief</p>")
    artifact_id, _ = ensure_full_id(folder)
    # The caller owns it, as a turn's claim records: a shared-root folder no
    # one owns opens to nobody (ENG-4337).
    from uuid import UUID

    from cowork.services.artifact_ownership import artifact_resource_key
    from cowork.services.shared_resources import ARTIFACT

    with Session(units_read_engine) as session:
        session.add(SharedResourceAttribution(
            org_id=_IDENTITY["X-Organization-Id"], resource_kind=ARTIFACT,
            resource_key=artifact_resource_key(UUID(upload_project["id"]), "brief"),
            created_by_id=_IDENTITY["X-User-Id"], updated_by_id=_IDENTITY["X-User-Id"],
        ))
        session.commit()
    url = f"/api/v1/artifacts/workspace/{upload_project['id']}/{artifact_id}/comment-images"
    # A one-pixel PNG.
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGP4DwABAQEAsTj2FAAAAABJRU5ErkJggg=="
    )
    response = _post_upload(
        org_client, monkeypatch, url, files={"file": ("note.png", png, "image/png")}, excess=excess,
    )

    journal = folder / ".revisions" / "comment-images"
    if excess:
        assert response.status_code == 413, response.text
        assert not journal.exists()
    else:
        assert response.status_code == 200, response.text
        image = response.json()
        assert (image["mediaType"], image["size"]) == ("image/png", len(png))
        assert list(journal.iterdir()) == [journal / image["id"]]
        assert (journal / image["id"]).read_bytes() == png


def test_local_file_upload_above_the_org_cap_stores_the_whole_file(monkeypatch, units_read_engine, tmp_path):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    client = TestClient(create_app())
    payload = b"Desktop upload.\n"
    response = _post_upload(
        client, monkeypatch, "/api/v1/files/", headers={}, files={"file": ("notes.txt", payload, "text/plain")},
        data={"purpose": "assistants"}, excess=1,
    )

    assert response.status_code == 201, response.text
    with Session(units_read_engine) as session:
        [row] = session.exec(select(File)).all()
        assert str(row.id) == response.json()["id"]
        assert row.size == len(payload)
        assert Path(row.path) == tmp_path / "files" / str(row.id) / "notes.txt"
        assert Path(row.path).read_bytes() == payload


@pytest.fixture
def saved_uploads(monkeypatch) -> list[str]:
    """The names of the files the files route handed to save_upload."""
    saved: list[str] = []
    save_upload = files.save_upload

    async def recording_save_upload(upload, **kwargs):
        saved.append(upload.filename)
        return await save_upload(upload, **kwargs)

    monkeypatch.setattr(files, "save_upload", recording_save_upload)
    return saved


def test_an_upload_past_its_cap_is_refused_before_the_route_runs(org_client, one_mib_caps, saved_uploads):
    origin = get_app_settings().allowed_origins[0]
    response = org_client.post(
        "/api/v1/files/",
        content=_upload_body(size=_CAP + 1),
        headers={**_IDENTITY, **_FORM, "Origin": origin},
    )

    assert response.status_code == 413
    assert response.json() == {"detail": "This upload is larger than the 1 MB limit."}
    # The refusal passes back through CORS, so the app can read its sentence.
    assert response.headers["access-control-allow-origin"] == origin
    assert saved_uploads == []


def test_an_upload_at_its_cap_still_reaches_the_route(org_client, one_mib_caps, saved_uploads):
    response = org_client.post(
        "/api/v1/files/",
        content=_upload_body(size=_CAP),
        headers={**_IDENTITY, **_FORM},
    )

    assert response.status_code == 201, response.text
    assert saved_uploads == ["a.bin"]


async def test_a_chunked_upload_past_its_cap_is_refused_as_it_is_read(org_deployment, one_mib_caps, saved_uploads):
    # ASGITransport sends each yield in its own http.request message.
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/files/",
            content=_in_two_chunks(body=_upload_body(size=_CAP + 1)),
            headers={**_IDENTITY, **_FORM},
        )

    # With no Content-Length, only the count of the bytes read can refuse it.
    assert "content-length" not in response.request.headers
    assert response.status_code == 413
    assert response.json() == {"detail": "This upload is larger than the 1 MB limit."}
    assert saved_uploads == []


def test_any_other_route_takes_the_default_cap(org_client, one_mib_caps):
    response = org_client.post("/api/v1/projects/", json={"name": "x" * _CAP}, headers=_IDENTITY)

    assert response.status_code == 413
    assert response.json() == {"detail": "This request is larger than the 1 MB limit."}


@pytest.mark.parametrize("content_length", ["abc", "-1", "1.5"])
def test_a_content_length_that_is_not_a_byte_count_answers_400(org_client, content_length):
    response = org_client.post(
        "/api/v1/projects/",
        content=b"{}",
        headers={**_IDENTITY, "Content-Type": "application/json", "Content-Length": content_length},
    )

    assert response.status_code == 400
    assert "Content-Length" in response.json()["detail"]


def test_org_tenancy_installs_the_cap_inside_cors_and_the_identity_layer(org_deployment):
    # user_middleware lists the outermost layer first. Inside the identity
    # layer's BaseHTTPMiddleware, a 413 raised while the body is read reaches
    # FastAPI unwrapped (BodyLimitMiddleware's docstring).
    stack = [entry.cls for entry in create_app().user_middleware]

    assert stack.index(BodyLimitMiddleware) > stack.index(CORSMiddleware)
    assert stack.index(BodyLimitMiddleware) > stack.index(TrustedHeaderMiddleware)


def test_the_desktop_takes_no_cap(monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()

    stack = [entry.cls for entry in create_app().user_middleware]

    assert BodyLimitMiddleware not in stack


def test_each_upload_route_takes_its_cap_and_every_other_route_the_default(org_deployment):
    upload_caps = {
        files.upload_file: body_limits.UPLOAD_MAX_BYTES,
        project_files.upload_project_files: body_limits.UPLOAD_MAX_BYTES,
        stubs.upload_attachment: body_limits.UPLOAD_MAX_BYTES,
        skills.upload_skill: body_limits.SKILL_UPLOAD_MAX_BYTES,
        artifact_comment_images.upload_comment_image: body_limits.COMMENT_IMAGE_UPLOAD_MAX_BYTES,
    }
    mounted = [route for route in create_app().routes if isinstance(route, APIRoute)]

    assert set(upload_caps) <= {route.endpoint for route in mounted}
    for route in mounted:
        upload_cap = upload_caps.get(route.endpoint)
        for method in route.methods:
            limit = body_limit_for(method=method, path=_filled(path=route.path))
            if upload_cap is None:
                assert limit.noun == "request", (method, route.path)
            else:
                assert limit == BodyLimit(max_bytes=upload_cap, noun="upload"), (method, route.path)


def test_every_upload_row_names_a_mounted_route(org_deployment):
    mounted = [
        (method, _filled(path=route.path))
        for route in create_app().routes
        if isinstance(route, APIRoute)
        for method in route.methods
    ]

    for row in body_limits.UPLOAD_ROUTES:
        assert any(
            method == row.method and row.path.fullmatch(path) for method, path in mounted
        ), (row.method, row.path.pattern)


def test_an_upload_cap_needs_the_upload_route_whole():
    default = BodyLimit(max_bytes=body_limits.DEFAULT_BODY_MAX_BYTES, noun="request")

    # Starlette redirects the form without the trailing slash, unread.
    assert body_limit_for(method="POST", path="/api/v1/files").noun == "upload"
    assert body_limit_for(method="GET", path="/api/v1/files/") == default
    assert body_limit_for(method="POST", path="/api/v1/files/upload") == default
    assert body_limit_for(method="POST", path="/api/v1/skills/upload/extra") == default
    assert body_limit_for(method="POST", path="/prefix/api/v1/skills/upload") == default


def test_the_skill_cap_takes_every_zip_within_the_expansion_bound():
    assert body_limits.SKILL_UPLOAD_MAX_BYTES > SkillService._ZIP_MAX_UNCOMPRESSED
