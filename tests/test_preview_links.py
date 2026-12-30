"""Links into the desktop preview listener: who hands them out, and to what."""
import json
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException

from tests.support.anton_bundle import require_bundle

require_bundle()

from cowork.api.v1.endpoints import artifact_workspace as workspace_ep  # noqa: E402
from cowork.api.v1.endpoints import artifacts as artifacts_ep  # noqa: E402
from cowork.api.v1.endpoints import health  # noqa: E402
from cowork.api.v1.endpoints import project_files as project_files_ep  # noqa: E402
from cowork.db.scoped import LOCAL_SCOPE  # noqa: E402
from cowork.db.units import unit_session  # noqa: E402
from cowork.models.project import Project  # noqa: E402
from cowork.preview_host import listener as L  # noqa: E402
from cowork.preview_host.capability import CapabilityKeys  # noqa: E402
from cowork.services import artifact_revisions  # noqa: E402

from _async_stub import awaitable  # noqa: E402
from draft_host_support import ARTIFACT, fake_review, make_artifact, reviewed_and_read  # noqa: E402
from test_health_owner import _app_settings, _user_settings  # noqa: E402

KEYS = CapabilityKeys(b"k" * 32)
DASHED = str(UUID(ARTIFACT))


@pytest.fixture
def live_listener(monkeypatch):
    fake = SimpleNamespace(port=41000, keys=KEYS, task=SimpleNamespace(done=lambda: False))
    monkeypatch.setattr(L, "_current", fake)
    return fake


def _cap(url):
    return KEYS.verify(url.split("/_t/", 1)[1].split("/", 1)[0])


def _health():
    with (
        patch.object(health, "get_app_settings", return_value=_app_settings()),
        patch.object(health, "get_user_settings", return_value=_user_settings()),
    ):
        return health.health()


def test_health_reports_the_port_only_while_the_listener_lives(live_listener, monkeypatch):
    assert _health()["preview_port"] == 41000
    monkeypatch.setattr(L, "_current", None)
    body = _health()
    assert "preview_port" in body and body["preview_port"] is None


@pytest.fixture
def draft(tmp_path, monkeypatch):
    source, folder, metadata = make_artifact(tmp_path)
    monkeypatch.setattr(workspace_ep, "review_artifact_and_read", reviewed_and_read(fake_review(source, folder, metadata, {})))
    monkeypatch.setattr(workspace_ep, "_owner_workspace", awaitable(lambda *_a: (source, folder, metadata, {})))
    return source, folder, metadata


async def test_desktop_draft_link(live_listener, draft):
    response = await workspace_ep.create_draft_link("local", DASHED, LOCAL_SCOPE)
    body = json.loads(response.body)
    assert set(body) == {"url"}
    cap = _cap(body["url"])
    assert cap.source == "draft" and cap.ref == {"proj": "local", "art": ARTIFACT}
    assert body["url"].startswith(f"http://{cap.label}.localhost:41000/_t/")
    assert body["url"].endswith("/index.html")


async def test_desktop_revision_link_uses_the_revision_page(live_listener, draft, monkeypatch):
    monkeypatch.setattr(workspace_ep, "revision_page_path", lambda folder, rev: "old/page.html")
    response = await workspace_ep.create_draft_link(
        "local", DASHED, LOCAL_SCOPE, workspace_ep._DraftLinkBody(revision="r1")
    )
    body = json.loads(response.body)
    cap = _cap(body["url"])
    assert cap.source == "revision" and cap.ref["rev"] == "r1"
    assert body["url"].endswith("/old/page.html")


async def test_an_unknown_revision_is_404(live_listener, draft, monkeypatch):
    def missing(folder, rev):
        raise FileNotFoundError("Revision not found")

    monkeypatch.setattr(workspace_ep, "revision_page_path", missing)
    with pytest.raises(HTTPException) as caught:
        await workspace_ep.create_draft_link("local", DASHED, LOCAL_SCOPE, workspace_ep._DraftLinkBody(revision="nope"))
    assert caught.value.status_code == 404


def test_a_revision_id_is_bounded():
    with pytest.raises(ValueError):
        workspace_ep._DraftLinkBody(revision="x" * 81)
    with pytest.raises(ValueError):
        workspace_ep._DraftLinkBody(revision="")


def test_revision_page_path_of_an_unknown_revision(tmp_path):
    _source, folder, _metadata = make_artifact(tmp_path)
    with pytest.raises(FileNotFoundError):
        artifact_revisions.revision_page_path(folder, "nope")


@pytest.mark.parametrize(
    ("parts", "one_file"),
    [
        ((".anton", "artifacts", "page.html"), True),
        ((".ANTON", "Artifacts", "page.html"), True),
        ((".anton", "artifacts", "report", "index.html"), False),
    ],
)
def test_static_mount_link(live_listener, tmp_path, parts, one_file):
    artifact = tmp_path.joinpath(*parts)
    payload = {"kind": "static", "token": "t0", "entry": artifact.name}
    artifacts_ep._add_preview_url(payload, artifact, snapshot=None)
    cap = _cap(payload["previewUrl"])
    assert cap.source == "asset" and cap.ref["token"] == "t0" and cap.ref["page"] == artifact.name
    assert cap.ref["file"] == (artifact.name if one_file else "")


def test_no_static_link_without_a_listener(monkeypatch, tmp_path):
    monkeypatch.setattr(L, "_current", None)
    payload = {"kind": "static", "token": "t0", "entry": "index.html"}
    artifacts_ep._add_preview_url(payload, tmp_path / "index.html", snapshot=None)
    assert "previewUrl" not in payload


@pytest.mark.parametrize(
    ("page", "one_file"),
    [
        ("index.html", True),
        (".anton/artifacts/x.html", True),
        (".anton/x.html", True),
        ("conversations/x.html", True),
        ("reports/q4.html", False),
    ],
)
async def test_project_mount_link(live_listener, tmp_path, page, one_file):
    base = tmp_path.resolve() / "project"
    (base / page).parent.mkdir(parents=True, exist_ok=True)
    (base / page).write_text("<p>x</p>", encoding="utf-8")
    name = f"preview-{uuid4().hex[:8]}"
    with unit_session(scope=LOCAL_SCOPE) as session:
        session.add(Project(name=name, path=str(base)))
    try:
        result = await project_files_ep.preview_mount_file(
            project_files_ep._PreviewMountRequest(name=name, path=page), LOCAL_SCOPE
        )
    finally:
        with unit_session(scope=LOCAL_SCOPE) as session:
            session.delete(session.exec(session.select(Project).where(Project.name == name)).one())
    assert "fileOnly" not in result
    cap = _cap(result["previewUrl"])
    assert cap.source == "project_asset" and cap.ref["token"] == result["token"]
    assert cap.ref["file"] == (result["entry"] if one_file else "")


async def test_no_folder_listing_without_a_listener(monkeypatch, tmp_path):
    monkeypatch.setattr(L, "_current", None)
    base = tmp_path.resolve() / "project"
    (base / "reports").mkdir(parents=True)
    (base / "reports" / "q4.html").write_text("<p>x</p>", encoding="utf-8")
    name = f"preview-{uuid4().hex[:8]}"
    with unit_session(scope=LOCAL_SCOPE) as session:
        session.add(Project(name=name, path=str(base)))

    def never(*_args):
        raise AssertionError("fileOnly must not be computed without a listener")

    monkeypatch.setattr(project_files_ep, "_mount_is_one_file", never)
    try:
        result = await project_files_ep.preview_mount_file(
            project_files_ep._PreviewMountRequest(name=name, path="reports/q4.html"), LOCAL_SCOPE
        )
    finally:
        with unit_session(scope=LOCAL_SCOPE) as session:
            session.delete(session.exec(session.select(Project).where(Project.name == name)).one())
    assert "fileOnly" not in result and "previewUrl" not in result


async def test_no_link_when_the_listener_appears_after_the_unit(monkeypatch, tmp_path):
    monkeypatch.setattr(L, "_current", None)
    base = tmp_path.resolve() / "project"
    base.mkdir()
    (base / "index.html").write_text("<p>x</p>", encoding="utf-8")
    name = f"preview-{uuid4().hex[:8]}"
    with unit_session(scope=LOCAL_SCOPE) as session:
        session.add(Project(name=name, path=str(base)))
    real_unit = project_files_ep._preview_mount_file

    def unit_then_listener(*args, **kwargs):
        result = real_unit(*args, **kwargs)
        monkeypatch.setattr(
            L, "_current", SimpleNamespace(port=41000, keys=KEYS, task=SimpleNamespace(done=lambda: False))
        )
        return result

    monkeypatch.setattr(project_files_ep, "_preview_mount_file", unit_then_listener)
    try:
        result = await project_files_ep.preview_mount_file(
            project_files_ep._PreviewMountRequest(name=name, path="index.html"), LOCAL_SCOPE
        )
    finally:
        with unit_session(scope=LOCAL_SCOPE) as session:
            session.delete(session.exec(session.select(Project).where(Project.name == name)).one())
    assert "previewUrl" not in result and "fileOnly" not in result


def test_an_unreadable_folder_counts_as_one_file(monkeypatch, tmp_path):
    base = tmp_path.resolve()
    (base / "reports").mkdir()

    def refuse(_self):
        raise PermissionError("denied")

    monkeypatch.setattr(type(base), "iterdir", refuse)
    assert project_files_ep._mount_is_one_file(base / "reports", base) is True
