import os

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from tests.support.anton_bundle import require_bundle

require_bundle()

from cowork.api.v1.artifact_scope import ResolvedArtifact  # noqa: E402
from cowork.api.v1.endpoints import artifact_workspace as workspace_ep  # noqa: E402
from cowork.api.v1.endpoints import project_files as project_files_ep  # noqa: E402
from cowork.db.scoped import LOCAL_SCOPE  # noqa: E402
from cowork.preview_host import sources  # noqa: E402
from cowork.preview_host.capability import Capability  # noqa: E402
from cowork.services.artifact_bundle import served_path_refused  # noqa: E402
from tests.draft_host_support import make_artifact  # noqa: E402
from tests.support.pinned_responses import served_body  # noqa: E402


def _request(query=b""):
    return Request({"type": "http", "method": "GET", "path": "/", "query_string": query, "headers": []})


def _asset(folder, monkeypatch, *, file=""):
    monkeypatch.setattr(sources, "preview_mount_for", lambda token, scope: folder)
    return Capability(label="l", source="asset", ref={"token": "t", "file": file, "page": "page.html"})


@pytest.mark.parametrize(
    ("rel", "refused"),
    [
        ("page.html", False),
        ("data.json", False),
        ("sub/data.json", False),
        ("sub/README.md", False),
        (".env", True),
        ("sub/.hidden", True),
        ("a\\b.txt", True),
        ("key.pem::$DATA", True),
        ("a\x01b.txt", True),
        ("a\u200bb.txt", True),
        ("metadata.json", True),
        (".published.json", True),
        ("id_rsa", True),
        ("credentials.json", True),
    ],
)
def test_served_path_refused(rel, refused):
    assert served_path_refused(rel, "page.html") is refused


def test_the_page_always_loads_and_project_files_keep_anton_names():
    assert served_path_refused(".odd.html", ".odd.html") is False
    assert served_path_refused("metadata.json", "page.html", anton_names=False) is False
    assert served_path_refused(".env", "page.html", anton_names=False) is True


@pytest.mark.parametrize("name", [".env", ".published.json", "metadata.json", "sub/.hidden", "id_rsa"])
async def test_asset_refuses_service_files_that_exist(monkeypatch, tmp_path, name):
    (tmp_path / "page.html").write_text("<p>page</p>", encoding="utf-8")
    target = tmp_path / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("secret", encoding="utf-8")
    with pytest.raises(HTTPException) as caught:
        await sources.read_source(_asset(tmp_path, monkeypatch), "tok", name, _request())
    assert caught.value.status_code == 404


async def test_asset_serves_an_ordinary_file(monkeypatch, tmp_path):
    (tmp_path / "data.json").write_text("{}", encoding="utf-8")
    response = await sources.read_source(_asset(tmp_path, monkeypatch), "tok", "data.json", _request())
    assert response.status_code == 200


async def test_asset_refuses_a_link_to_a_service_file(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text("SECRET=1", encoding="utf-8")
    os.symlink(tmp_path / ".env", tmp_path / "pic.png")
    with pytest.raises(HTTPException) as caught:
        await sources.read_source(_asset(tmp_path, monkeypatch), "tok", "pic.png", _request())
    assert caught.value.status_code == 404


async def test_asset_with_a_single_file_refuses_its_siblings(monkeypatch, tmp_path):
    (tmp_path / "page.html").write_text("<p>page</p>", encoding="utf-8")
    (tmp_path / "other.html").write_text("<p>other</p>", encoding="utf-8")
    cap = _asset(tmp_path, monkeypatch, file="page.html")
    with pytest.raises(HTTPException) as caught:
        await sources.read_source(cap, "tok", "other.html", _request())
    assert caught.value.status_code == 404
    assert (await sources.read_source(cap, "tok", "page.html", _request())).status_code == 200


async def test_asset_unknown_mount_is_404(monkeypatch):
    monkeypatch.setattr(sources, "preview_mount_for", lambda token, scope: None)
    cap = Capability(label="l", source="asset", ref={"token": "t", "file": "", "page": "page.html"})
    with pytest.raises(HTTPException) as caught:
        await sources.read_source(cap, "tok", "page.html", _request())
    assert caught.value.status_code == 404


async def test_asset_injects_the_comments_layer_into_its_page(monkeypatch, tmp_path):
    from cowork.services.comments_layer import ACTIVATION_PARAM

    (tmp_path / "page.html").write_text("<html><body><p>x</p></body></html>", encoding="utf-8")
    response = await sources.read_source(
        _asset(tmp_path, monkeypatch), "tok", "page.html", _request(f"{ACTIVATION_PARAM}=1".encode())
    )
    assert b"anton-comments" in response.body


async def test_draft_passes_the_listener_options(monkeypatch):
    from cowork.services.comments_layer import ACTIVATION_PARAM

    seen = {}

    async def fake_review(scope, project, artifact, *, read):
        seen.update(read.keywords)
        return None, "response"

    monkeypatch.setattr(sources, "review_artifact_and_read", fake_review)
    cap = Capability(label="l", source="draft", ref={"proj": "local", "art": "a" * 32})
    request = _request(f"{ACTIVATION_PARAM}=2".encode())
    assert await sources.read_source(cap, "TOK", "index.html", request) == "response"
    assert seen["comment_layer"] == 2
    assert seen["pdf_assets"].startswith("/_t/TOK/")
    assert seen["cors"] is True
    assert seen["refuse_service_files"] is True


async def test_draft_of_a_mixed_artifact_refuses_service_files_only_when_asked(tmp_path):
    metadata = {"type": "mixed", "primary": "index.html"}
    source, folder, parsed = make_artifact(tmp_path, metadata=metadata, files={"index.html": "<p>x</p>", ".env": "S=1"})
    artifact = ResolvedArtifact(source, folder, parsed, True)
    with pytest.raises(HTTPException) as caught:
        workspace_ep._draft_file_response(
            artifact, ".env", scope=LOCAL_SCOPE, comment_layer=None, refuse_service_files=True
        )
    assert caught.value.status_code == 404
    response = workspace_ep._draft_file_response(
        artifact, ".env", scope=LOCAL_SCOPE, comment_layer=None, refuse_service_files=False
    )
    assert await served_body(response) == b"S=1"


def _project_mount(tmp_path, page_rel):
    base = tmp_path.resolve() / "project"
    page = base / page_rel
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text("<p>page</p>", encoding="utf-8")
    token = project_files_ep._register_preview_mount(page.resolve(), base, LOCAL_SCOPE)
    return base, page, token


async def test_project_asset_only_file(tmp_path):
    base, _page, token = _project_mount(tmp_path, "index.html")
    (base / "notes.txt").write_text("private", encoding="utf-8")
    with pytest.raises(HTTPException) as caught:
        project_files_ep._preview_asset(
            token=token, rel_path="notes.txt", scope=LOCAL_SCOPE, only_file="index.html",
            refuse_service_files_for="index.html",
        )
    assert caught.value.status_code == 404
    served = project_files_ep._preview_asset(
        token=token, rel_path="index.html", scope=LOCAL_SCOPE, only_file="index.html",
        refuse_service_files_for="index.html",
    )
    assert await served_body(served) == b"<p>page</p>"


async def test_project_asset_keeps_ordinary_names_and_refuses_secrets(tmp_path):
    base, _page, token = _project_mount(tmp_path, "docs/index.html")
    (base / "docs" / "openapi.json").write_text("{}", encoding="utf-8")
    (base / "docs" / ".env").write_text("SECRET=1", encoding="utf-8")
    served = project_files_ep._preview_asset(
        token=token, rel_path="openapi.json", scope=LOCAL_SCOPE, refuse_service_files_for="index.html",
    )
    assert await served_body(served) == b"{}"
    with pytest.raises(HTTPException) as caught:
        project_files_ep._preview_asset(
            token=token, rel_path=".env", scope=LOCAL_SCOPE, refuse_service_files_for="index.html",
        )
    assert caught.value.status_code == 404


async def test_project_asset_refuses_a_hard_link_but_not_for_the_page(tmp_path):
    base, page, token = _project_mount(tmp_path, "docs/index.html")
    outside = tmp_path / "outside.txt"
    outside.write_text("someone else's", encoding="utf-8")
    os.link(outside, base / "docs" / "copy.txt")
    with pytest.raises(HTTPException) as caught:
        project_files_ep._preview_asset(
            token=token, rel_path="copy.txt", scope=LOCAL_SCOPE, refuse_service_files_for="index.html",
        )
    assert caught.value.status_code == 404
    os.link(page, tmp_path / "page-twin.html")
    served = project_files_ep._preview_asset(
        token=token, rel_path="index.html", scope=LOCAL_SCOPE, refuse_service_files_for="index.html",
    )
    assert await served_body(served) == b"<p>page</p>"


async def test_project_asset_refuses_a_link_to_a_service_file(tmp_path):
    base, _page, token = _project_mount(tmp_path, "docs/index.html")
    (base / "docs" / ".env").write_text("SECRET=1", encoding="utf-8")
    os.symlink(base / "docs" / ".env", base / "docs" / "pic.png")
    with pytest.raises(HTTPException) as caught:
        project_files_ep._preview_asset(
            token=token, rel_path="pic.png", scope=LOCAL_SCOPE, refuse_service_files_for="index.html",
        )
    assert caught.value.status_code == 404
