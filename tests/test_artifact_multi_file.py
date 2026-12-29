"""Multi-file HTML artifacts on the server (ENG-5509).

An HTML artifact is its folder: its page plus every file beside it that
anton's bundle rules allow (`anton.core.artifacts.bundle`). These tests cover
the server's half, on real artifact folders with the real journal and routes:

- ``GET .../files`` and ``GET .../download`` (the bundle listing and its zip);
- versions of the whole folder (a sibling change is a revision, restore writes
  the files back and removes the newer ones, never anything else), the blob
  store scoped per artifact, and ``GET .../revisions/{id}/files/{path}``;
- the draft route's bundle rules and headers;
- Slack/Telegram delivery (shared link, else the zip with one line);
- the COWORK_MULTI_FILE_ARTIFACTS switch onto anton's settings and publisher;
- each Security row that touches the server: path tricks and links, caps,
  the allowlist, headers, per-artifact blobs, restore's reach, tenancy.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlmodel import Session

from tests.support.anton_bundle import require_bundle  # noqa: E402

require_bundle()

from anton.core.artifacts import bundle as anton_bundle  # noqa: E402

from _async_stub import awaitable  # noqa: E402
from cowork.api.v1.endpoints import artifact_workspace as workspace_ep  # noqa: E402
from cowork.common.settings.app_settings import get_app_settings  # noqa: E402
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession, TenantScope  # noqa: E402
from cowork.db.session import get_engine  # noqa: E402
from cowork.services import artifact_bundle  # noqa: E402
from cowork.services import artifact_revisions as revisions  # noqa: E402
from cowork.services.artifact_identity import ensure_full_id  # noqa: E402
from cowork.services.artifact_journal import JOURNAL_DIRNAME  # noqa: E402
from cowork.services.artifact_metadata import ArtifactMetadata  # noqa: E402
from cowork.services.artifact_revisions import (  # noqa: E402
    RevisionValidationError,
    current_source,
    list_revisions,
    restore_revision,
    revision_file,
    save_source,
)

PAGE = '<!doctype html><link rel="stylesheet" href="styles/deck.css"><img src="assets/logo.svg"><h1>Deck</h1>\n'
CSS = "h1 { color: navy }\n"
LOGO_V1 = '<svg xmlns="http://www.w3.org/2000/svg"><circle r="1"/></svg>'
LOGO_V2 = '<svg xmlns="http://www.w3.org/2000/svg"><rect width="1"/></svg>'
SALES = '{"rows": [1, 2, 3]}'


def _make(tmp_path: Path, files: dict[str, str | bytes], *, slug: str = "q4-deck", kind: str = "html-app"):
    """A real artifact folder with an id, as the store writes it."""
    folder = tmp_path / slug
    folder.mkdir(parents=True)
    for rel, content in files.items():
        target = folder / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")
    document = {
        "id": uuid4().hex[:8],
        "slug": slug,
        "name": "Q4 deck",
        "type": kind,
        "primary": "index.html",
    }
    (folder / "metadata.json").write_text(json.dumps(document), encoding="utf-8")
    artifact_id, metadata = ensure_full_id(folder, ArtifactMetadata.model_validate(document))
    return folder, metadata, artifact_id


@pytest.fixture
def deck(tmp_path):
    return _make(
        tmp_path,
        {"index.html": PAGE, "styles/deck.css": CSS, "assets/logo.svg": LOGO_V1, "data/sales.json": SALES},
    )


@pytest.fixture
def single(tmp_path):
    return _make(tmp_path, {"index.html": "<!doctype html><h1>Alone</h1>\n"}, slug="alone")


def _sha(data: str | bytes) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def _blobs(folder: Path) -> set[str]:
    blobs = folder / JOURNAL_DIRNAME / "blobs"
    return {p.name for p in blobs.iterdir()} if blobs.is_dir() else set()


# ── the listing ───────────────────────────────────────────────────────────


def test_the_listing_is_the_page_first_then_its_allowed_files(deck):
    folder, metadata, _ = deck
    # Beside the page: housekeeping, anton's own files, a dot-file, a type
    # off the allowlist and the journal. None of them is part of the bundle.
    (folder / "prd.md").write_text("the brief")
    (folder / ".env").write_text("SECRET=1")
    (folder / "export.docx").write_bytes(b"PK")
    (folder / ".hidden").mkdir()
    (folder / ".hidden" / "x.js").write_text("1")
    current_source(folder, metadata, metadata.id)  # makes the journal

    listed = artifact_bundle.list_files(folder, metadata)

    assert listed["multi_file"] is True
    paths = [f["path"] for f in listed["files"]]
    assert paths == ["index.html", "assets/logo.svg", "data/sales.json", "styles/deck.css"]
    logo = next(f for f in listed["files"] if f["path"] == "assets/logo.svg")
    assert logo == {"path": "assets/logo.svg", "size": len(LOGO_V1), "sha256": _sha(LOGO_V1), "media_type": "image/svg+xml"}
    assert listed["total_bytes"] == sum(f["size"] for f in listed["files"])


def test_a_single_page_lists_itself_alone(single):
    folder, metadata, _ = single
    listed = artifact_bundle.list_files(folder, metadata)
    assert listed["multi_file"] is False
    assert [f["path"] for f in listed["files"]] == ["index.html"]


def test_a_document_lists_its_primary_alone(tmp_path):
    folder, metadata, _ = _make(tmp_path, {"report.md": "# R\n", "assets/x.png": b"\x89PNG"}, kind="document")
    metadata = metadata.with_value("primary", "report.md")
    listed = artifact_bundle.list_files(folder, metadata)
    assert listed == {
        "multi_file": False,
        "files": [{"path": "report.md", "size": 4, "sha256": _sha("# R\n"), "media_type": "text/markdown"}],
        "total_bytes": 4,
    }


def test_a_link_in_the_folder_is_never_listed_or_followed(deck, tmp_path):
    folder, metadata, _ = deck
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.json").write_text('{"key": "sk-live"}')
    os.symlink(outside / "secret.json", folder / "data" / "linked.json")
    os.symlink(outside, folder / "linked-dir")

    paths = [f["path"] for f in artifact_bundle.list_files(folder, metadata)["files"]]

    assert "data/linked.json" not in paths
    assert not any(p.startswith("linked-dir") for p in paths)


def test_an_artifact_folder_that_is_a_link_is_refused(deck, tmp_path):
    folder, metadata, _ = deck
    alias = tmp_path / "alias"
    os.symlink(folder, alias)
    with pytest.raises(OSError):
        artifact_bundle.list_files(alias, metadata)


def test_over_a_cap_the_listing_refuses_rather_than_listing_part(deck, monkeypatch):
    folder, metadata, _ = deck
    monkeypatch.setattr(anton_bundle, "MAX_FILES", 2)
    with pytest.raises(artifact_bundle.BundleTooLargeError, match="too large"):
        artifact_bundle.list_files(folder, metadata)


# ── the download ──────────────────────────────────────────────────────────


def _zip_names(download) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(download.body.read())) as zf:
        return {info.filename: zf.read(info) for info in zf.infolist()}


def test_auto_is_a_zip_of_the_bundle_when_there_is_more_than_the_page(deck, tmp_path):
    folder, metadata, _ = deck
    (folder / "prd.md").write_text("the brief")
    (folder / ".env").write_text("SECRET=1")
    os.symlink(tmp_path, folder / "assets" / "escape")

    download = artifact_bundle.build_download(folder, metadata, "auto")

    assert (download.filename, download.media_type) == ("q4-deck.zip", "application/zip")
    entries = _zip_names(download)
    assert sorted(entries) == ["assets/logo.svg", "data/sales.json", "index.html", "styles/deck.css"]
    assert entries["assets/logo.svg"] == LOGO_V1.encode()


def test_auto_is_the_page_alone_for_a_single_file_page(single):
    folder, metadata, _ = single
    download = artifact_bundle.build_download(folder, metadata, "auto")
    assert (download.filename, download.media_type) == ("alone.html", "text/html")
    assert download.body.read() == b"<!doctype html><h1>Alone</h1>\n"


def test_page_format_is_the_page_alone_even_with_siblings(deck):
    folder, metadata, _ = deck
    download = artifact_bundle.build_download(folder, metadata, "page")
    assert download.filename == "q4-deck.html"
    assert download.body.read() == PAGE.encode()


def test_the_download_name_is_sanitized(tmp_path):
    folder, metadata, _ = _make(tmp_path, {"index.html": PAGE}, slug="deck")
    metadata = metadata.with_value("slug", '../"evil"\r\nX-Header: 1')
    download = artifact_bundle.build_download(folder, metadata, "auto")
    assert download.filename == "evil-X-Header-1.html"
    download.body.close()


def test_a_download_over_the_caps_is_refused(deck, monkeypatch):
    folder, metadata, _ = deck
    monkeypatch.setattr(anton_bundle, "MAX_TOTAL_BYTES", 10)
    with pytest.raises(artifact_bundle.BundleTooLargeError):
        artifact_bundle.build_download(folder, metadata, "zip")


# ── versions of the whole folder ──────────────────────────────────────────


def test_an_image_only_change_makes_a_revision(deck):
    folder, metadata, artifact_id = deck
    first = current_source(folder, metadata, artifact_id)["revision"]
    assert first["bundleFiles"] == 4
    assert current_source(folder, metadata, artifact_id)["revision"]["id"] == first["id"]

    (folder / "assets" / "logo.svg").write_text(LOGO_V2)
    second = current_source(folder, metadata, artifact_id)["revision"]

    assert second["id"] != first["id"]
    assert second["contentHash"] == first["contentHash"]  # the page didn't change
    assert second["bundleHash"] != first["bundleHash"]


def test_restore_brings_back_the_old_files_and_removes_newer_ones(deck):
    folder, metadata, artifact_id = deck
    first = current_source(folder, metadata, artifact_id)["revision"]
    (folder / "assets" / "logo.svg").write_text(LOGO_V2)
    (folder / "assets" / "hero.webp").write_bytes(b"RIFFwebp")
    (folder / "data" / "sales.json").unlink()
    # Files that aren't part of the bundle: never touched by a restore.
    (folder / "notes.pdf").write_bytes(b"%PDF")
    (folder / ".env").write_text("SECRET=1")
    (folder / "prd.md").write_text("brief")
    (folder / "assets" / "raw.psd").write_bytes(b"8BPS")
    head = current_source(folder, metadata, artifact_id)["revision"]

    restored = restore_revision(
        folder, metadata, artifact_id, first["id"], expected_revision_id=head["id"]
    )

    assert restored["revision"]["bundleHash"] == first["bundleHash"]
    assert (folder / "assets" / "logo.svg").read_text() == LOGO_V1
    assert (folder / "data" / "sales.json").read_text() == SALES
    assert not (folder / "assets" / "hero.webp").exists()
    assert (folder / "notes.pdf").read_bytes() == b"%PDF"
    assert (folder / ".env").read_text() == "SECRET=1"
    assert (folder / "prd.md").read_text() == "brief"
    assert (folder / "assets" / "raw.psd").read_bytes() == b"8BPS"
    # Restoring is a new head that matches the disk: no capture follows.
    assert current_source(folder, metadata, artifact_id)["revision"]["id"] == restored["revision"]["id"]


def test_restoring_a_single_file_version_removes_files_added_since(single):
    folder, metadata, artifact_id = single
    first = current_source(folder, metadata, artifact_id)["revision"]
    (folder / "assets").mkdir()
    (folder / "assets" / "logo.svg").write_text(LOGO_V1)
    head = current_source(folder, metadata, artifact_id)["revision"]
    assert head["id"] != first["id"]

    restore_revision(folder, metadata, artifact_id, first["id"], expected_revision_id=head["id"])

    assert not (folder / "assets" / "logo.svg").exists()


def test_a_page_only_revision_from_before_keeps_working(deck):
    """A revision with no sibling record (saved before ENG-5509) is the page
    alone: it doesn't make a new revision by itself, and restoring it writes
    the page back and leaves today's files."""
    folder, metadata, artifact_id = deck
    first = current_source(folder, metadata, artifact_id)["revision"]
    manifest_path = folder / JOURNAL_DIRNAME / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for entry in manifest["revisions"]:
        entry.pop("bundleHash", None)
        entry.pop("bundleFiles", None)
    manifest_path.write_text(json.dumps(manifest))
    single_file = _make(folder.parent, {"index.html": "<h1>x</h1>"}, slug="legacy-single")
    legacy_head = current_source(*single_file[:2], single_file[2])["revision"]
    assert legacy_head["bundleHash"] == artifact_bundle.EMPTY_SIBLINGS_HASH

    (folder / "index.html").write_text("<h1>v2</h1>")
    (folder / "assets" / "logo.svg").write_text(LOGO_V2)
    head = current_source(folder, metadata, artifact_id)["revision"]

    restore_revision(folder, metadata, artifact_id, first["id"], expected_revision_id=head["id"])

    assert (folder / "index.html").read_text() == PAGE
    assert (folder / "assets" / "logo.svg").read_text() == LOGO_V2
    # Its siblings are today's files, as they showed until now.
    assert revision_file(folder, metadata, first["id"], "assets/logo.svg").data == LOGO_V2.encode()


def test_a_legacy_head_on_a_single_page_makes_no_new_revision(single):
    folder, metadata, artifact_id = single
    first = current_source(folder, metadata, artifact_id)["revision"]
    manifest_path = folder / JOURNAL_DIRNAME / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for entry in manifest["revisions"]:
        entry.pop("bundleHash")
        entry.pop("bundleFiles")
    manifest_path.write_text(json.dumps(manifest))
    assert current_source(folder, metadata, artifact_id)["revision"]["id"] == first["id"]


def test_a_save_keeps_the_siblings_with_the_new_page(deck):
    folder, metadata, artifact_id = deck
    first = current_source(folder, metadata, artifact_id)["revision"]
    saved = save_source(
        folder, metadata, artifact_id, content="<h1>edited</h1>", expected_revision_id=first["id"]
    )
    assert saved["revision"]["bundleHash"] == first["bundleHash"]


def test_revision_files_serve_each_version_its_own_files(deck):
    folder, metadata, artifact_id = deck
    first = current_source(folder, metadata, artifact_id)["revision"]
    (folder / "assets" / "logo.svg").write_text(LOGO_V2)
    second = current_source(folder, metadata, artifact_id)["revision"]

    old = revision_file(folder, metadata, first["id"], "assets/logo.svg")
    new = revision_file(folder, metadata, second["id"], "assets/logo.svg")
    page = revision_file(folder, metadata, first["id"], "index.html")

    assert (old.data, old.content_type) == (LOGO_V1.encode(), "image/svg+xml")
    assert new.data == LOGO_V2.encode()
    assert (page.data, page.content_type) == (PAGE.encode(), "text/html")


@pytest.mark.parametrize(
    "rel",
    [
        "../q4-deck/index.html",
        "assets/../../secret.txt",
        "/etc/passwd",
        ".env",
        ".revisions/manifest.json",
        "metadata.json",
        "prd.md",
        "assets\\logo.svg",
        "assets/raw.psd",
        "state.json",
        "missing.css",
    ],
)
def test_revision_files_refuse_anything_off_the_bundle_rules(deck, rel):
    folder, metadata, artifact_id = deck
    (folder / "prd.md").write_text("brief")
    (folder / ".env").write_text("SECRET=1")
    (folder / "assets" / "raw.psd").write_bytes(b"8BPS")
    (folder / "state.json").write_text("{}")
    (folder.parent / "secret.txt").write_text("outside")
    first = current_source(folder, metadata, artifact_id)["revision"]
    with pytest.raises(FileNotFoundError):
        revision_file(folder, metadata, first["id"], rel)


def test_two_artifacts_with_the_same_file_keep_their_own_blobs(tmp_path):
    """Content-addressed per artifact: the same logo is stored once in each
    artifact's own journal, and nothing one artifact names can reach the
    other's."""
    one = _make(tmp_path / "a", {"index.html": PAGE, "assets/logo.svg": LOGO_V1})
    two = _make(tmp_path / "b", {"index.html": PAGE, "assets/logo.svg": LOGO_V1})
    rev_one = current_source(one[0], one[1], one[2])["revision"]
    rev_two = current_source(two[0], two[1], two[2])["revision"]
    assert _sha(LOGO_V1) in _blobs(one[0]) and _sha(LOGO_V1) in _blobs(two[0])

    # Remove artifact two's copy: artifact one is unaffected, two answers 404.
    (two[0] / JOURNAL_DIRNAME / "blobs" / _sha(LOGO_V1)).unlink()
    assert revision_file(one[0], one[1], rev_one["id"], "assets/logo.svg").data == LOGO_V1.encode()
    with pytest.raises(FileNotFoundError):
        revision_file(two[0], two[1], rev_two["id"], "assets/logo.svg")
    # One artifact's revision id means nothing in the other's journal.
    with pytest.raises(FileNotFoundError):
        revision_file(two[0], two[1], rev_one["id"], "assets/logo.svg")


def test_a_planted_sibling_record_cannot_reach_outside_the_folder(deck):
    folder, metadata, artifact_id = deck
    first = current_source(folder, metadata, artifact_id)["revision"]
    planted = json.dumps(
        {"version": 1, "files": [{"path": "../escape.js", "sha256": _sha("x"), "size": 1}]},
        sort_keys=True, separators=(",", ":"),
    ).encode()
    planted_hash = _sha(planted)
    (folder / JOURNAL_DIRNAME / "blobs" / planted_hash).write_bytes(planted)
    (folder / JOURNAL_DIRNAME / "blobs" / _sha("x")).write_bytes(b"x")
    manifest_path = folder / JOURNAL_DIRNAME / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["revisions"][0]["bundleHash"] = planted_hash
    manifest_path.write_text(json.dumps(manifest))
    (folder / "index.html").write_text("<h1>v2</h1>")
    head = current_source(folder, metadata, artifact_id)["revision"]

    with pytest.raises(RevisionValidationError):
        restore_revision(folder, metadata, artifact_id, first["id"], expected_revision_id=head["id"])
    assert not (folder.parent / "escape.js").exists()


def test_restore_writes_through_no_link(deck, tmp_path):
    """A folder of the bundle swapped for a link after the version was saved:
    the restore refuses rather than write outside the artifact."""
    folder, metadata, artifact_id = deck
    first = current_source(folder, metadata, artifact_id)["revision"]
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (folder / "assets" / "logo.svg").unlink()
    (folder / "assets").rmdir()
    os.symlink(outside, folder / "assets")
    head = current_source(folder, metadata, artifact_id)["revision"]

    with pytest.raises(RevisionValidationError):
        restore_revision(folder, metadata, artifact_id, first["id"], expected_revision_id=head["id"])
    assert list(outside.iterdir()) == []


def test_pruning_keeps_the_blobs_kept_revisions_name(deck, monkeypatch):
    folder, metadata, artifact_id = deck
    monkeypatch.setattr(revisions, "MAX_REVISIONS", 2)
    for logo in ("<svg>1</svg>", "<svg>2</svg>", "<svg>3</svg>"):
        (folder / "assets" / "logo.svg").write_text(logo)
        current_source(folder, metadata, artifact_id)
    kept = list_revisions(folder)
    assert len(kept) == 2
    blobs = _blobs(folder)
    assert _sha("<svg>3</svg>") in blobs and _sha("<svg>2</svg>") in blobs
    assert _sha(LOGO_V1) not in blobs and _sha("<svg>1</svg>") not in blobs
    for revision in kept:
        assert revision["bundleHash"] in blobs
        assert revision_file(folder, metadata, revision["id"], "styles/deck.css").data == CSS.encode()


# ── the routes ────────────────────────────────────────────────────────────


@pytest.fixture
def client(monkeypatch):
    from cowork.server import create_app

    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    yield TestClient(create_app())
    get_app_settings.cache_clear()


def _owned(monkeypatch, artifact):
    folder, metadata, _ = artifact
    monkeypatch.setattr(
        workspace_ep, "_owner_workspace",
        awaitable(lambda *_a: (SimpleNamespace(project_id=None, base=str(folder.parent)), folder, metadata, {})),
    )


def _url(artifact_id: str, tail: str) -> str:
    return f"/api/v1/artifacts/workspace/local/{artifact_id}{tail}"


def test_the_files_route_answers_the_contract_shape(client, deck, monkeypatch):
    _owned(monkeypatch, deck)
    response = client.get(_url(deck[2], "/files"))
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"multi_file", "files", "total_bytes"}
    assert body["multi_file"] is True
    assert set(body["files"][0]) == {"path", "size", "sha256", "media_type"}


def test_the_files_route_answers_413_over_a_cap(client, deck, monkeypatch):
    _owned(monkeypatch, deck)
    monkeypatch.setattr(anton_bundle, "MAX_FILE_BYTES", 10)
    assert client.get(_url(deck[2], "/files")).status_code == 413


def test_the_download_route_streams_a_named_zip(client, deck, monkeypatch):
    _owned(monkeypatch, deck)
    response = client.get(_url(deck[2], "/download"))
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert response.headers["content-disposition"].startswith('attachment; filename="q4-deck.zip"')
    assert response.headers["cache-control"] == "private, no-store"
    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        assert "assets/logo.svg" in zf.namelist()

    page = client.get(_url(deck[2], "/download?format=page"))
    assert page.headers["content-disposition"].startswith('attachment; filename="q4-deck.html"')
    assert page.content == PAGE.encode()
    assert client.get(_url(deck[2], "/download?format=tar")).status_code == 422


def test_the_revision_file_route_sets_nosniff_and_sandbox(client, deck, monkeypatch):
    folder, metadata, artifact_id = deck
    _owned(monkeypatch, deck)
    first = current_source(folder, metadata, artifact_id)["revision"]
    for rel, media in (("assets/logo.svg", "image/svg+xml"), ("index.html", "text/html")):
        response = client.get(_url(artifact_id, f"/revisions/{first['id']}/files/{rel}"))
        assert response.status_code == 200
        assert response.headers["content-type"].startswith(media)
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["content-security-policy"] == "sandbox"
        assert response.headers["cache-control"] == "private, no-store"
    for rel in ("..%2F..%2Fsecret.txt", "%2E%2E/x.css", ".env", "metadata.json"):
        assert client.get(_url(artifact_id, f"/revisions/{first['id']}/files/{rel}")).status_code == 404
    assert client.get(_url(artifact_id, "/revisions/nope/files/index.html")).status_code == 404


@pytest.mark.parametrize("tail", ["/files", "/download", "/revisions/x/files/index.html"])
def test_the_new_routes_are_owner_authorized(client, deck, monkeypatch, tail):
    async def refused(*_a):
        raise HTTPException(status_code=404, detail="Artifact not found")

    monkeypatch.setattr(workspace_ep, "_owner_workspace", refused)
    assert client.get(_url(deck[2], tail)).status_code == 404


# ── tenancy: another person's artifact is a 404 ───────────────────────────


@contextmanager
def _scoped(org_id: str, user_id: str):
    with Session(get_engine(get_app_settings().database.uri)) as raw:
        yield ScopedSession(raw, TenantScope(org_mode=True, org_id=org_id, user_id=user_id))


@pytest.fixture
def org_deck(tmp_path, org_deployment, cleanup_tmp_projects):
    from test_artifact_ownership import legacy_root, make_conversation, make_project

    org_id, creator = str(uuid4()), str(uuid4())
    project = make_project(tmp_path, org_id)
    private = legacy_root(project, str(make_conversation(project, creator)))
    folder = private.base / "deck"
    folder.mkdir()
    (folder / "index.html").write_text(PAGE)
    (folder / "assets").mkdir()
    (folder / "assets" / "logo.svg").write_text(LOGO_V1)
    artifact_id = uuid4().hex
    (folder / "metadata.json").write_text(
        json.dumps({"id": artifact_id, "slug": "deck", "name": "deck", "type": "html-app", "primary": "index.html"})
    )
    return SimpleNamespace(org_id=org_id, creator=creator, project=project, artifact_id=artifact_id, folder=folder)


@pytest.mark.parametrize("who", ["co-member", "other-org"])
async def test_another_persons_artifact_is_not_found(org_deck, who):
    org_id = org_deck.org_id if who == "co-member" else str(uuid4())
    calls = (
        lambda scope: workspace_ep.artifact_bundle_files(str(org_deck.project.id), org_deck.artifact_id, scope),
        lambda scope: workspace_ep.download_artifact(
            str(org_deck.project.id), org_deck.artifact_id, scope, download_format="zip"
        ),
        lambda scope: workspace_ep.artifact_revision_file(
            str(org_deck.project.id), org_deck.artifact_id, "r", "assets/logo.svg", scope
        ),
    )
    for call in calls:
        with _scoped(org_id, str(uuid4())) as session, pytest.raises(HTTPException) as refused:
            await call(session.scope)
        assert refused.value.status_code == 404


async def test_the_owner_lists_their_own_artifact(org_deck):
    with _scoped(org_deck.org_id, org_deck.creator) as session:
        listed = await workspace_ep.artifact_bundle_files(
            str(org_deck.project.id), org_deck.artifact_id, session.scope
        )
    assert [f["path"] for f in listed["files"]] == ["index.html", "assets/logo.svg"]


# ── the draft route ───────────────────────────────────────────────────────


async def _draft(monkeypatch, tmp_path, rel, *, files, metadata=None):
    from draft_host_support import make_artifact, reviewed_and_read

    source, folder, meta = make_artifact(tmp_path, files=files, metadata=metadata)
    monkeypatch.setattr(
        workspace_ep, "review_artifact_and_read",
        reviewed_and_read(lambda *_args: (source, folder, meta, True)),
    )
    request = SimpleNamespace(query_params={})
    return await workspace_ep.serve_private_draft(
        "local", "0123456789abcdef0123456789abcdef", rel, request, LOCAL_SCOPE, sec_fetch_dest="",
    )


DRAFT_FILES = {
    "index.html": "<h1>page</h1>",
    "assets/logo.svg": LOGO_V1,
    "notes.docx": "PK",
    "prd.md": "brief",
    "state.json": "{}",
    "docs/report.pdf": "%PDF",
}


@pytest.fixture
def multi_file_on(monkeypatch):
    monkeypatch.setenv("COWORK_MULTI_FILE_ARTIFACTS", "true")
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


@pytest.mark.parametrize("rel", ["notes.docx", "prd.md", "state.json"])
async def test_with_the_switch_on_the_draft_route_serves_only_the_bundle(multi_file_on, monkeypatch, tmp_path, rel):
    with pytest.raises(HTTPException) as refused:
        await _draft(monkeypatch, tmp_path, rel, files=DRAFT_FILES)
    assert refused.value.status_code == 404


# Files existing pages load from their folder, which the bundle doesn't carry.
MEDIA = ["a.mp4", "a.mp3", "a.webm", "a.wav", "fonts/a.ttf", "fonts/a.otf", "map.geojson", "rows.tsv",
         "sheet.xlsx", "doc.docx", "app.wasm", "pic.bmp"]


@pytest.mark.parametrize("rel", MEDIA)
async def test_with_the_switch_off_a_pages_media_still_load(monkeypatch, tmp_path, rel):
    from tests.support.pinned_responses import served_body

    response = await _draft(monkeypatch, tmp_path, rel, files={"index.html": "<h1>p</h1>", rel: "bytes"})
    assert await served_body(response) == b"bytes"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["content-security-policy"] == "sandbox"


@pytest.mark.parametrize("rel", ["a.mp4", "a.mp3", "fonts/a.ttf", "fonts/a.otf", "map.geojson", "rows.tsv", "docs/r.pdf"])
async def test_with_the_switch_on_media_pages_reference_still_load(multi_file_on, monkeypatch, tmp_path, rel):
    from tests.support.pinned_responses import served_body

    response = await _draft(monkeypatch, tmp_path, rel, files={"index.html": "<h1>p</h1>", rel: "bytes"})
    assert await served_body(response) == b"bytes"


@pytest.mark.parametrize("on", [False, True])
@pytest.mark.parametrize(
    "page", ["secret-santa.html", "credentials-overview.html", "aux.html", "Q3: report.html", "a\u200db.html"]
)
async def test_the_page_itself_always_loads_whatever_its_name(monkeypatch, tmp_path, page, on):
    monkeypatch.setenv("COWORK_MULTI_FILE_ARTIFACTS", "true" if on else "false")
    get_app_settings.cache_clear()
    try:
        response = await _draft(
            monkeypatch, tmp_path, page,
            files={page: "<h1>page</h1>"}, metadata={"type": "html-app", "primary": page},
        )
    finally:
        get_app_settings.cache_clear()
    assert response.status_code == 200
    assert "<h1>page</h1>" in response.body.decode()


@pytest.mark.parametrize("on", [False, True])
@pytest.mark.parametrize(
    "rel", [".env", "assets/.secret.js", "prd.md", "state.json", "credentials.json", "secrets.txt",
            "keys/server.pem", "id_rsa", "data/app.sqlite", "service-account.json", "Makefile"],
)
async def test_dot_files_internal_and_secret_siblings_never_load(monkeypatch, tmp_path, rel, on):
    monkeypatch.setenv("COWORK_MULTI_FILE_ARTIFACTS", "true" if on else "false")
    get_app_settings.cache_clear()
    try:
        with pytest.raises(HTTPException) as refused:
            await _draft(monkeypatch, tmp_path, rel, files={"index.html": "<h1>p</h1>", rel: "x"})
    finally:
        get_app_settings.cache_clear()
    assert refused.value.status_code == 404


async def test_a_draft_file_that_is_not_a_page_is_sandboxed(monkeypatch, tmp_path):
    from tests.support.pinned_responses import served_body

    response = await _draft(monkeypatch, tmp_path, "assets/logo.svg", files=DRAFT_FILES)
    assert response.headers["content-type"].startswith("image/svg+xml")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["content-security-policy"] == "sandbox"
    assert await served_body(response) == LOGO_V1.encode()


async def test_a_draft_page_keeps_its_headers(monkeypatch, tmp_path):
    response = await _draft(monkeypatch, tmp_path, "index.html", files=DRAFT_FILES)
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "content-security-policy" not in response.headers


async def test_a_document_artifact_keeps_serving_its_files(monkeypatch, tmp_path):
    from tests.support.pinned_responses import served_body

    response = await _draft(
        monkeypatch, tmp_path, "notes.docx", files=DRAFT_FILES, metadata={"type": "document", "primary": "notes.docx"}
    )
    assert await served_body(response) == b"PK"


# ── Slack / Telegram ──────────────────────────────────────────────────────


def _channel_project(tmp_path, files):
    from cowork.services.artifact_roots import project_artifacts_base

    project = tmp_path / "project"
    project.mkdir()
    base = project_artifacts_base(str(project))
    folder = base / "deck"
    for rel, content in files.items():
        target = folder / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    (folder / "metadata.json").write_text(json.dumps({"type": "html-app", "primary": "index.html", "slug": "deck", "name": "Deck"}))
    return project, folder


def test_an_unshared_multi_file_page_goes_as_a_zip_with_one_line(tmp_path):
    from cowork.channels.runtime import TurnFile, read_turn_files

    project, folder = _channel_project(tmp_path, {"index.html": PAGE, "assets/logo.svg": LOGO_V1, "prd.md": "x"})
    files = read_turn_files(project_path=str(project), paths=[str(folder / "index.html")], max_bytes=10 * 1024 * 1024)

    assert len(files) == 1 and isinstance(files[0], TurnFile)
    assert files[0].filename == "deck.zip"
    assert files[0].note and "index.html" in files[0].note and "\n" not in files[0].note
    with zipfile.ZipFile(io.BytesIO(files[0].data)) as zf:
        assert sorted(zf.namelist()) == ["assets/logo.svg", "index.html"]


def test_a_shared_multi_file_page_goes_as_its_link(tmp_path):
    from cowork.channels.runtime import TurnLink, read_turn_files

    project, folder = _channel_project(tmp_path, {"index.html": PAGE, "assets/logo.svg": LOGO_V1})
    (folder / ".published.json").write_text(json.dumps({"index.html": {"url": "https://pages.example/r/1", "report_id": "1"}}))
    files = read_turn_files(project_path=str(project), paths=[str(folder / "index.html")], max_bytes=10 * 1024 * 1024)
    assert files == [TurnLink(text="Deck: https://pages.example/r/1")]


def test_a_shared_multi_file_page_in_a_subfolder_goes_as_its_link(tmp_path):
    from cowork.channels.runtime import TurnLink, read_turn_files

    project, folder = _channel_project(tmp_path, {"dist/index.html": PAGE, "dist/assets/logo.svg": LOGO_V1})
    (folder / "metadata.json").write_text(
        json.dumps({"type": "html-app", "primary": "dist/index.html", "slug": "deck", "name": "Deck"})
    )
    # A root record keyed by the same file name is another page's.
    for record_dir, link in ((folder, "https://pages.example/r/old"), (folder / "dist", "https://pages.example/r/1")):
        (record_dir / ".published.json").write_text(json.dumps({"index.html": {"url": link, "report_id": "1"}}))
    files = read_turn_files(
        project_path=str(project), paths=[str(folder / "dist" / "index.html")], max_bytes=10 * 1024 * 1024
    )
    assert files == [TurnLink(text="Deck: https://pages.example/r/1")]


def test_a_planted_non_https_link_is_not_sent(tmp_path):
    from cowork.channels.runtime import TurnFile, read_turn_files

    project, folder = _channel_project(tmp_path, {"index.html": PAGE, "assets/logo.svg": LOGO_V1})
    (folder / ".published.json").write_text(json.dumps({"index.html": {"url": "javascript:alert(1)"}}))
    files = read_turn_files(project_path=str(project), paths=[str(folder / "index.html")], max_bytes=10 * 1024 * 1024)
    assert isinstance(files[0], TurnFile) and files[0].filename == "deck.zip"


def test_a_single_file_page_still_goes_as_itself(tmp_path):
    from cowork.channels.runtime import TurnFile, read_turn_files

    project, folder = _channel_project(tmp_path, {"index.html": PAGE})
    files = read_turn_files(project_path=str(project), paths=[str(folder / "index.html")], max_bytes=10 * 1024 * 1024)
    assert files == [TurnFile(filename="index.html", data=PAGE.encode())]


def test_a_zip_past_the_adapters_cap_falls_back_to_the_page(tmp_path):
    from cowork.channels.runtime import read_turn_files

    project, folder = _channel_project(tmp_path, {"index.html": PAGE, "assets/logo.svg": LOGO_V1 * 50})
    files = read_turn_files(project_path=str(project), paths=[str(folder / "index.html")], max_bytes=len(PAGE) + 1)
    assert [f.filename for f in files] == ["index.html"]


async def test_the_note_goes_before_the_zip(tmp_path, monkeypatch):
    from cowork.channels import runtime

    sent: list[tuple[str, str]] = []

    class Adapter:
        max_attachment_bytes = 10 * 1024 * 1024

        async def send_attachment(self, *, address, data, filename):
            sent.append(("file", filename))

        async def deliver(self, message):
            sent.append(("text", message.text))

    project, folder = _channel_project(tmp_path, {"index.html": PAGE, "assets/logo.svg": LOGO_V1})
    conversation = SimpleNamespace(id=uuid4(), project=SimpleNamespace(path=str(project)))
    event = SimpleNamespace(address=SimpleNamespace(channel_type="slack"))
    owner = runtime.AntonChannelRuntime.__new__(runtime.AntonChannelRuntime)
    await owner.send_turn_artifacts(
        adapter=Adapter(), event=event, conversation=conversation, paths=[str(folder / "index.html")], scope=LOCAL_SCOPE,
    )
    assert [kind for kind, _ in sent] == ["text", "file"]
    assert sent[1][1] == "deck.zip"


# ── the switch reaches anton's entry points ───────────────────────────────


def test_antons_publisher_and_quick_editor_get_multi_file_while_the_switch_is_on(monkeypatch):
    """The keywords the server passes (publish, the md5's _zip_html, the
    quick edit) are ones the installed anton takes."""
    import anton.publisher as publisher
    from anton.core.artifact_editor import quick

    monkeypatch.setenv("COWORK_MULTI_FILE_ARTIFACTS", "true")
    get_app_settings.cache_clear()
    try:
        for fn in (publisher.publish, publisher._zip_html, quick.run_quick_edit):
            assert artifact_bundle.multi_file_kwargs(fn) == {"multi_file": True}, fn.__name__
    finally:
        get_app_settings.cache_clear()


# ── a request path is decoded once, then held to the bundle rules ─────────

# Each is sent raw; the framework decodes %xx once and the route never again.
HOSTILE_PATHS = [
    "..%2Fsecret.txt",
    "..%2F..%2Fsecret.txt",
    "%2e%2e/secret.txt",
    "%2E%2E%2Fsecret.txt",
    "assets%2F..%2F..%2Fsecret.txt",
    "assets%5Clogo.svg",
    "..%5Csecret.txt",
    "%2Fetc%2Fpasswd",
    "/etc/passwd",
    "assets//logo.svg",
    ".env",
    "assets/.hidden.svg",
    ".revisions/manifest.json",
    "metadata.json",
    "assets/link.svg",
]


def _hostile_folder(folder: Path, tmp_path: Path) -> None:
    (folder.parent / "secret.txt").write_text("outside")
    (folder / ".env").write_text("SECRET=1")
    (folder / "assets" / ".hidden.svg").write_text(LOGO_V1)
    outside = tmp_path / "outside.svg"
    outside.write_text("<svg>outside</svg>")
    os.symlink(outside, folder / "assets" / "link.svg")
    # A real folder literally named "%2e%2e": a double-encoded request names
    # it, never "..".
    (folder / "%2e%2e").mkdir()
    (folder / "%2e%2e" / "x.css").write_text("literal")


@pytest.fixture
def raw_get(monkeypatch):
    """GET a raw URL through the app as a server sees it: the path decoded
    once (Starlette's TestClient decodes a second time, which would hide a
    double decode in the route)."""
    import httpx

    from cowork.server import create_app

    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    app = create_app()

    async def get(url: str) -> httpx.Response:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as http:
            return await http.get(url)

    yield get
    get_app_settings.cache_clear()


@pytest.mark.parametrize("raw", HOSTILE_PATHS)
async def test_revision_files_decode_once_and_refuse_path_tricks(raw_get, deck, monkeypatch, tmp_path, raw):
    folder, metadata, artifact_id = deck
    _hostile_folder(folder, tmp_path)
    _owned(monkeypatch, deck)
    revision = current_source(folder, metadata, artifact_id)["revision"]

    response = await raw_get(_url(artifact_id, f"/revisions/{revision['id']}/files/") + raw)

    assert response.status_code in {404, 400}, raw
    assert b"outside" not in response.content and b"SECRET" not in response.content


async def test_a_double_encoded_dot_dot_is_a_literal_name(raw_get, deck, monkeypatch, tmp_path):
    folder, metadata, artifact_id = deck
    _hostile_folder(folder, tmp_path)
    _owned(monkeypatch, deck)
    revision = current_source(folder, metadata, artifact_id)["revision"]

    response = await raw_get(_url(artifact_id, f"/revisions/{revision['id']}/files/%252e%252e/x.css"))

    assert response.status_code == 200
    assert response.content == b"literal"


def _serve_drafts_from(monkeypatch, tmp_path):
    """A page's draft folder in the layout the pinned open walks, with the
    hostile names beside it; the /drafts lookup finds it."""
    from draft_host_support import make_artifact, reviewed_and_read

    source, folder, metadata = make_artifact(
        tmp_path / "drafts",
        files={"index.html": PAGE, "assets/logo.svg": LOGO_V1},
        metadata={"type": "html-app", "primary": "index.html"},
    )
    _hostile_folder(folder, tmp_path)
    monkeypatch.setattr(
        workspace_ep, "review_artifact_and_read",
        reviewed_and_read(lambda *_args: (source, folder, metadata, True)),
    )


def _drafts_url(raw: str) -> str:
    return "/api/v1/artifacts/drafts/local/0123456789abcdef0123456789abcdef/" + raw


@pytest.mark.parametrize("raw", HOSTILE_PATHS)
async def test_drafts_decode_once_and_refuse_path_tricks(raw_get, monkeypatch, tmp_path, raw):
    _serve_drafts_from(monkeypatch, tmp_path)

    response = await raw_get(_drafts_url(raw))

    assert response.status_code in {404, 400}, raw
    assert b"outside" not in response.content and b"SECRET" not in response.content


async def test_drafts_serve_a_double_encoded_name_literally(raw_get, monkeypatch, tmp_path):
    _serve_drafts_from(monkeypatch, tmp_path)

    literal = await raw_get(_drafts_url("%252e%252e/x.css"))
    assert (literal.status_code, literal.content) == (200, b"literal")
    assert (await raw_get(_drafts_url("assets/logo.svg"))).content == LOGO_V1.encode()


@pytest.mark.parametrize("tail", ["/files", "/download", "/download?format=page"])
def test_a_symlinked_artifact_folder_is_not_found(client, deck, monkeypatch, tmp_path, tail):
    folder, metadata, artifact_id = deck
    alias = tmp_path / "alias"
    os.symlink(folder, alias)
    _owned(monkeypatch, (alias, metadata, artifact_id))

    assert client.get(_url(artifact_id, tail)).status_code == 404


# ── review fixes ──────────────────────────────────────────────────────────


def test_restore_never_removes_another_page_or_the_primary(deck):
    folder, metadata, artifact_id = deck
    first = current_source(folder, metadata, artifact_id)["revision"]
    (folder / "about.html").write_text("<h1>about</h1>")
    (folder / "assets" / "extra.svg").write_text(LOGO_V2)
    head = current_source(folder, metadata, artifact_id)["revision"]

    restore_revision(folder, metadata, artifact_id, first["id"], expected_revision_id=head["id"])

    assert (folder / "about.html").read_text() == "<h1>about</h1>"
    assert not (folder / "assets" / "extra.svg").exists()


def test_a_restore_whose_page_fails_to_land_puts_the_files_back(deck, monkeypatch):
    folder, metadata, artifact_id = deck
    first = current_source(folder, metadata, artifact_id)["revision"]
    (folder / "index.html").write_text("<h1>v2</h1>")
    (folder / "assets" / "logo.svg").write_text(LOGO_V2)
    (folder / "assets" / "new.svg").write_text("<svg/>")
    head = current_source(folder, metadata, artifact_id)["revision"]

    def fail(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(revisions, "_commit_source_revision", fail)
    with pytest.raises(OSError):
        restore_revision(folder, metadata, artifact_id, first["id"], expected_revision_id=head["id"])

    assert (folder / "assets" / "logo.svg").read_text() == LOGO_V2
    assert (folder / "assets" / "new.svg").read_text() == "<svg/>"
    assert (folder / "index.html").read_text() == "<h1>v2</h1>"


def test_a_write_that_fails_midway_puts_back_what_it_changed(deck, monkeypatch):
    folder, metadata, artifact_id = deck
    first = current_source(folder, metadata, artifact_id)["revision"]
    (folder / "assets" / "logo.svg").write_text(LOGO_V2)
    (folder / "styles" / "deck.css").write_text("h1 { color: red }")
    head = current_source(folder, metadata, artifact_id)["revision"]
    real_write = revisions.write_confined
    calls = []

    def flaky(folder_, rel, content):
        calls.append(rel)
        if len(calls) == 2:
            raise OSError("disk full")
        real_write(folder_, rel, content)

    monkeypatch.setattr(revisions, "write_confined", flaky)
    with pytest.raises(RevisionValidationError):
        restore_revision(folder, metadata, artifact_id, first["id"], expected_revision_id=head["id"])
    monkeypatch.setattr(revisions, "write_confined", real_write)

    assert (folder / "assets" / "logo.svg").read_text() == LOGO_V2
    assert (folder / "styles" / "deck.css").read_text() == "h1 { color: red }"


def test_an_unreadable_sibling_record_prunes_nothing(deck, monkeypatch):
    """A kept revision whose record can't be read: which blobs it needs is
    unknown, so pruning keeps every blob rather than lose its files."""
    folder, metadata, artifact_id = deck
    monkeypatch.setattr(revisions, "MAX_REVISIONS", 2)
    current_source(folder, metadata, artifact_id)
    (folder / "assets" / "logo.svg").write_text(LOGO_V2)
    kept = current_source(folder, metadata, artifact_id)["revision"]
    (folder / JOURNAL_DIRNAME / "blobs" / kept["bundleHash"]).write_bytes(b"not a record")

    (folder / "assets" / "logo.svg").write_text("<svg>3</svg>")
    current_source(folder, metadata, artifact_id)

    assert len(list_revisions(folder)) == 2
    blobs = _blobs(folder)
    assert _sha(LOGO_V2) in blobs and _sha(LOGO_V1) in blobs


def test_a_long_path_in_a_sibling_record_is_refused():
    long_path = "a/" * 600 + "x.css"
    raw = artifact_bundle.encode_siblings([artifact_bundle.Sibling(path=long_path, sha256="0" * 64, size=1)])
    assert artifact_bundle.decode_siblings(raw, primary="index.html") is None
    assert artifact_bundle.MAX_SIBLING_RECORD_BYTES >= artifact_bundle.MAX_FILES * artifact_bundle.MAX_PATH_CHARS


@pytest.mark.parametrize("primary", [".env", "prd.md", "backend.log", "credentials.json", ".revisions/manifest.json"])
def test_a_primary_off_the_rules_is_never_read_whole(tmp_path, primary):
    folder, metadata, _ = _make(tmp_path, {"index.html": PAGE, primary: "SECRET=1"}, kind="document")
    metadata = metadata.with_value("primary", primary)
    with pytest.raises(artifact_bundle.BundleUnavailable):
        artifact_bundle.list_files(folder, metadata)
    with pytest.raises(artifact_bundle.BundleUnavailable):
        artifact_bundle.build_download(folder, metadata, "page")


def test_an_html_app_whose_primary_is_not_a_page_is_refused(deck):
    folder, metadata, _ = deck
    with pytest.raises(artifact_bundle.BundleUnavailable):
        artifact_bundle.list_files(folder, metadata.with_value("primary", "data/sales.json"))


def test_the_page_download_is_sandboxed(client, deck, monkeypatch):
    _owned(monkeypatch, deck)
    response = client.get(_url(deck[2], "/download?format=page"))
    assert response.headers["content-security-policy"] == "sandbox"
    assert response.headers["x-content-type-options"] == "nosniff"


def test_a_legacy_revisions_sibling_is_labelled_current(client, deck, monkeypatch):
    folder, metadata, artifact_id = deck
    _owned(monkeypatch, deck)
    first = current_source(folder, metadata, artifact_id)["revision"]
    manifest_path = folder / JOURNAL_DIRNAME / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for entry in manifest["revisions"]:
        entry.pop("bundleHash", None)
    manifest_path.write_text(json.dumps(manifest))

    legacy = client.get(_url(artifact_id, f"/revisions/{first['id']}/files/assets/logo.svg"))
    page = client.get(_url(artifact_id, f"/revisions/{first['id']}/files/index.html"))

    assert legacy.headers["x-cowork-revision-file"] == "current"
    assert "x-cowork-revision-file" not in page.headers


def test_the_listing_is_cached_until_a_file_changes(deck, monkeypatch):
    folder, metadata, _ = deck
    artifact_bundle._LISTINGS.clear()
    calls = []
    real = anton_bundle.bundle_files

    def counted(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(anton_bundle, "bundle_files", counted)
    first = artifact_bundle.bundle_listing(folder, "index.html")
    assert artifact_bundle.bundle_listing(folder, "index.html") == first
    assert len(calls) == 1
    (folder / "assets" / "logo.svg").write_text(LOGO_V2 + " ")
    changed = artifact_bundle.bundle_listing(folder, "index.html")
    assert len(calls) == 2
    assert changed != first


def test_a_cards_head_revision_never_hashes_the_bundle(deck, monkeypatch):
    folder, metadata, artifact_id = deck
    first = current_source(folder, metadata, artifact_id)["revision"]

    def refuse(*_a, **_k):
        raise AssertionError("head_revision_id listed the bundle")

    monkeypatch.setattr(revisions, "bundle_listing", refuse)
    assert revisions.head_revision_id(folder, "index.html") == first["id"]


# ── the folder a route pinned is the folder read ───────────────────────────


def _two_tenants(tmp_path):
    """Two projects, each with an artifact folder named "deck"."""
    from cowork.services.artifacts import ProjectArtifacts

    roots = {}
    for who in ("mine", "theirs"):
        project = tmp_path / who
        base = project / ".anton" / "artifacts"
        folder = base / "deck"
        (folder / "assets").mkdir(parents=True)
        (folder / "index.html").write_text(f"<h1>{who}</h1>")
        (folder / "assets" / "logo.svg").write_text(f"<svg>{who}</svg>")
        (folder / "metadata.json").write_text(json.dumps({"type": "html-app", "primary": "index.html", "slug": "deck"}))
        roots[who] = (
            ProjectArtifacts(base=base, project_id=None, project_name=who, trusted_anchor=project, root_parts=(".anton", "artifacts")),
            folder,
        )
    return roots


def test_a_swapped_artifacts_base_is_refused_before_reading(tmp_path):
    roots = _two_tenants(tmp_path)
    source, folder = roots["mine"]
    base = folder.parent
    os.rename(base, base.with_name("artifacts-old"))
    os.symlink(roots["theirs"][1].parent, base)
    metadata = ArtifactMetadata.model_validate({"type": "html-app", "primary": "index.html"})

    with pytest.raises(artifact_bundle.BundleUnavailable):
        artifact_bundle.run_trusted(source, folder, artifact_bundle.list_files, folder, metadata)


def test_a_base_swapped_during_a_read_fails_closed(tmp_path, monkeypatch):
    roots = _two_tenants(tmp_path)
    source, folder = roots["mine"]
    base = folder.parent
    metadata = ArtifactMetadata.model_validate({"type": "html-app", "primary": "index.html"})
    artifact_bundle._LISTINGS.clear()
    real = anton_bundle.bundle_files

    def swap_then_list(*a, **k):
        os.rename(base, base.with_name("artifacts-old"))
        os.symlink(roots["theirs"][1].parent, base)
        return real(*a, **k)

    monkeypatch.setattr(anton_bundle, "bundle_files", swap_then_list)
    with pytest.raises(artifact_bundle.BundleUnavailable):
        artifact_bundle.run_trusted(source, folder, artifact_bundle.list_files, folder, metadata)


def test_a_restore_into_a_swapped_folder_writes_nothing(tmp_path):
    roots = _two_tenants(tmp_path)
    source, folder = roots["mine"]
    their_logo = roots["theirs"][1] / "assets" / "logo.svg"
    with pytest.raises(artifact_bundle.BundleUnavailable):
        with artifact_bundle.trusted_folder(source, folder):
            base = folder.parent
            os.rename(base, base.with_name("artifacts-old"))
            os.symlink(roots["theirs"][1].parent, base)
            artifact_bundle.write_confined(folder, "assets/logo.svg", b"<svg>overwritten</svg>")
    assert their_logo.read_text() == "<svg>theirs</svg>"
