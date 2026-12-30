"""Tests for the published-artifact `modified` badge + update flow (2026-06-23)."""

import inspect
import json
import os
import sys
from pathlib import Path

import pytest

from cowork.db.scoped import LOCAL_SCOPE
from cowork.schemas.artifact_access import ArtifactAccessRequest
from cowork.services.artifact_metadata import ArtifactMetadata
from cowork.services.artifacts import _content_mtime, _user_files_with_mtimes

#: Frames the deep tree test leaves above the stack it starts on, and levels
#: its tree goes past the limit that leaves.
DEEP_TREE_STACK_HEADROOM = 100


def _touch(path: Path, mtime: float) -> None:
    os.utime(path, (mtime, mtime))


def test_content_mtime_is_max_over_user_files(tmp_path: Path):
    (tmp_path / "metadata.json").write_text(
        json.dumps({"id": "a", "type": "html-app", "primary": "index.html"}), encoding="utf-8"
    )
    a = tmp_path / "index.html"
    a.write_text("<h1>hi</h1>", encoding="utf-8")
    b = tmp_path / "data.csv"
    b.write_text("x,y\n1,2\n", encoding="utf-8")
    _touch(a, 1000.0)
    _touch(b, 2000.0)
    # Housekeeping files must not count toward the content mtime.
    pub = tmp_path / ".published.json"
    pub.write_text("{}", encoding="utf-8")
    _touch(pub, 9999.0)
    assert _content_mtime(tmp_path) == 2000


def test_content_mtime_empty_folder_is_zero(tmp_path: Path):
    (tmp_path / "metadata.json").write_text(
        json.dumps({"id": "a", "type": "mixed"}), encoding="utf-8"
    )
    assert _content_mtime(tmp_path) == 0


def _rmtree_iterative(root: Path) -> None:
    """Non-recursive rmtree: `shutil.rmtree` itself recurses per directory
    level, so it blows the same limit on a tree deep enough to test _walk."""
    dirs = [root]
    stack = [root]
    while stack:
        current = stack.pop()
        for entry in os.scandir(current):
            if entry.is_dir(follow_symlinks=False):
                child = Path(entry.path)
                stack.append(child)
                dirs.append(child)
            else:
                os.remove(entry.path)
    for d in reversed(dirs):
        os.rmdir(d)


def test_user_files_with_mtimes_survives_a_deep_tree(tmp_path: Path):
    """ENG-2436 follow-up: a folder deep enough to exceed the recursion limit
    must not 500 the whole artifact list. `Path.mkdir(parents=True)` is itself
    recursive and would blow up building the fixture, so build depth-first with
    one `os.mkdir` per level instead. Torn down the same way afterwards —
    pytest's own tmp_path cleanup uses `shutil.rmtree`, which would otherwise
    hit the very RecursionError this test exists to rule out.

    The test lowers the recursion limit for its own run rather than building
    past the default one: 1,200 levels of `/d` make a 2,400-byte path, and
    macOS refuses a path over 1,024 bytes. A walker that recursed once per
    level still runs out of stack at this depth.
    """
    limit = len(inspect.stack(0)) + DEEP_TREE_STACK_HEADROOM
    depth = limit + DEEP_TREE_STACK_HEADROOM
    root = tmp_path / "deep"
    root.mkdir()
    current = root
    for _ in range(depth):
        # A single-char component name keeps the path well under PATH_MAX at
        # this depth; the tree's depth is what matters here, not its names.
        current = current / "d"
        os.mkdir(current)
    bottom_file = current / "index.html"
    bottom_file.write_text("<h1>deep</h1>", encoding="utf-8")

    previous_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(limit)
    try:
        files = [p for p, _ in _user_files_with_mtimes(root)]
    finally:
        sys.setrecursionlimit(previous_limit)
        _rmtree_iterative(root)
    assert bottom_file in files


def test_prepare_artifact_card_walks_folder_once(tmp_path: Path, monkeypatch):
    """the card builder must walk an artifact's folder exactly once,
    not once per helper (files, mtime, is_live) it used to call separately."""
    import cowork.services.artifacts as artifacts_mod

    artifact_id = "12345678-1234-5678-1234-567812345678"
    (tmp_path / "index.html").write_text("<h1>hi</h1>", encoding="utf-8")
    meta = {"id": artifact_id, "type": "html-app", "primary": "index.html"}
    (tmp_path / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    calls = []
    original = artifacts_mod._user_files_with_mtimes

    def counting_walker(folder):
        calls.append(folder)
        return original(folder)

    monkeypatch.setattr(artifacts_mod, "_user_files_with_mtimes", counting_walker)

    prepared = artifacts_mod._prepare_artifact_card(
        tmp_path,
        0,
        artifact_id=artifact_id,
        meta=ArtifactMetadata.model_validate(meta),
        project_id=None,
        project_name="proj",
        pinned_folder=None,
        pinned_root=None,
        scope=LOCAL_SCOPE,
    )

    assert prepared is not None
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# Task 2: compute_publish_md5
# ---------------------------------------------------------------------------

import hashlib
from contextlib import ExitStack
from unittest.mock import patch

import cowork.services.publish as publish_mod
from anton.publisher import _zip_html


def _make_static_html(tmp_path: Path, body: str = "<h1>hi</h1>") -> Path:
    """A folder-based static HTML artifact: metadata.json + index.html at root."""
    root = tmp_path / "static-art"
    root.mkdir()
    (root / "metadata.json").write_text(
        json.dumps({"id": "static-art", "type": "html-app", "primary": "index.html"}),
        encoding="utf-8",
    )
    (root / "index.html").write_text(body, encoding="utf-8")
    return root


def _patch_scan(container: Path):
    return patch("cowork.services.artifacts._scan_artifact_dirs", lambda *, scope: [container])


def _patch_publish_scan(container: Path):
    """publish.py binds `_artifact_dirs_for` at import, so patching only the
    artifacts module leaves its own reference pointing at the real projects
    root — which `desktop_publish_context` then scans and finds nothing in."""
    return patch.object(publish_mod, "_artifact_dirs_for", lambda *, scope, adopted=(): [container])


def _publish(root: Path, container: Path, **kw):
    """Publish the way the desktop endpoints do: resolve first, then publish."""
    return publish_mod.publish_artifact(
        root, artifacts_base=container, api_key="fake-key",
        publish_url="https://4nton.ai", **kw,
    )


def test_compute_publish_md5_matches_zip_md5(tmp_path: Path):
    root = _make_static_html(tmp_path)
    # Reference md5: exactly what the lambda stores — md5 of the zip bytes
    # anton produces for the primary file.
    expected = hashlib.md5(_zip_html(root / "index.html")).hexdigest()
    got = publish_mod.compute_publish_md5(root, artifacts_base=tmp_path)
    assert got == expected


def test_compute_publish_md5_unresolvable_returns_none(tmp_path: Path):
    # A folder that isn't an artifact -> the target resolver raises -> None
    # ("can't tell"), so no caller ever flags it as modified on a guess.
    got = publish_mod.compute_publish_md5(tmp_path / "nope", artifacts_base=tmp_path)
    assert got is None


# ---------------------------------------------------------------------------
# Task 3: publish_artifact records published_mtime
# ---------------------------------------------------------------------------

from pydantic import SecretStr


class _FakeUserSettings:
    minds_api_key = SecretStr("test-key")
    minds_url = "https://api.mindshub.ai/v1"
    openai_base_url = ""
    openai_api_key = None
    publish_url = ""  # empty → derived from the provider endpoint


class _FakeAppSettings:
    publish_token = None
    deployment_kind = None

    class connector:  # noqa: N801
        vault_dir = "/tmp/does-not-matter"


def _patched_publish(container: Path, view_url="https://4nton.ai/a/uuid-1",
                     report_id="uuid-1", md5="m1"):
    stack = ExitStack()
    stack.enter_context(_patch_scan(container))
    stack.enter_context(_patch_publish_scan(container))
    stack.enter_context(patch.object(publish_mod, "get_user_settings", lambda: _FakeUserSettings()))
    stack.enter_context(patch.object(publish_mod, "get_app_settings", lambda: _FakeAppSettings()))
    stack.enter_context(patch.object(publish_mod, "_load_state", lambda *, scope: {}))
    stack.enter_context(patch.object(publish_mod, "_save_state", lambda state, *, scope: None))
    stack.enter_context(patch("anton.core.datasources.data_vault.LocalDataVault", lambda *a, **k: object()))
    stack.enter_context(
        patch("anton.publisher.publish",
              lambda *a, **k: {"view_url": view_url, "report_id": report_id, "md5": md5})
    )
    return stack


def test_publish_records_published_mtime(tmp_path: Path):
    root = _make_static_html(tmp_path)
    expected_mtime = publish_mod._content_mtime(root)
    with _patched_publish(tmp_path):
        _publish(root, tmp_path)
    entry = json.loads((root / ".published.json").read_text(encoding="utf-8"))["index.html"]
    assert entry["published_mtime"] == expected_mtime
    assert entry["last_md5"] == "m1"


# ---------------------------------------------------------------------------
# Task 4: card_for_folder `modified` flag
# ---------------------------------------------------------------------------

from cowork.services.artifacts import card_for_folder


def _publish_static(tmp_path: Path) -> Path:
    """Make + publish a static artifact, returning its folder."""
    root = _make_static_html(tmp_path)
    with _patched_publish(tmp_path, md5=hashlib.md5(_zip_html(root / "index.html")).hexdigest()):
        _publish(root, tmp_path)
    return root


def test_modified_false_when_unchanged(tmp_path: Path):
    root = _publish_static(tmp_path)
    with _patch_scan(tmp_path):
        card = card_for_folder(root, scope=LOCAL_SCOPE).to_json()
    assert card["modified"] is False


def test_modified_false_for_unpublished(tmp_path: Path):
    root = _make_static_html(tmp_path)  # never published
    with _patch_scan(tmp_path):
        card = card_for_folder(root, scope=LOCAL_SCOPE).to_json()
    assert card["modified"] is False


def test_modified_true_after_content_change(tmp_path: Path):
    root = _publish_static(tmp_path)
    # Change content AND bump mtime past published_mtime.
    idx = root / "index.html"
    idx.write_text("<h1>CHANGED</h1>", encoding="utf-8")
    _touch(idx, publish_mod._content_mtime(root) + 100)
    with _patch_scan(tmp_path):
        card = card_for_folder(root, scope=LOCAL_SCOPE).to_json()
    assert card["modified"] is True


def test_touch_without_change_self_heals(tmp_path: Path):
    root = _publish_static(tmp_path)
    pub = root / ".published.json"
    old = json.loads(pub.read_text(encoding="utf-8"))["index.html"]["published_mtime"]
    # Bump mtime but keep identical content (md5 will match).
    idx = root / "index.html"
    _touch(idx, old + 100)
    with _patch_scan(tmp_path):
        card = card_for_folder(root, scope=LOCAL_SCOPE).to_json()
    assert card["modified"] is False
    # Self-heal: published_mtime advanced so the next listing hits the cheap gate.
    healed = json.loads(pub.read_text(encoding="utf-8"))["index.html"]["published_mtime"]
    assert healed >= old + 100


# ---------------------------------------------------------------------------
# Task 5: update_artifact service
# ---------------------------------------------------------------------------


def test_update_reuses_report_id_and_refreshes_state(tmp_path: Path):
    root = _make_static_html(tmp_path)
    # Pre-existing published record (public).
    (root / ".published.json").write_text(
        json.dumps({"index.html": {
            "report_id": "uuid-1", "url": "https://4nton.ai/a/uuid-1",
            "last_md5": "old", "published": True, "mode": "public",
            "published_mtime": 1,
        }}),
        encoding="utf-8",
    )
    seen = {}

    def _spy_publish(*a, **k):
        seen["report_id"] = k.get("report_id")
        seen["access"] = k.get("access")
        return {"view_url": "https://4nton.ai/a/uuid-1", "report_id": "uuid-1", "md5": "new"}

    with ExitStack() as stack:
        stack.enter_context(_patch_scan(tmp_path))
        stack.enter_context(_patch_publish_scan(tmp_path))
        stack.enter_context(patch.object(publish_mod, "get_user_settings", lambda: _FakeUserSettings()))
        stack.enter_context(patch.object(publish_mod, "get_app_settings", lambda: _FakeAppSettings()))
        stack.enter_context(patch.object(publish_mod, "_load_state", lambda *, scope: {}))
        stack.enter_context(patch.object(publish_mod, "_save_state", lambda state, *, scope: None))
        stack.enter_context(patch("anton.core.datasources.data_vault.LocalDataVault", lambda *a, **k: object()))
        stack.enter_context(patch("anton.publisher.publish", _spy_publish))
        out = publish_mod.update_artifact(str(root), scope=LOCAL_SCOPE)

    assert seen["report_id"] == "uuid-1"          # same anchor -> AWS update
    assert out["status"] == "ok"
    entry = json.loads((root / ".published.json").read_text(encoding="utf-8"))["index.html"]
    assert entry["last_md5"] == "new"             # hash refreshed
    assert entry["published_mtime"] == publish_mod._content_mtime(root)  # snapshot refreshed
    assert entry["mode"] == "public"


def test_update_preserves_password_access(tmp_path: Path):
    root = _make_static_html(tmp_path)
    (root / ".published.json").write_text(
        json.dumps({"index.html": {
            "report_id": "uuid-1", "url": "https://4nton.ai/a/uuid-1",
            "last_md5": "old", "published": True, "mode": "password",
            "requires_password": True, "access_password": "s3cret", "pwd_version": 2,
            "published_mtime": 1,
        }}),
        encoding="utf-8",
    )
    seen = {}

    def _spy_publish(*a, **k):
        seen["access"] = k.get("access")
        return {"view_url": "https://4nton.ai/a/uuid-1", "report_id": "uuid-1", "md5": "new"}

    with ExitStack() as stack:
        stack.enter_context(_patch_scan(tmp_path))
        stack.enter_context(_patch_publish_scan(tmp_path))
        stack.enter_context(patch.object(publish_mod, "get_user_settings", lambda: _FakeUserSettings()))
        stack.enter_context(patch.object(publish_mod, "get_app_settings", lambda: _FakeAppSettings()))
        stack.enter_context(patch.object(publish_mod, "_load_state", lambda *, scope: {}))
        stack.enter_context(patch.object(publish_mod, "_save_state", lambda state, *, scope: None))
        stack.enter_context(patch("anton.core.datasources.data_vault.LocalDataVault", lambda *a, **k: object()))
        stack.enter_context(patch("anton.publisher.publish", _spy_publish))
        publish_mod.update_artifact(str(root), scope=LOCAL_SCOPE)

    assert seen["access"] == {"mode": "password", "password": "s3cret"}
    entry = json.loads((root / ".published.json").read_text(encoding="utf-8"))["index.html"]
    assert entry["mode"] == "password"
    assert entry["access_password"] == "s3cret"


def test_update_leaves_the_state_write_to_publish(tmp_path: Path):
    # publish_artifact saves the entry, published_mtime included, under its
    # folder lock. A second write after it returns would save a map read
    # outside that lock, so update leaves .published.json as publish left it.
    root = _make_static_html(tmp_path)
    published_json = root / ".published.json"
    published_json.write_text(
        json.dumps({"index.html": {
            "report_id": "uuid-1", "url": "https://4nton.ai/a/uuid-1",
            "last_md5": "old", "published": True, "mode": "public",
            "published_mtime": 1,
        }}),
        encoding="utf-8",
    )
    before = published_json.read_bytes()

    with ExitStack() as stack:
        stack.enter_context(_patch_scan(tmp_path))
        stack.enter_context(_patch_publish_scan(tmp_path))
        stack.enter_context(patch.object(
            publish_mod, "desktop_publish_credential", lambda: ("key", "https://4nton.ai")
        ))
        stack.enter_context(patch.object(
            publish_mod, "publish_artifact", lambda *args, **kwargs: {"status": "ok"}
        ))
        out = publish_mod.update_artifact(str(root), scope=LOCAL_SCOPE)

    assert out == {"status": "ok"}
    assert published_json.read_bytes() == before


def test_update_unpublished_raises(tmp_path: Path):
    import pytest
    root = _make_static_html(tmp_path)  # no .published.json at all
    with _patch_scan(tmp_path):
        with pytest.raises(FileNotFoundError):
            publish_mod.update_artifact(str(root), scope=LOCAL_SCOPE)


# ---------------------------------------------------------------------------
# Task 6: POST /publish/update endpoint
# ---------------------------------------------------------------------------


def test_update_endpoint_delegates(tmp_path: Path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from cowork.api.v1.endpoints import publish as publish_ep

    app = FastAPI()
    app.include_router(publish_ep.router, prefix="/api/v1/publish")
    client = TestClient(app)

    captured = {}

    def _fake_update(path, *, scope, approved_datasources=None, adopted=()):
        captured["path"] = path
        captured["scope"] = scope
        captured["approved_datasources"] = approved_datasources
        return {"status": "ok", "url": "https://4nton.ai/a/uuid-1"}

    with patch.object(publish_ep, "_update", _fake_update):
        res = client.post("/api/v1/publish/update", json={"path": "/some/art"})
    assert res.status_code == 200
    assert res.json()["url"] == "https://4nton.ai/a/uuid-1"
    assert captured["path"] == "/some/art"
    # The request's own scope, which resolves the path; no person here.
    assert captured["scope"] == LOCAL_SCOPE
    assert captured["approved_datasources"] is None


def test_update_endpoint_404_when_not_published(tmp_path: Path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from cowork.api.v1.endpoints import publish as publish_ep

    app = FastAPI()
    app.include_router(publish_ep.router, prefix="/api/v1/publish")
    client = TestClient(app)

    def _raise(path, *, scope, approved_datasources=None, adopted=()):
        raise FileNotFoundError("No published version to update")

    with patch.object(publish_ep, "_update", _raise):
        res = client.post("/api/v1/publish/update", json={"path": "/some/art"})
    assert res.status_code == 404


# ---------------------------------------------------------------------------
# Task 6: artifact_status — the preview viewer's live in-place refresh (ENG-468)
# ---------------------------------------------------------------------------

from cowork.services.artifacts import artifact_status as _artifact_status


def artifact_status(raw_path: str, *, scope) -> dict:
    """The service's status as the wire carries it, under the app's names."""
    return _artifact_status(raw_path, scope=scope).model_dump(by_alias=True, mode="json")


def test_artifact_status_unpublished(tmp_path: Path):
    root = _make_static_html(tmp_path)  # never published
    with _patch_scan(tmp_path):
        s = artifact_status(str(root), scope=LOCAL_SCOPE)
    assert s["publishedUrl"] == ""
    assert s["modified"] is False
    assert s["accessMode"] == "public"
    assert s["accessProtected"] is False


def test_artifact_status_published_unmodified(tmp_path: Path):
    root = _publish_static(tmp_path)
    with _patch_scan(tmp_path):
        s = artifact_status(str(root), scope=LOCAL_SCOPE)
    assert s["publishedUrl"]            # carries the view_url
    assert s["modified"] is False


def test_artifact_status_modified_after_change(tmp_path: Path):
    root = _publish_static(tmp_path)
    idx = root / "index.html"
    idx.write_text("<h1>CHANGED</h1>", encoding="utf-8")
    _touch(idx, publish_mod._content_mtime(root) + 100)
    with _patch_scan(tmp_path):
        s = artifact_status(str(root), scope=LOCAL_SCOPE)
    assert s["modified"] is True
    assert s["publishedUrl"]            # still published


def test_artifact_status_unknown_path_is_blank(tmp_path: Path):
    # A path that can't be resolved → blank default, never raises.
    with _patch_scan(tmp_path):
        s = artifact_status(str(tmp_path / "does-not-exist"), scope=LOCAL_SCOPE)
    assert s["publishedUrl"] == ""
    assert s["modified"] is False
    assert s["accessMode"] == "public"


def test_artifact_status_leaves_an_audience_the_card_does_not_know_null(tmp_path: Path, monkeypatch):
    """In MindsHub mode a restricted artifact's card doesn't know who it is
    shared with and answers null, so its status answers null too, never a
    false that would say the artifact is shared with nobody."""
    from cowork.services import artifacts

    root = _make_static_html(tmp_path)
    (root / ".published.json").write_text(json.dumps({"index.html": {
        "report_id": "rid", "url": "https://4nton.ai/a/rid", "published": True,
        "mode": "restricted", "emails": [], "org_allowed": False, "owner_only": True,
    }}), encoding="utf-8")
    monkeypatch.setattr(artifacts, "_org_mode", lambda: True)
    with _patch_scan(tmp_path):
        s = artifact_status(str(root), scope=LOCAL_SCOPE)
    assert (s["accessMode"], s["orgAllowed"], s["ownerOnly"]) == ("restricted", None, None)
    assert "accessPassword" not in s


def test_artifact_status_loose_file_never_leaks_password(tmp_path: Path):
    # Loose file (no metadata.json) published password-protected → exercises
    # the card_for_folder-is-None fallback. The owner-only plaintext password
    # must NOT appear in the status response.
    f = tmp_path / "page.html"
    f.write_text("<h1>hi</h1>", encoding="utf-8")
    (tmp_path / ".published.json").write_text(
        json.dumps({
            "page.html": {
                "report_id": "rid", "url": "https://4nton.ai/a/rid", "published": True,
                "mode": "password", "requires_password": True,
                "access_password": "s3cret", "pwd_version": 1,
            }
        }),
        encoding="utf-8",
    )
    with _patch_scan(tmp_path):
        s = artifact_status(str(f), scope=LOCAL_SCOPE)
    assert s["accessMode"] == "password"
    assert s["accessProtected"] is True
    assert s["publishedUrl"] == "https://4nton.ai/a/rid"
    assert "accessPassword" not in s        # plaintext must never leak


# ---------------------------------------------------------------------------
# Task 1: deterministic publish bundle (anton.publisher._write_scrubbed)
# ---------------------------------------------------------------------------

import time

from anton.publisher import _zip_fullstack


def _make_fullstack(tmp_path: Path) -> Path:
    """A folder-based fullstack artifact: metadata.json + backend.py +
    static/index.html (text) + static/logo.png (binary)."""
    root = tmp_path / "fullstack-art"
    (root / "static").mkdir(parents=True)
    (root / "metadata.json").write_text(
        json.dumps({
            "id": "fullstack-art",
            "type": "fullstack-stateful-app",
            "primary": "static/index.html",
        }),
        encoding="utf-8",
    )
    (root / "backend.py").write_text("print('hi')\n", encoding="utf-8")
    (root / "static" / "index.html").write_text("<h1>hi</h1>", encoding="utf-8")
    (root / "static" / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"fakepng")
    return root


def test_publish_bundle_md5_is_time_independent(tmp_path: Path):
    """The bundle md5 must depend only on content + arcname, never on the
    wall clock (the root cause of the false 'Unpublished changes' badge)."""
    root = _make_fullstack(tmp_path)

    # Two builds under two very different "current times" AND two different
    # mtimes for the binary asset. A content-deterministic bundle must hash
    # identically; the old writestr(str, ...) path stamps localtime and fails.
    t_early = time.struct_time((2020, 1, 1, 0, 0, 0, 2, 1, 0))
    t_late = time.struct_time((2099, 6, 15, 12, 30, 0, 0, 166, 0))

    with patch("time.localtime", return_value=t_early):
        _touch(root / "static" / "logo.png", 1_000_000.0)
        first = hashlib.md5(_zip_fullstack(root)[0]).hexdigest()

    with patch("time.localtime", return_value=t_late):
        _touch(root / "static" / "logo.png", 2_000_000.0)
        second = hashlib.md5(_zip_fullstack(root)[0]).hexdigest()

    assert first == second


# ---------------------------------------------------------------------------
# Non-content files excluded from the mtime gate
# ---------------------------------------------------------------------------

from anton.core.artifacts.internal_files import NON_CONTENT_NAMES
from anton.publisher import _FULLSTACK_EXCLUDED
from cowork.api.v1.endpoints.artifact_workspace import _PRIVATE_DRAFT_ENTRIES
from cowork.services.artifacts import _user_files, content_mtime_ns


def _publish_fullstack(tmp_path: Path) -> Path:
    """Make + publish a fullstack artifact, returning its folder. last_md5 is
    the real bundle md5 (what the server would store)."""
    root = _make_fullstack(tmp_path)
    md5 = hashlib.md5(_zip_fullstack(root)[0]).hexdigest()
    with _patched_publish(tmp_path, md5=md5):
        _publish(root, tmp_path)
    return root


def test_fullstack_modified_false_when_only_backend_log_changes(tmp_path: Path):
    """A running backend constantly rewrites backend.log; that must NOT make a
    published artifact look modified."""
    root = _publish_fullstack(tmp_path)
    # Simulate the live backend writing its log far into the future.
    log = root / "backend.log"
    log.write_text("server started\n", encoding="utf-8")
    _touch(log, publish_mod._content_mtime(root) + 10_000)
    with _patch_scan(tmp_path):
        card = card_for_folder(root, scope=LOCAL_SCOPE).to_json()
    assert card["modified"] is False


def test_housekeeping_lists_consistent():
    """The mtime walk and the draft deny-list share anton's set, and the
    publisher bundle excludes the same names."""
    assert _PRIVATE_DRAFT_ENTRIES is NON_CONTENT_NAMES
    assert _FULLSTACK_EXCLUDED == NON_CONTENT_NAMES
    assert {"backend.log", ".revisions"} <= NON_CONTENT_NAMES


def test_state_and_generation_files_are_not_content(tmp_path: Path):
    """STATE driver files and generation inputs must not show on the card,
    move the mtime gate, or count as a turn's edit."""
    index = tmp_path / "index.html"
    index.write_text("<h1>hi</h1>", encoding="utf-8")
    _touch(index, 1000.0)
    noise = [
        ".anton_state.db", ".anton_state.db-wal", ".anton_state.db-shm",
        ".state_manifest.published.json", "prd.md", "spec.md",
        "openapi.json", "discovery.json", ".revisions/r1.json",
    ]
    for rel in noise:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x", encoding="utf-8")
        _touch(p, 9999.0)

    assert _user_files(tmp_path) == [index]
    assert _content_mtime(tmp_path) == 1000
    assert content_mtime_ns(tmp_path) == 1000 * 10**9


def test_nested_names_matching_non_content_names_are_content(tmp_path: Path):
    """Only the first path component decides: nested files are content."""
    prd = tmp_path / "static" / "prd.md"
    log = tmp_path / "static" / "backend.log"
    prd.parent.mkdir()
    prd.write_text("x", encoding="utf-8")
    log.write_text("x", encoding="utf-8")

    assert sorted(_user_files(tmp_path)) == [log, prd]


def test_state_manifest_is_content(tmp_path: Path):
    """The publisher bundles state_manifest.json, so it is a deliverable."""
    manifest = tmp_path / "state_manifest.json"
    manifest.write_text("{}", encoding="utf-8")

    assert _user_files(tmp_path) == [manifest]


# ---------------------------------------------------------------------------
# Task 3: fullstack modified flag — real change vs content-preserving touch
# ---------------------------------------------------------------------------


def test_fullstack_modified_true_after_real_change(tmp_path: Path):
    root = _publish_fullstack(tmp_path)
    idx = root / "static" / "index.html"
    idx.write_text("<h1>CHANGED</h1>", encoding="utf-8")
    _touch(idx, publish_mod._content_mtime(root) + 100)
    with _patch_scan(tmp_path):
        card = card_for_folder(root, scope=LOCAL_SCOPE).to_json()
    assert card["modified"] is True


def test_fullstack_binary_touch_self_heals(tmp_path: Path):
    """Touching a binary asset (no content change) must not raise the badge:
    the recomputed md5 matches and published_mtime self-heals."""
    root = _publish_fullstack(tmp_path)
    pub = root / ".published.json"
    old = json.loads(pub.read_text(encoding="utf-8"))["index.html"]["published_mtime"]
    png = root / "static" / "logo.png"
    _touch(png, old + 100)  # bump past the gate, identical bytes
    with _patch_scan(tmp_path):
        card = card_for_folder(root, scope=LOCAL_SCOPE).to_json()
    assert card["modified"] is False
    healed = json.loads(pub.read_text(encoding="utf-8"))["index.html"]["published_mtime"]
    assert healed >= old + 100


# ---------------------------------------------------------------------------
# The card names the live page's report id, for the client's sharing analytics
# ---------------------------------------------------------------------------

def _record(root: Path, **entry) -> None:
    (root / ".published.json").write_text(json.dumps({"index.html": {
        "report_id": "rid-1", "url": "https://4nton.ai/view/u/rid-1", "published": True, **entry,
    }}), encoding="utf-8")


def test_card_names_the_live_pages_report_id(tmp_path: Path):
    root = _make_static_html(tmp_path)
    _record(root)
    with _patch_scan(tmp_path):
        card = card_for_folder(root, scope=LOCAL_SCOPE).to_json()
    assert card["reportId"] == "rid-1"
    assert card["publishedUrl"] == "https://4nton.ai/view/u/rid-1"


def test_card_names_no_report_id_without_a_live_page(tmp_path: Path):
    root = _make_static_html(tmp_path)
    with _patch_scan(tmp_path):
        assert card_for_folder(root, scope=LOCAL_SCOPE).to_json()["reportId"] == ""
    # A soft-deleted record keeps its report_id for a later re-publish; the
    # page is down, so the card names none.
    _record(root, published=False)
    with _patch_scan(tmp_path):
        assert card_for_folder(root, scope=LOCAL_SCOPE).to_json()["reportId"] == ""


def test_status_names_the_live_pages_report_id(tmp_path: Path):
    """The viewer's on-open status read carries the id, so an artifact opened
    from a chat message, whose card is built from the stream, learns it."""
    root = _make_static_html(tmp_path)
    _record(root)
    with _patch_scan(tmp_path):
        assert artifact_status(str(root), scope=LOCAL_SCOPE)["reportId"] == "rid-1"
    _record(root, published=False)
    with _patch_scan(tmp_path):
        assert artifact_status(str(root), scope=LOCAL_SCOPE)["reportId"] == ""


def test_loose_file_status_names_the_live_pages_report_id(tmp_path: Path):
    f = tmp_path / "page.html"
    f.write_text("<h1>hi</h1>", encoding="utf-8")
    (tmp_path / ".published.json").write_text(json.dumps({"page.html": {
        "report_id": "rid-loose", "url": "https://4nton.ai/view/u/rid-loose", "published": True,
    }}), encoding="utf-8")
    with _patch_scan(tmp_path):
        assert artifact_status(str(f), scope=LOCAL_SCOPE)["reportId"] == "rid-loose"


def test_access_view_names_the_live_pages_report_id_in_every_mode(tmp_path: Path, monkeypatch):
    """GET .../access (MindsHub mode's on-open read) is built from this view,
    restricted to MindsHub's rule when there is one; every branch keeps the id."""
    from cowork.services.artifact_access import ArtifactRule
    from cowork.services import artifacts
    from cowork.services.artifacts import published_access_view

    root = _make_static_html(tmp_path)
    primary = root / "index.html"
    for mode in ({}, {"mode": "password", "access_password": "x"}, {"mode": "restricted", "emails": []}):
        _record(root, **mode)
        assert published_access_view(root, primary).report_id == "rid-1"
    monkeypatch.setattr(artifacts, "_org_mode", lambda: True)
    unknown = published_access_view(root, primary)
    assert unknown.report_id == "rid-1"
    rule = ArtifactRule(org_allowed=True, allowed_team_ids=[], allowed_user_ids=[], allowed_emails=[])
    assert unknown.restricted_to(rule).model_dump(by_alias=True)["reportId"] == "rid-1"


def test_card_names_no_report_id_for_a_record_without_a_live_link(tmp_path: Path):
    """The card reads the id through the access fields; a record that keeps
    its report_id but has no URL names no page."""
    root = _make_static_html(tmp_path)
    _record(root, url="")
    with _patch_scan(tmp_path):
        assert card_for_folder(root, scope=LOCAL_SCOPE).to_json()["reportId"] == ""


def test_publish_answer_names_its_page_only_under_result(tmp_path: Path):
    """The app reads a publish's page id from ``result``. A top-level
    ``reportId`` would change what the viewer's ``artifact_published`` sends as
    its ``artifact_id`` (it reads ``r.report_id || r.reportId`` first), so the
    event's history would stop being comparable."""
    root = _make_static_html(tmp_path)
    with _patched_publish(tmp_path, report_id="rid-top"):
        answer = _publish(root, tmp_path)
    assert answer["result"]["report_id"] == "rid-top"
    assert "reportId" not in answer
    assert "report_id" not in answer


def test_content_clock_ignores_inline_state_json(tmp_path: Path):
    """ENG-4684: saving an inline page's picks must not look like a page edit,
    or every open frame reloads, saves again and reloads again."""
    from cowork.services.artifacts import content_mtime_ns

    (tmp_path / "metadata.json").write_text(
        json.dumps({"slug": "picks", "type": "html-app", "display": "inline"})
    )
    page = tmp_path / "index.html"
    page.write_text("<p>hi</p>")
    _touch(page, 1000)
    state = tmp_path / "state.json"
    state.write_text('{"picked": ["a"]}')
    _touch(state, 5000)
    assert _content_mtime(tmp_path) == 1000
    assert content_mtime_ns(tmp_path) == 1000 * 1_000_000_000


def test_content_clock_ignores_inline_snapshot_json(tmp_path: Path):
    """ENG-4684: the form snapshot the shim reports is saved on every change,
    like state.json, and is no page edit either."""
    from cowork.services.artifacts import content_mtime_ns

    (tmp_path / "metadata.json").write_text(
        json.dumps({"slug": "picks", "type": "html-app", "display": "inline"})
    )
    page = tmp_path / "index.html"
    page.write_text("<p>hi</p>")
    _touch(page, 1000)
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text('{"controls": [], "text": ""}')
    _touch(snapshot, 6000)
    assert _content_mtime(tmp_path) == 1000
    assert content_mtime_ns(tmp_path) == 1000 * 1_000_000_000


# ---------------------------------------------------------------------------
# A static artifact whose page sits in a subfolder: a publish writes the record
# beside the page, not at the artifact's root
# ---------------------------------------------------------------------------

def _publish_nested(tmp_path: Path, *, primary: str | None = "dist/index.html", access=None) -> Path:
    root = tmp_path / "site-art"
    (root / "dist").mkdir(parents=True, exist_ok=True)
    page = root / "dist" / "index.html"
    page.write_text("<h1>hi</h1>", encoding="utf-8")
    (root / "metadata.json").write_text(
        json.dumps({"id": "site-art", "type": "html-app", "primary": primary}), encoding="utf-8"
    )
    with _patched_publish(tmp_path, md5=hashlib.md5(_zip_html(page)).hexdigest()):
        _publish(root, tmp_path, access=access)
    assert (root / "dist" / ".published.json").is_file()
    assert not (root / ".published.json").exists()
    return root


@pytest.mark.parametrize("primary", ["dist/index.html", None])
def test_card_reads_the_record_beside_a_nested_page(tmp_path: Path, primary):
    root = _publish_nested(
        tmp_path, primary=primary, access=ArtifactAccessRequest(mode="password", password="pw"),
    )
    with _patch_scan(tmp_path):
        card = card_for_folder(root, scope=LOCAL_SCOPE).to_json()
        status = artifact_status(str(root), scope=LOCAL_SCOPE)
    for read in (card, status):
        assert read["publishedUrl"] == "https://4nton.ai/a/uuid-1"
        assert read["accessMode"] == "password"
        assert read["reportId"] == "uuid-1"
        assert read["modified"] is False


def test_a_changed_nested_page_is_modified(tmp_path: Path):
    root = _publish_nested(tmp_path)
    page = root / "dist" / "index.html"
    page.write_text("<h1>CHANGED</h1>", encoding="utf-8")
    _touch(page, publish_mod._content_mtime(root) + 100)
    with _patch_scan(tmp_path):
        assert card_for_folder(root, scope=LOCAL_SCOPE).to_json()["modified"] is True


def test_a_touched_nested_page_heals_the_record_beside_it(tmp_path: Path):
    root = _publish_nested(tmp_path)
    record = root / "dist" / ".published.json"
    old = json.loads(record.read_text(encoding="utf-8"))["index.html"]["published_mtime"]
    _touch(root / "dist" / "index.html", old + 100)
    with _patch_scan(tmp_path):
        assert card_for_folder(root, scope=LOCAL_SCOPE).to_json()["modified"] is False
    assert json.loads(record.read_text(encoding="utf-8"))["index.html"]["published_mtime"] == old + 100
    assert not (root / ".published.json").exists()


def test_a_published_nested_page_is_read_without_rebuilding_its_bundle(tmp_path: Path, monkeypatch):
    """The record is written beside the page after the publish took its mtime,
    and a file outside the page's folder can be the newest: neither makes the
    page look touched, so a read rebuilds nothing and writes nothing."""
    root = tmp_path / "site-art"
    (root / "dist").mkdir(parents=True)
    notes = root / "notes.txt"
    notes.write_text("x", encoding="utf-8")
    _touch(notes, time.time() + 50)
    root = _publish_nested(tmp_path)
    record = root / "dist" / ".published.json"
    _touch(record, time.time() + 100)
    before = record.read_bytes()
    monkeypatch.setattr(
        publish_mod, "compute_publish_md5", lambda *_a, **_kw: pytest.fail("rebuilt the bundle")
    )
    with _patch_scan(tmp_path):
        card = card_for_folder(root, scope=LOCAL_SCOPE)
    assert card.modified is False
    assert card.file_count == 2
    assert card.mtime == int(notes.stat().st_mtime)
    assert record.read_bytes() == before


def test_a_record_at_the_root_is_not_a_nested_pages(tmp_path: Path):
    """A root record keyed by the same file name belongs to another page."""
    root = _publish_nested(tmp_path)
    (root / "dist" / ".published.json").unlink()
    _record(root)
    with _patch_scan(tmp_path):
        assert card_for_folder(root, scope=LOCAL_SCOPE).to_json()["publishedUrl"] == ""


def test_the_card_and_the_publisher_agree_on_the_record(tmp_path: Path):
    """published_page is the resolver's answer without its folder walk."""
    from cowork.services.artifacts import _pick_primary, _rel_in_folder, _user_files, published_page

    cases = {
        "static": ({"type": "html-app", "primary": "index.html"}, ["index.html"]),
        "nested": ({"type": "html-app", "primary": "dist/index.html"}, ["dist/index.html"]),
        "no-hint": ({"type": "mixed"}, ["site/a/page.html"]),
        "fullstack": (
            {"type": "fullstack-stateless-app", "primary": "static/index.html"},
            ["backend.py", "static/index.html"],
        ),
        "doc": ({"type": "document", "primary": "plan.cdoc.json"}, ["plan.cdoc.json", "doc.html"]),
    }
    if os.name != "nt":
        cases["fullstack-link"] = (
            {"type": "fullstack-stateless-app", "primary": "static/index.html"},
            ["backend.py", "static/app.html"],
        )
        (tmp_path / "fullstack-link" / "static").mkdir(parents=True)
        (tmp_path / "fullstack-link" / "static" / "index.html").symlink_to("app.html")
    for name, (meta, files) in cases.items():
        root = tmp_path / name
        for rel in files:
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text("{}", encoding="utf-8")
        (root / "metadata.json").write_text(json.dumps({"id": name, **meta}), encoding="utf-8")
        _target, published_dir, key, _full = publish_mod._resolve_publish_target(
            root, container_dirs=[tmp_path]
        )
        primary = _pick_primary(root, _user_files(root), primary_hint=meta.get("primary"))
        page = published_page(root, _rel_in_folder(root, primary), artifact_type=meta["type"])
        assert (page.parent, page.name) == (published_dir, key), name
