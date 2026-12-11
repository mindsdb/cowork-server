"""Renaming an artifact: its name in metadata.json, and the title its shared link shows."""
from __future__ import annotations

import asyncio
import io
import json
import os
import time
import urllib.error

import pytest

from cowork.db.scoped import LOCAL_SCOPE
from cowork.services import artifact_rename as rename

pytestmark = pytest.mark.link_title_sync


def _artifact(tmp_path, *, name="Sample slide", extra=None):
    base = tmp_path / "proj" / ".anton" / "artifacts"
    folder = base / "sample-slide-1883d952"
    folder.mkdir(parents=True)
    (folder / "index.html").write_text("<html><title>Page</title></html>", encoding="utf-8")
    meta = {
        "id": "1883d9521883d9521883d9521883d952",
        "slug": folder.name,
        "name": name,
        "type": "html-app",
        "primary": "index.html",
        "updatedAt": "2026-12-01T00:00:00+00:00",
        "zKeptKey": "kept",
        **(extra or {}),
    }
    (folder / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return folder, base


def _meta(folder):
    return json.loads((folder / "metadata.json").read_text(encoding="utf-8"))


def _source(base):
    from cowork.services.artifacts import ProjectArtifacts

    return ProjectArtifacts(base=base, project_id=None, project_name="proj")


@pytest.mark.parametrize("raw, expected", [
    ("  Product Usage\n Overview ", "Product Usage Overview"),
    ("x" * 200, "x" * 200),
])
def test_normalize_artifact_name(raw, expected):
    assert rename.normalize_artifact_name(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "x" * 201, None, 5])
def test_normalize_artifact_name_refuses(raw):
    with pytest.raises(rename.ArtifactNameError):
        rename.normalize_artifact_name(raw)


def test_link_title_cuts_instead_of_refusing():
    assert rename.link_title("x" * 500) == "x" * 200
    assert rename.link_title("  a \n b ") == "a b"
    assert rename.link_title("   ") is None
    assert rename.link_title(None) is None


def test_write_artifact_name_keeps_every_other_key_and_the_files_time(tmp_path):
    folder, _base = _artifact(tmp_path)
    old = time.time_ns() - 10 * 24 * 3600 * 10**9
    os.utime(folder / "metadata.json", ns=(old, old))
    before = os.stat(folder / "metadata.json")
    order = list(_meta(folder))

    rename.write_artifact_name(_source(_base), folder, "November usage")

    meta = _meta(folder)
    assert meta["name"] == "November usage"
    assert meta["updatedAt"] == "2026-12-01T00:00:00+00:00"
    assert meta["zKeptKey"] == "kept"
    assert list(meta) == order
    assert os.stat(folder / "metadata.json").st_mtime_ns == before.st_mtime_ns
    assert folder.name == "sample-slide-1883d952"


def test_write_artifact_name_refuses_a_doc(tmp_path):
    folder, _base = _artifact(tmp_path, extra={"type": "document", "primary": "doc.cdoc.json"})
    (folder / "doc.cdoc.json").write_text(json.dumps({"title": "Notes", "tabs": []}), encoding="utf-8")
    with pytest.raises(rename.DocRenameRefused):
        rename.write_artifact_name(_source(_base), folder, "Renamed")
    assert _meta(folder)["name"] == "Sample slide"


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="needs POSIX links")
def test_write_artifact_name_never_writes_through_a_linked_folder(tmp_path):
    folder, base = _artifact(tmp_path)
    link = base / "linked"
    link.symlink_to(folder, target_is_directory=True)
    with pytest.raises(OSError):
        rename.write_artifact_name(_source(base), link, "Through a link")
    assert _meta(folder)["name"] == "Sample slide"


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="needs POSIX links")
def test_write_artifact_name_never_writes_through_a_linked_metadata_file(tmp_path):
    folder, _base = _artifact(tmp_path)
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text(json.dumps({"name": "Other org"}), encoding="utf-8")
    (folder / "metadata.json").unlink()
    (folder / "metadata.json").symlink_to(elsewhere)
    with pytest.raises(Exception):
        rename.write_artifact_name(_source(_base), folder, "Through a link")
    assert json.loads(elsewhere.read_text(encoding="utf-8"))["name"] == "Other org"


MINDSHUB = "https://api.staging.mindshub.ai"


def _publish_entry(folder, **entry):
    (folder / ".published.json").write_text(json.dumps({
        "index.html": {"report_id": "rep1", "url": "https://view.example/rep1", "published": True,
                       "artifact_key": "artifact/forged", **entry},
    }), encoding="utf-8")


def _fake_set_title(monkeypatch, *, raises=None):
    calls = []

    def fake(report_id, title, *, artifact_key, api_key, publish_url, ssl_verify=True, timeout=30):
        calls.append({"report_id": report_id, "title": title, "artifact_key": artifact_key,
                      "api_key": api_key, "publish_url": publish_url})
        if raises is not None:
            raise raises
        return {"report_id": report_id, "title": title}

    monkeypatch.setattr("anton.publisher.set_title", fake, raising=False)
    return calls


def _http_error(code, body):
    return urllib.error.HTTPError("u", code, "x", {}, io.BytesIO(json.dumps(body).encode()))


def _sync(folder, base, url=MINDSHUB):
    return rename.sync_published_title(
        folder, artifacts_base=base, api_key="k", publish_url=url, scope=LOCAL_SCOPE, project_id=None,
    )


def test_sync_sets_the_title_with_the_artifacts_own_key(tmp_path, monkeypatch):
    folder, base = _artifact(tmp_path, name="  November\n usage ")
    _publish_entry(folder)
    calls = _fake_set_title(monkeypatch)
    before = (folder / ".published.json").read_text(encoding="utf-8")

    assert _sync(folder, base) == "updated"

    assert calls == [{
        "report_id": "rep1", "title": "November usage",
        "artifact_key": "artifact/1883d952-1883-d952-1883-d9521883d952",
        "api_key": "k", "publish_url": MINDSHUB,
    }]
    # The key comes from metadata, never from the entry the pod can write.
    assert calls[0]["artifact_key"] != "artifact/forged"
    assert (folder / ".published.json").read_text(encoding="utf-8") == before


def test_sync_does_nothing_for_a_draft(tmp_path, monkeypatch):
    folder, base = _artifact(tmp_path)
    calls = _fake_set_title(monkeypatch)
    assert _sync(folder, base) == "none"
    assert calls == []


@pytest.mark.parametrize("entry", [{"published": False}, {"report_id": ""}])
def test_sync_does_nothing_for_an_unpublished_entry(tmp_path, monkeypatch, entry):
    folder, base = _artifact(tmp_path)
    _publish_entry(folder, **entry)
    calls = _fake_set_title(monkeypatch)
    assert _sync(folder, base) == "none"
    assert calls == []


def test_sync_is_unsupported_off_mindshub_and_for_another_publisher(tmp_path, monkeypatch):
    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    calls = _fake_set_title(monkeypatch)
    assert _sync(folder, base, url="https://publisher.example.com") == "unsupported"
    _publish_entry(folder, publisher_origin="https://api.mindshub.ai")
    assert _sync(folder, base) == "unsupported"
    assert calls == []


def test_sync_is_unsupported_without_set_title_in_anton(tmp_path, monkeypatch):
    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    monkeypatch.delattr("anton.publisher.set_title", raising=False)
    assert _sync(folder, base) == "unsupported"


@pytest.mark.parametrize("error, expected", [
    (_http_error(404, {"code": "report_not_found"}), "none"),
    (_http_error(404, {"error": "Not found: _title"}), "unsupported"),
    (_http_error(405, {"error": "Method not allowed"}), "unsupported"),
    (_http_error(409, {"code": "artifact_mismatch"}), "failed"),
    (_http_error(503, {"error": "busy"}), "failed"),
    (urllib.error.URLError("down"), "failed"),
])
def test_sync_reads_the_title_routes_answer(tmp_path, monkeypatch, error, expected):
    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    _fake_set_title(monkeypatch, raises=error)
    assert _sync(folder, base) == expected


def test_link_title_names_only_the_artifacts_own_page(tmp_path):
    folder, base = _artifact(tmp_path, name="Deck")
    (folder / "other.html").write_text("<html></html>", encoding="utf-8")
    assert rename.artifact_link_title(folder, folder, "index.html", base) == "Deck"
    assert rename.artifact_link_title(folder, folder, "other.html", base) is None
    assert rename.artifact_link_title(base, base, "loose.html", base) is None


def test_link_title_of_a_primary_in_a_subfolder_comes_from_the_root(tmp_path):
    folder, base = _artifact(tmp_path, name="Site", extra={"primary": "site/index.html"})
    (folder / "site").mkdir()
    (folder / "site" / "index.html").write_text("<html></html>", encoding="utf-8")
    assert rename.artifact_link_title(folder, folder / "site", "index.html", base) == "Site"


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="needs POSIX links")
def test_link_title_never_reads_a_linked_metadata_file(tmp_path, monkeypatch):
    folder, base = _artifact(tmp_path)
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text(json.dumps({"name": "Other org", "primary": "index.html"}), encoding="utf-8")
    (folder / "metadata.json").unlink()
    (folder / "metadata.json").symlink_to(elsewhere)
    _publish_entry(folder)
    calls = _fake_set_title(monkeypatch)
    assert rename.artifact_link_title(folder, folder, "index.html", base) is None
    assert _sync(folder, base) in ("none", "failed")
    assert calls == []


async def test_a_draft_needs_no_credential(tmp_path, monkeypatch):
    folder, _base = _artifact(tmp_path)

    async def no_credential(scope):
        raise AssertionError("a draft must not fetch a credential")

    monkeypatch.setattr(rename, "publish_credential", no_credential)
    assert await rename.sync_link_title(LOCAL_SCOPE, folder, project_id=None) == "none"


async def test_sync_never_steals_a_fresh_publish_lock(tmp_path, monkeypatch):
    from cowork.services import artifact_locks

    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    calls = _fake_set_title(monkeypatch)
    assert artifact_locks.acquire(base, folder.name, ttl_s=180)  # a running publish holds it
    credential = rename.PublishCredential(api_key="k", publish_url=MINDSHUB)
    result = await rename.sync_link_title(
        LOCAL_SCOPE, folder, project_id=None, credential=credential, budget_s=0.3,
    )
    assert result == "failed"
    assert calls == []
    assert artifact_locks.acquire(base, folder.name, ttl_s=180) is False  # still the publish's


async def test_sync_link_title_releases_its_lock_and_revokes_its_key(tmp_path, monkeypatch):
    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    _fake_set_title(monkeypatch)
    revoked = []

    class _Key:
        async def revoke(self):
            revoked.append(True)

    credential = rename.PublishCredential(api_key="k", publish_url=MINDSHUB, key=_Key())
    result = await rename.sync_link_title(LOCAL_SCOPE, folder, project_id=None, credential=credential, owns_key=True)

    assert result == "updated"
    assert revoked == [True]
    from cowork.services import artifact_locks
    assert artifact_locks.acquire(base, folder.name, ttl_s=5) is True


async def test_an_abandoned_sync_frees_its_lock_and_key_once_the_thread_is_done(tmp_path, monkeypatch):
    import threading

    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    started, release = threading.Event(), threading.Event()
    revoked = []

    def blocking(*_a, **_kw):
        started.set()
        assert release.wait(10)
        return {}

    monkeypatch.setattr("anton.publisher.set_title", blocking, raising=False)

    class _Key:
        async def revoke(self):
            revoked.append(True)

    credential = rename.PublishCredential(api_key="k", publish_url=MINDSHUB, key=_Key())
    # A generous budget keeps preparation from consuming it; the caller
    # abandons the thread once it is known to run (the deadline path hands off
    # the same way).
    task = asyncio.ensure_future(rename.sync_link_title(
        LOCAL_SCOPE, folder, project_id=None, credential=credential, owns_key=True, budget_s=60.0,
    ))
    try:
        for _ in range(500):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        assert started.is_set()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        from cowork.services import artifact_locks
        # The thread still runs: its lock and key stay.
        assert revoked == []
        assert artifact_locks.acquire(base, folder.name, ttl_s=5) is False
    finally:
        release.set()
    # Once it is done, both go (not only at the lock's TTL).
    for _ in range(500):
        if revoked:
            break
        await asyncio.sleep(0.01)
    assert revoked == [True]
    for _ in range(500):
        if artifact_locks.acquire(base, folder.name, ttl_s=5):
            break
        await asyncio.sleep(0.01)
    else:
        raise AssertionError("the lock was not released")


async def test_a_failing_lock_release_still_revokes_the_key_of_an_abandoned_sync(tmp_path, monkeypatch):
    import threading

    folder, _base = _artifact(tmp_path)
    _publish_entry(folder)
    started, release = threading.Event(), threading.Event()
    revoked = []

    def blocking(*_a, **_kw):
        started.set()
        assert release.wait(10)
        return {}

    async def failing_release(*_a, **_kw):
        raise RuntimeError("release failed")

    monkeypatch.setattr("anton.publisher.set_title", blocking, raising=False)

    class _Key:
        async def revoke(self):
            revoked.append(True)

    credential = rename.PublishCredential(api_key="k", publish_url=MINDSHUB, key=_Key())
    task = asyncio.ensure_future(rename.sync_link_title(
        LOCAL_SCOPE, folder, project_id=None, credential=credential, owns_key=True, budget_s=60.0,
    ))
    try:
        for _ in range(500):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        assert started.is_set()
        monkeypatch.setattr(rename, "_release_lock", failing_release)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
    for _ in range(500):
        if revoked:
            break
        await asyncio.sleep(0.01)
    assert revoked == [True]


async def test_turn_sync_keeps_preparation_inside_the_budget(tmp_path, monkeypatch):
    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    revoked = []

    class _Key:
        async def revoke(self):
            revoked.append(True)

    async def slow_credential(_scope):
        await asyncio.sleep(5)
        return rename.PublishCredential(api_key="k", publish_url=MINDSHUB, key=_Key())

    async def offered(_scope):
        return True

    monkeypatch.setattr(rename, "publish_credential", slow_credential)
    monkeypatch.setattr(rename, "title_route_offered", offered)
    loop = asyncio.get_running_loop()
    started = loop.time()
    await rename.sync_turn_link_titles(
        base, LOCAL_SCOPE, project_id=None, tracked={folder.name}, budget_s=0.2,
    )
    assert loop.time() - started < 2.0
    assert revoked == []  # no credential was handed out yet


async def test_turn_sync_revokes_its_key_when_the_budget_runs_out_in_the_loop(tmp_path, monkeypatch):
    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    revoked = []

    class _Key:
        async def revoke(self):
            revoked.append(True)

    async def credential(_scope):
        return rename.PublishCredential(api_key="k", publish_url=MINDSHUB, key=_Key())

    async def offered(_scope):
        return True

    async def slow_sync(*_a, **_kw):
        await asyncio.sleep(5)

    monkeypatch.setattr(rename, "publish_credential", credential)
    monkeypatch.setattr(rename, "title_route_offered", offered)
    monkeypatch.setattr(rename, "sync_link_title", slow_sync)
    loop = asyncio.get_running_loop()
    started = loop.time()
    await rename.sync_turn_link_titles(
        base, LOCAL_SCOPE, project_id=None, tracked={folder.name}, budget_s=0.2,
    )
    assert loop.time() - started < 2.0
    assert revoked == [True]


def test_sync_never_sends_a_report_id_the_service_could_not_have_issued(tmp_path, monkeypatch):
    folder, base = _artifact(tmp_path)
    _publish_entry(folder, report_id="../instance?x=")
    calls = _fake_set_title(monkeypatch)
    assert _sync(folder, base) == "none"
    assert calls == []
    assert rename.published_entry_exists(folder, base) is False


async def test_org_mode_off_mindshub_fetches_no_credential(tmp_path, monkeypatch):
    from cowork.db.scoped import TenantScope

    folder, _base = _artifact(tmp_path)
    _publish_entry(folder)
    _fake_set_title(monkeypatch)
    org = TenantScope(org_mode=True, org_id="org-1", user_id="user-1")

    async def no_credential(scope):
        raise AssertionError("no key for an answer of unsupported")

    monkeypatch.setattr(rename, "publish_credential", no_credential)
    monkeypatch.setattr("cowork.services.artifact_autopublish._publish_url", lambda _scope: "https://publisher.example.com")
    assert await rename.sync_link_title(org, folder, project_id="project-1") == "unsupported"


async def test_the_artifact_lock_is_held_before_publication_owner(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from cowork.services import artifact_locks

    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    _fake_set_title(monkeypatch)
    seen = []
    real = __import__("cowork.services.published_page_ownership", fromlist=["publication_owner"]).publication_owner

    @contextmanager
    def spying(*args, **kwargs):
        # The artifact lock is taken: nobody else can take it now.
        seen.append(artifact_locks.acquire(base, folder.name, ttl_s=180) is False)
        with real(*args, **kwargs) as owner:
            yield owner

    monkeypatch.setattr("cowork.services.published_page_ownership.publication_owner", spying)
    credential = rename.PublishCredential(api_key="k", publish_url=MINDSHUB)
    assert await rename.sync_link_title(LOCAL_SCOPE, folder, project_id=None, credential=credential) == "updated"
    assert seen == [True]


async def test_a_first_publish_running_alongside_keeps_its_report_id(tmp_path, monkeypatch):
    """publish_artifact holds publication_owner while it uploads; the sync waits
    for it and never writes .published.json, so the publish's entry stays."""
    import threading

    from cowork.schemas.artifact_access import ArtifactAccessRequest
    from cowork.services import publish as p

    folder, base = _artifact(tmp_path)
    started, release = threading.Event(), threading.Event()
    titles = []

    def slow_publish(file_path, **kw):
        started.set()
        release.wait(5)
        return {"view_url": "https://view.example/r/1", "report_id": "rid1", "md5": "m"}

    def fake_set_title(report_id, title, *, artifact_key, api_key, publish_url, ssl_verify=True, timeout=30):
        titles.append(report_id)
        return {}

    monkeypatch.setattr("anton.publisher.publish", slow_publish)
    monkeypatch.setattr("anton.publisher.set_title", fake_set_title, raising=False)
    access = ArtifactAccessRequest(mode="restricted", allowed_emails=[], owner_only=True)
    publishing = asyncio.create_task(asyncio.to_thread(
        p.publish_artifact, folder, artifacts_base=base, api_key="k", publish_url=MINDSHUB, access=access,
    ))
    await asyncio.to_thread(started.wait, 5)
    # The draft has no entry yet: the sync answers without waiting.
    assert await rename.sync_link_title(
        LOCAL_SCOPE, folder, project_id=None, credential=rename.PublishCredential(api_key="k", publish_url=MINDSHUB),
    ) == "none"
    release.set()
    await publishing
    entry = json.loads((folder / ".published.json").read_text())["index.html"]
    assert entry["report_id"] == "rid1"
    # A sync after the publish sends the name for the publish's own report.
    assert await rename.sync_link_title(
        LOCAL_SCOPE, folder, project_id=None, credential=rename.PublishCredential(api_key="k", publish_url=MINDSHUB),
    ) == "updated"
    assert titles[-1] == "rid1"


def test_sync_survives_an_error_body_that_cannot_be_read(tmp_path, monkeypatch):
    import http.client

    class _Broken(io.BytesIO):
        def read(self, *_a):
            raise http.client.IncompleteRead(b"par")

    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    _fake_set_title(monkeypatch, raises=urllib.error.HTTPError("u", 500, "x", {}, _Broken()))
    assert _sync(folder, base) == "failed"


async def test_an_exception_from_the_thread_propagates_and_frees_the_lock(tmp_path, monkeypatch):
    from cowork.services import artifact_locks

    folder, base = _artifact(tmp_path)
    _publish_entry(folder)

    def boom(*_a, **_kw):
        raise RuntimeError("boom")

    _fake_set_title(monkeypatch)
    monkeypatch.setattr(rename, "sync_published_title", boom)
    credential = rename.PublishCredential(api_key="k", publish_url=MINDSHUB)
    with pytest.raises(RuntimeError):
        await rename.sync_link_title(LOCAL_SCOPE, folder, project_id=None, credential=credential)
    assert artifact_locks.acquire(base, folder.name, ttl_s=5) is True


async def test_a_passed_credential_is_not_revoked_without_owns_key(tmp_path, monkeypatch):
    folder, _base = _artifact(tmp_path)
    _publish_entry(folder)
    _fake_set_title(monkeypatch)
    revoked = []

    class _Key:
        async def revoke(self):
            revoked.append(True)

    credential = rename.PublishCredential(api_key="k", publish_url=MINDSHUB, key=_Key())
    assert await rename.sync_link_title(
        LOCAL_SCOPE, folder, project_id=None, credential=credential, owns_key=False,
    ) == "updated"
    assert revoked == []


async def test_turn_sync_covers_a_metadata_only_rename_with_one_key(tmp_path, monkeypatch):
    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    synced, credentials, revoked = [], [], []

    class _Key:
        async def revoke(self):
            revoked.append(True)

    async def fake_credential(scope):
        credentials.append(scope)
        return rename.PublishCredential(api_key="k", publish_url=MINDSHUB, key=_Key())

    async def fake_sync(scope, live_folder, *, project_id, credential, owns_key, budget_s, lock_wait_s):
        synced.append(live_folder)
        assert owns_key is False and lock_wait_s == 0.0
        return "updated"

    async def offered(_scope):
        return True

    monkeypatch.setattr(rename, "publish_credential", fake_credential)
    monkeypatch.setattr(rename, "title_route_offered", offered)
    monkeypatch.setattr(rename, "sync_link_title", fake_sync)

    await rename.sync_turn_link_titles(base, LOCAL_SCOPE, project_id=None, tracked={folder.name, "gone"})

    assert synced == [folder]
    assert len(credentials) == 1 and revoked == [True]


async def test_turn_sync_skips_a_held_publish_lock_at_once(tmp_path, monkeypatch):
    from cowork.services import artifact_locks

    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    calls = _fake_set_title(monkeypatch)

    async def credential(_scope):
        return rename.PublishCredential(api_key="k", publish_url=MINDSHUB)

    monkeypatch.setattr(rename, "publish_credential", credential)
    assert artifact_locks.acquire(base, folder.name, ttl_s=180)  # an abandoned autopublish holds it
    loop = asyncio.get_running_loop()
    started = loop.time()
    await rename.sync_turn_link_titles(base, LOCAL_SCOPE, project_id=None, tracked={folder.name})
    assert loop.time() - started < 1.0
    assert calls == []


@pytest.mark.parametrize("tracked", [None, set()])
async def test_turn_sync_without_the_agents_list_does_nothing(tmp_path, monkeypatch, tracked):
    _folder, base = _artifact(tmp_path)

    async def boom(scope):
        raise AssertionError("no credential without a list")

    monkeypatch.setattr(rename, "publish_credential", boom)
    await rename.sync_turn_link_titles(base, LOCAL_SCOPE, project_id=None, tracked=tracked)


def _org_turn(monkeypatch, tmp_path, *, owned):
    from cowork.db.scoped import TenantScope
    from cowork.services.artifact_autopublish import OwnedSlugs

    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    org = TenantScope(org_mode=True, org_id="org-1", user_id="user-1")
    asked, synced = [], []

    async def owned_slugs(**kw):
        asked.append(kw["slugs"])
        return OwnedSlugs(owned=list(kw["slugs"]) if owned else [], not_owner=0 if owned else 1, owner_unknown=0)

    async def offered(_scope):
        return True

    async def credential(_scope):
        return rename.PublishCredential(api_key="k", publish_url=MINDSHUB)

    async def fake_sync(scope, live_folder, **_kw):
        synced.append(live_folder)
        return "updated"

    monkeypatch.setattr("cowork.services.artifact_autopublish._owned_slugs", owned_slugs)
    monkeypatch.setattr(rename, "title_route_offered", offered)
    monkeypatch.setattr(rename, "publish_credential", credential)
    monkeypatch.setattr(rename, "sync_link_title", fake_sync)
    return folder, base, org, asked, synced


async def test_turn_sync_in_org_mode_skips_another_members_artifact(tmp_path, monkeypatch):
    folder, base, org, asked, synced = _org_turn(monkeypatch, tmp_path, owned=False)
    await rename.sync_turn_link_titles(base, org, project_id="project-1", tracked={folder.name})
    assert asked == [[folder.name]]
    assert synced == []


async def test_turn_sync_in_org_mode_syncs_the_members_own_artifact(tmp_path, monkeypatch):
    folder, base, org, asked, synced = _org_turn(monkeypatch, tmp_path, owned=True)
    await rename.sync_turn_link_titles(base, org, project_id="project-1", tracked={folder.name})
    assert asked == [[folder.name]]
    assert synced == [folder]


async def test_turn_sync_in_org_mode_without_a_project_does_nothing(tmp_path, monkeypatch):
    folder, base, org, asked, synced = _org_turn(monkeypatch, tmp_path, owned=True)
    await rename.sync_turn_link_titles(base, org, project_id=None, tracked={folder.name})
    assert asked == [] and synced == []


async def test_turn_sync_of_only_drafts_fetches_no_credential(tmp_path, monkeypatch):
    folder, base = _artifact(tmp_path)  # no publish entry

    async def boom(_scope):
        raise AssertionError("a draft needs no credential")

    monkeypatch.setattr(rename, "publish_credential", boom)
    await rename.sync_turn_link_titles(base, LOCAL_SCOPE, project_id=None, tracked={folder.name})


async def test_turn_sync_without_a_title_route_fetches_no_credential(tmp_path, monkeypatch):
    folder, base = _artifact(tmp_path)
    _publish_entry(folder)

    async def not_offered(_scope):
        return False

    async def boom(_scope):
        raise AssertionError("no credential without a title route")

    monkeypatch.setattr(rename, "title_route_offered", not_offered)
    monkeypatch.setattr(rename, "publish_credential", boom)
    await rename.sync_turn_link_titles(base, LOCAL_SCOPE, project_id=None, tracked={folder.name})


async def test_turn_sync_goes_on_after_one_artifact_fails_and_revokes_once(tmp_path, monkeypatch):
    first, base = _artifact(tmp_path)
    second = base / "second-slide-1883d952"
    second.mkdir()
    (second / "index.html").write_text("<html></html>", encoding="utf-8")
    (second / "metadata.json").write_text(json.dumps({
        "id": "2883d9521883d9521883d9521883d952", "slug": second.name, "name": "Second",
        "type": "html-app", "primary": "index.html",
    }), encoding="utf-8")
    _publish_entry(first)
    _publish_entry(second)
    synced, revoked = [], []

    class _Key:
        async def revoke(self):
            revoked.append(True)

    async def credential(_scope):
        return rename.PublishCredential(api_key="k", publish_url=MINDSHUB, key=_Key())

    async def offered(_scope):
        return True

    async def fake_sync(scope, live_folder, **_kw):
        synced.append(live_folder.name)
        if len(synced) == 1:
            raise RuntimeError("boom")
        return "updated"

    monkeypatch.setattr(rename, "publish_credential", credential)
    monkeypatch.setattr(rename, "title_route_offered", offered)
    monkeypatch.setattr(rename, "sync_link_title", fake_sync)

    await rename.sync_turn_link_titles(base, LOCAL_SCOPE, project_id=None, tracked={first.name, second.name})

    assert sorted(synced) == sorted([first.name, second.name])
    assert revoked == [True]
