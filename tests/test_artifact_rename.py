"""Renaming an artifact: its name in metadata.json, and the title its shared link shows."""
from __future__ import annotations

import asyncio
import errno
import io
import json
import os
import time
import urllib.error

import pytest

from cowork.db.scoped import LOCAL_SCOPE
from cowork.services import app_written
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


class RecordingKey:
    """A PublishKey stand-in that counts its revokes."""

    def __init__(self):
        self.revoked = 0

    async def revoke(self):
        self.revoked += 1


def _credential(key=None):
    return rename.PublishCredential(api_key="k", publish_url=MINDSHUB, key=key)


def _returns(value):
    async def fake(*_a, **_kw):
        return value

    return fake


def _refuses(why):
    async def fake(*_a, **_kw):
        raise AssertionError(why)

    return fake


async def _wait_until(check):
    for _ in range(500):
        if check():
            return True
        await asyncio.sleep(0.01)
    return False


def test_sync_of_a_primary_in_a_subfolder_uses_the_artifacts_own_key(tmp_path, monkeypatch):
    folder, base = _artifact(tmp_path, name="Usage")
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    (folder / "metadata.json").write_text(json.dumps({**meta, "primary": "site/index.html"}), encoding="utf-8")
    (folder / "site").mkdir()
    (folder / "site" / "index.html").write_text("<html></html>", encoding="utf-8")
    _publish_entry(folder / "site")
    calls = _fake_set_title(monkeypatch)

    assert _sync(folder, base) == "updated"

    assert calls[0]["artifact_key"] == "artifact/1883d952-1883-d952-1883-d9521883d952"


def test_sync_sets_the_title_with_the_artifacts_own_key(tmp_path, monkeypatch):
    folder, base = _artifact(tmp_path, name="  November\n usage ")
    _publish_entry(folder)
    calls = _fake_set_title(monkeypatch)
    before = json.loads((folder / ".published.json").read_text(encoding="utf-8"))

    assert _sync(folder, base) == "updated"

    assert calls == [{
        "report_id": "rep1", "title": "November usage",
        "artifact_key": "artifact/1883d952-1883-d952-1883-d9521883d952",
        "api_key": "k", "publish_url": MINDSHUB,
    }]
    # The key comes from metadata, never from the entry the pod can write.
    assert calls[0]["artifact_key"] != "artifact/forged"
    # Only the title it sent is recorded; the rest of the entry stays.
    after = json.loads((folder / ".published.json").read_text(encoding="utf-8"))
    assert after["index.html"].pop("link_title") == "November usage"
    assert after == before


def test_a_failed_record_still_answers_updated(tmp_path, monkeypatch):
    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    calls = _fake_set_title(monkeypatch)

    def boom(*_a, **_kw):
        raise OSError("read-only store")

    monkeypatch.setattr(rename, "_record_link_title", boom)

    assert _sync(folder, base) == "updated"
    assert len(calls) == 1


def test_a_failed_send_records_no_title(tmp_path, monkeypatch):
    folder, base = _artifact(tmp_path)
    _publish_entry(folder, link_title="Old name")
    _fake_set_title(monkeypatch, raises=RuntimeError("down"))

    assert _sync(folder, base) == "failed"

    entry = json.loads((folder / ".published.json").read_text())["index.html"]
    assert entry["link_title"] == "Old name"


@pytest.mark.parametrize("entry, outdated", [
    pytest.param(None, False, id="draft"),
    pytest.param({"published": False}, False, id="unpublished"),
    pytest.param({}, True, id="no-recorded-title"),
    pytest.param({"link_title": "Old name"}, True, id="renamed"),
    pytest.param({"link_title": "Sample slide"}, False, id="title-already-sent"),
])
def test_link_title_outdated(tmp_path, entry, outdated):
    folder, base = _artifact(tmp_path)
    if entry is not None:
        _publish_entry(folder, **entry)
    assert rename.link_title_outdated(folder, base) is outdated


@pytest.mark.parametrize("origin, outdated", [
    pytest.param(MINDSHUB, True, id="this-publisher"),
    pytest.param("https://publisher.example.com", False, id="another-publisher"),
])
def test_a_link_of_another_publisher_is_never_outdated(tmp_path, origin, outdated):
    folder, base = _artifact(tmp_path)
    _publish_entry(folder, publisher_origin=origin)
    assert rename.link_title_outdated(folder, base, publish_url=MINDSHUB) is outdated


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
    monkeypatch.setattr(rename, "publish_credential", _refuses("a draft must not fetch a credential"))
    assert await rename.sync_link_title(LOCAL_SCOPE, folder, project_id=None) == "none"


async def test_sync_never_steals_a_fresh_publish_lock(tmp_path, monkeypatch):
    from cowork.services import artifact_locks

    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    calls = _fake_set_title(monkeypatch)
    assert artifact_locks.acquire(base, folder.name, ttl_s=180)  # a running publish holds it
    result = await rename.sync_link_title(
        LOCAL_SCOPE, folder, project_id=None, credential=_credential(), budget_s=0.3,
    )
    assert result == "failed"
    assert calls == []
    assert artifact_locks.acquire(base, folder.name, ttl_s=180) is False  # still the publish's


async def test_sync_link_title_releases_its_lock_and_revokes_its_key(tmp_path, monkeypatch):
    from cowork.services import artifact_locks

    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    _fake_set_title(monkeypatch)
    key = RecordingKey()
    monkeypatch.setattr(rename, "publish_credential", _returns(_credential(key)))

    assert await rename.sync_link_title(LOCAL_SCOPE, folder, project_id=None) == "updated"
    assert key.revoked == 1
    assert artifact_locks.acquire(base, folder.name, ttl_s=5) is True


def _blocking_set_title(monkeypatch):
    import threading

    started, release = threading.Event(), threading.Event()

    def blocking(*_a, **_kw):
        started.set()
        assert release.wait(10)
        return {}

    monkeypatch.setattr("anton.publisher.set_title", blocking, raising=False)
    return started, release


async def _abandon_running_sync(folder, started):
    # A generous budget keeps preparation from consuming it; the caller
    # abandons the thread once it is known to run (the deadline path hands off
    # the same way).
    task = asyncio.ensure_future(rename.sync_link_title(LOCAL_SCOPE, folder, project_id=None, budget_s=60.0))
    assert await _wait_until(started.is_set)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_an_abandoned_sync_frees_its_lock_and_key_once_the_thread_is_done(tmp_path, monkeypatch):
    from cowork.services import artifact_locks

    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    started, release = _blocking_set_title(monkeypatch)
    key = RecordingKey()
    monkeypatch.setattr(rename, "publish_credential", _returns(_credential(key)))
    try:
        await _abandon_running_sync(folder, started)
        # The thread still runs: its lock and key stay.
        assert key.revoked == 0
        assert artifact_locks.acquire(base, folder.name, ttl_s=5) is False
    finally:
        release.set()
    # Once it is done, both go (not only at the lock's TTL).
    assert await _wait_until(lambda: key.revoked)
    assert key.revoked == 1
    assert await _wait_until(lambda: artifact_locks.acquire(base, folder.name, ttl_s=5)), "the lock was not released"


async def test_a_failing_lock_release_still_revokes_the_key_of_an_abandoned_sync(tmp_path, monkeypatch):
    folder, _base = _artifact(tmp_path)
    _publish_entry(folder)
    started, release = _blocking_set_title(monkeypatch)
    key = RecordingKey()
    monkeypatch.setattr(rename, "publish_credential", _returns(_credential(key)))
    monkeypatch.setattr(rename, "_release_lock", _refuses("release failed"))
    try:
        await _abandon_running_sync(folder, started)
    finally:
        release.set()
    assert await _wait_until(lambda: key.revoked)
    assert key.revoked == 1


async def test_turn_sync_keeps_preparation_inside_the_budget(tmp_path, monkeypatch):
    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    key = RecordingKey()

    async def slow_credential(_scope):
        await asyncio.sleep(5)
        return _credential(key)

    monkeypatch.setattr(rename, "publish_credential", slow_credential)
    monkeypatch.setattr(rename, "title_publish_url", _returns(MINDSHUB))
    loop = asyncio.get_running_loop()
    started = loop.time()
    await rename.sync_turn_link_titles(
        base, LOCAL_SCOPE, project_id=None, tracked={folder.name}, budget_s=0.2,
    )
    assert loop.time() - started < 2.0
    assert key.revoked == 0  # no credential was handed out yet


async def test_turn_sync_revokes_its_key_when_the_budget_runs_out_in_the_loop(tmp_path, monkeypatch):
    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    key = RecordingKey()

    async def slow_sync(*_a, **_kw):
        await asyncio.sleep(5)

    monkeypatch.setattr(rename, "publish_credential", _returns(_credential(key)))
    monkeypatch.setattr(rename, "title_publish_url", _returns(MINDSHUB))
    monkeypatch.setattr(rename, "sync_link_title", slow_sync)
    loop = asyncio.get_running_loop()
    started = loop.time()
    await rename.sync_turn_link_titles(
        base, LOCAL_SCOPE, project_id=None, tracked={folder.name}, budget_s=0.2,
    )
    assert loop.time() - started < 2.0
    assert key.revoked == 1


def _slow_lock_take(monkeypatch, wait):
    """The publish lock's take blocks in its file store thread after taking
    the lock, until *wait* returns."""
    import threading

    from cowork.services import artifact_autopublish, artifact_locks

    taken = threading.Event()

    def slow_acquire(*args, **kwargs):
        took = artifact_locks.acquire(*args, **kwargs)
        taken.set()
        wait()
        return took

    monkeypatch.setattr(artifact_autopublish, "acquire", slow_acquire)
    return taken


async def test_a_cancel_during_the_live_lock_take_frees_the_lock_it_took(tmp_path, monkeypatch):
    import threading

    from cowork.services import artifact_locks
    from cowork.services.artifact_autopublish import acquire_live_publish_lock

    folder, base = _artifact(tmp_path)
    may_return = threading.Event()
    taken = _slow_lock_take(monkeypatch, lambda: may_return.wait(5))
    task = asyncio.ensure_future(acquire_live_publish_lock(folder, LOCAL_SCOPE, timeout_s=5.0))
    try:
        assert await asyncio.to_thread(taken.wait, 5)
        task.cancel()
        await asyncio.sleep(0.1)
        assert not task.done(), "the cancel did not wait for the lock take"
    finally:
        may_return.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert artifact_locks.acquire(base, folder.name, ttl_s=5) is True


async def test_turn_sync_deadline_during_the_lock_take_leaves_no_lock(tmp_path, monkeypatch):
    from cowork.services import artifact_locks

    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    calls = _fake_set_title(monkeypatch)
    _slow_lock_take(monkeypatch, lambda: time.sleep(0.4))
    monkeypatch.setattr(rename, "publish_credential", _returns(_credential(RecordingKey())))
    monkeypatch.setattr(rename, "title_publish_url", _returns(MINDSHUB))

    await rename.sync_turn_link_titles(base, LOCAL_SCOPE, project_id=None, tracked={folder.name}, budget_s=0.2)

    assert calls == []
    assert artifact_locks.acquire(base, folder.name, ttl_s=5) is True


@pytest.mark.parametrize("ends_by", ["deadline", "cancel"])
async def test_turn_sync_keeps_its_key_for_an_abandoned_thread(tmp_path, monkeypatch, ends_by):
    from cowork.services import artifact_locks

    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    started, release = _blocking_set_title(monkeypatch)
    key = RecordingKey()
    monkeypatch.setattr(rename, "publish_credential", _returns(_credential(key)))
    monkeypatch.setattr(rename, "title_publish_url", _returns(MINDSHUB))
    try:
        sync = asyncio.ensure_future(rename.sync_turn_link_titles(
            base, LOCAL_SCOPE, project_id=None, tracked={folder.name},
            budget_s=1.0 if ends_by == "deadline" else 60.0,
        ))
        assert await _wait_until(started.is_set)
        if ends_by == "cancel":
            sync.cancel()
            with pytest.raises(asyncio.CancelledError):
                await sync
        else:
            await sync
        # The thread still sends with the turn's key.
        await asyncio.sleep(0.1)
        assert key.revoked == 0
        assert artifact_locks.acquire(base, folder.name, ttl_s=5) is False
    finally:
        release.set()
    assert await _wait_until(lambda: key.revoked)
    await asyncio.sleep(0.1)
    assert key.revoked == 1
    assert await _wait_until(lambda: artifact_locks.acquire(base, folder.name, ttl_s=5)), "the lock was not released"


async def test_turn_sync_revokes_its_key_after_an_abandoned_thread_that_raised(tmp_path, monkeypatch):
    import threading

    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    started, release = threading.Event(), threading.Event()

    def failing(*_a, **_kw):
        started.set()
        assert release.wait(10)
        raise RuntimeError("boom")

    monkeypatch.setattr(rename, "sync_published_title", failing)
    key = RecordingKey()
    monkeypatch.setattr(rename, "publish_credential", _returns(_credential(key)))
    monkeypatch.setattr(rename, "title_publish_url", _returns(MINDSHUB))
    try:
        await rename.sync_turn_link_titles(base, LOCAL_SCOPE, project_id=None, tracked={folder.name}, budget_s=0.5)
        assert started.is_set()
        assert key.revoked == 0
    finally:
        release.set()
    assert await _wait_until(lambda: key.revoked)
    assert key.revoked == 1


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
    monkeypatch.setattr(rename, "publish_credential", _refuses("no key for an answer of unsupported"))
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
    assert await rename.sync_link_title(LOCAL_SCOPE, folder, project_id=None, credential=_credential()) == "updated"
    assert seen == [True]


async def test_a_first_publish_running_alongside_keeps_its_report_id(tmp_path, monkeypatch):
    """publish_artifact holds publication_owner while it uploads; the sync
    answers a draft at once and touches only the link title of the publish's
    entry, so the publish's report id stays."""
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
    assert await rename.sync_link_title(LOCAL_SCOPE, folder, project_id=None, credential=_credential()) == "none"
    release.set()
    await publishing
    entry = json.loads((folder / ".published.json").read_text())["index.html"]
    assert entry["report_id"] == "rid1"
    # A sync after the publish sends the name for the publish's own report.
    assert await rename.sync_link_title(LOCAL_SCOPE, folder, project_id=None, credential=_credential()) == "updated"
    assert titles[-1] == "rid1"
    entry = json.loads((folder / ".published.json").read_text())["index.html"]
    assert entry["report_id"] == "rid1" and entry["link_title"] == "Sample slide"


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
    with pytest.raises(RuntimeError):
        await rename.sync_link_title(LOCAL_SCOPE, folder, project_id=None, credential=_credential())
    assert artifact_locks.acquire(base, folder.name, ttl_s=5) is True


async def test_a_passed_credential_is_not_revoked(tmp_path, monkeypatch):
    folder, _base = _artifact(tmp_path)
    _publish_entry(folder)
    _fake_set_title(monkeypatch)
    key = RecordingKey()
    assert await rename.sync_link_title(
        LOCAL_SCOPE, folder, project_id=None, credential=_credential(key),
    ) == "updated"
    assert key.revoked == 0


async def test_turn_sync_covers_a_metadata_only_rename_with_one_key(tmp_path, monkeypatch):
    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    synced, credentials = [], []
    key = RecordingKey()

    async def fake_credential(scope):
        credentials.append(_credential(key))
        return credentials[-1]

    async def fake_sync(scope, live_folder, *, project_id, credential, budget_s, lock_wait_s, abandoned):
        synced.append(live_folder)
        assert credential is credentials[0] and lock_wait_s == 0.0
        return "updated"

    monkeypatch.setattr(rename, "publish_credential", fake_credential)
    monkeypatch.setattr(rename, "title_publish_url", _returns(MINDSHUB))
    monkeypatch.setattr(rename, "sync_link_title", fake_sync)

    await rename.sync_turn_link_titles(base, LOCAL_SCOPE, project_id=None, tracked={folder.name, "gone"})

    assert synced == [folder]
    assert len(credentials) == 1 and key.revoked == 1


@pytest.fixture
def turn_ends(tmp_path, monkeypatch):
    """Ends an ordinary turn that touched an artifact, and answers the title its link then shows."""
    monkeypatch.setattr(app_written, "_folder", lambda: tmp_path / "app-written")
    monkeypatch.setattr(rename, "publish_credential", _returns(_credential()))
    monkeypatch.setattr(rename, "title_publish_url", _returns(MINDSHUB))
    _fake_set_title(monkeypatch)

    async def ends(folder, **kwargs):
        await rename.sync_turn_link_titles(
            folder.parent, LOCAL_SCOPE, project_id=None, tracked={folder.name}, **kwargs,
        )
        return json.loads((folder / ".published.json").read_text())["index.html"]["link_title"]

    return ends


async def test_a_name_a_factory_agent_gave_stays_off_the_link_until_it_is_another_one(tmp_path, monkeypatch, turn_ends):
    folder, base = _artifact(tmp_path)
    _publish_entry(folder, link_title="Sample slide")
    # A folder whose record can't be read doesn't keep the others from it.
    broken = base / "a-broken-one"
    broken.mkdir()
    (broken / "metadata.json").write_text(json.dumps({"name": "Broken"}))
    outdated = rename.link_title_outdated

    def reads(live_folder, *args, **kwargs):
        if live_folder == broken:
            raise RuntimeError("unreadable")
        return outdated(live_folder, *args, **kwargs)

    with monkeypatch.context() as unreadable:
        unreadable.setattr(rename, "link_title_outdated", reads)
        before = {**rename.link_titles_below(base), broken.name: None}
        rename.write_artifact_name(_source(base), folder, "The agent's name")
        # The broken one comes first.
        unreadable.setattr(rename, "link_titles_below", lambda _base: {
            broken.name: "Broken", folder.name: "The agent's name",
        })
        rename.hold_turn_names(base, before=before)
    assert await turn_ends(folder) == "Sample slide"
    rename.write_artifact_name(_source(base), folder, "The person's name")
    assert await turn_ends(folder) == "The person's name"


def test_a_factory_turn_holds_no_name_the_link_already_shows(tmp_path, monkeypatch):
    folder, base = _artifact(tmp_path)
    _publish_entry(folder, link_title="Sample slide")
    monkeypatch.setattr(app_written, "_folder", lambda: tmp_path / "app-written")
    rename.hold_turn_names(base, before={})
    rename.hold_turn_names(tmp_path / "no-such-project", before={})
    assert not (tmp_path / "app-written").exists()


async def test_a_factory_turn_holds_no_name_that_lagged_before_it_started(tmp_path, turn_ends):
    folder, base = _artifact(tmp_path)
    _publish_entry(folder, link_title="Sample slide")
    rename.write_artifact_name(_source(base), folder, "An ordinary chat's name")
    rename.hold_turn_names(base, before=rename.link_titles_below(base))
    assert await turn_ends(folder) == "An ordinary chat's name"


@pytest.mark.parametrize(("given", "shown"), [
    ({"slug": "sample-slide-1883d952", "name": "  An ordinary\nchat's name "}, "An ordinary chat's name"),
    ({"slug": "./sample-slide-1883d952/", "name": "An ordinary chat's name"}, "An ordinary chat's name"),
    ({"slug": "sample-slide-1883d952", "name": "A name it gave before that"}, "Sample slide"),
    ({"slug": "another-slide", "name": "An ordinary chat's name"}, "Sample slide"),
    ({"slug": "sample-slide-1883d952", "primary": "index.html"}, "Sample slide"),
], ids=["its-own", "its-own-by-path", "another-name", "another-artifact", "no-name"])
async def test_an_ordinary_turns_own_rename_reaches_the_link_when_a_factory_turn_ends_first(
    tmp_path, turn_ends, given, shown,
):
    folder, base = _artifact(tmp_path)
    _publish_entry(folder, link_title="Sample slide")
    before = rename.link_titles_below(base)
    rename.write_artifact_name(_source(base), folder, "An ordinary chat's name")
    rename.hold_turn_names(base, before=before)
    rows = [
        {"role": "assistant", "content": [{"type": "text", "text": "Renaming it."}, {
            "type": "tool_use", "id": "t1", "name": "update_artifact", "input": given,
        }]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]},
        {"role": "assistant", "content": "Done."},
    ]
    assert await turn_ends(folder, given=rename.names_given(rows)) == shown


@pytest.mark.parametrize("by", ["publish", "rename-while-it-publishes", "rename"])
async def test_a_held_name_is_held_no_longer_once_the_link_shows_it(tmp_path, monkeypatch, turn_ends, by):
    from cowork.services import publish

    folder, base = _artifact(tmp_path)
    _publish_entry(folder, link_title="Sample slide")
    before = rename.link_titles_below(base)
    rename.write_artifact_name(_source(base), folder, "The agent's name")
    rename.hold_turn_names(base, before=before)
    assert await turn_ends(folder) == "Sample slide"
    if by != "rename":
        if by == "rename-while-it-publishes":
            rename.write_artifact_name(_source(base), folder, "Sample slide")

        def upload(_path, *, title=None, **_kwargs):
            rename.write_artifact_name(_source(base), folder, "The agent's name")
            return {"view_url": "https://view.example/r/1", "report_id": "rep1", "md5": "m"}

        monkeypatch.setattr("anton.publisher.publish", upload)
        publish.publish_artifact(folder, artifacts_base=base, api_key="k", publish_url=MINDSHUB)
    else:
        assert await rename.sync_link_title(LOCAL_SCOPE, folder, project_id=None, credential=_credential()) == "updated"
    # An ordinary chat gives it another name, then the same one again.
    for name in ("Another name", "The agent's name"):
        rename.write_artifact_name(_source(base), folder, name)
        assert await turn_ends(folder) == name


async def test_a_held_name_stays_off_the_link_while_the_apps_digests_cant_be_read(tmp_path, monkeypatch, turn_ends):
    folder, base = _artifact(tmp_path)
    _publish_entry(folder, link_title="Sample slide")
    before = rename.link_titles_below(base)
    rename.write_artifact_name(_source(base), folder, "The agent's name")
    rename.hold_turn_names(base, before=before)

    def fail(*_args):
        raise OSError(errno.EMFILE, "Too many open files")

    with monkeypatch.context() as unreadable:
        unreadable.setattr(app_written, "recorded", fail)
        assert await turn_ends(folder) == "Sample slide"
        # A publish that sent the name goes on. Whether it was the held one can't be told, so it stays held.
        rename.link_shows(folder, "The agent's name")
    assert await turn_ends(folder) == "Sample slide"


async def test_turn_sync_skips_a_held_publish_lock_at_once(tmp_path, monkeypatch):
    from cowork.services import artifact_locks

    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    calls = _fake_set_title(monkeypatch)
    monkeypatch.setattr(rename, "title_publish_url", _returns(MINDSHUB))
    taken = []

    async def credential(scope):
        taken.append(True)
        return _credential()

    monkeypatch.setattr(rename, "publish_credential", credential)
    assert artifact_locks.acquire(base, folder.name, ttl_s=180)  # an abandoned autopublish holds it
    loop = asyncio.get_running_loop()
    started = loop.time()
    await rename.sync_turn_link_titles(base, LOCAL_SCOPE, project_id=None, tracked={folder.name})
    assert loop.time() - started < 1.0
    assert taken == [True] and calls == []


@pytest.mark.parametrize("tracked, published, offered", [
    pytest.param(None, True, True, id="no-list"),
    pytest.param(set(), True, True, id="empty-list"),
    pytest.param("artifact", False, True, id="only-drafts"),
    pytest.param("artifact", True, False, id="no-title-route"),
    pytest.param("artifact", "title-already-sent", True, id="title-already-sent"),
    pytest.param("artifact", "another-publisher", True, id="another-publisher"),
])
async def test_turn_sync_fetches_no_credential(tmp_path, monkeypatch, tracked, published, offered):
    folder, base = _artifact(tmp_path)
    if published == "title-already-sent":
        _publish_entry(folder, link_title="Sample slide")
    elif published == "another-publisher":
        _publish_entry(folder, publisher_origin="https://publisher.example.com")
    elif published:
        _publish_entry(folder)
    monkeypatch.setattr(rename, "title_publish_url", _returns(MINDSHUB if offered else None))
    monkeypatch.setattr(rename, "publish_credential", _refuses("no credential is needed"))
    tracked = {folder.name} if tracked == "artifact" else tracked
    await rename.sync_turn_link_titles(base, LOCAL_SCOPE, project_id=None, tracked=tracked)


@pytest.mark.parametrize("owned, project_id, asks, syncs", [
    pytest.param(False, "project-1", True, False, id="another-members-artifact"),
    pytest.param(True, "project-1", True, True, id="the-members-own-artifact"),
    pytest.param(True, None, False, False, id="without-a-project"),
])
async def test_turn_sync_in_org_mode(tmp_path, monkeypatch, owned, project_id, asks, syncs):
    from cowork.db.scoped import TenantScope
    from cowork.services.artifact_autopublish import OwnedSlugs

    folder, base = _artifact(tmp_path)
    _publish_entry(folder)
    org = TenantScope(org_mode=True, org_id="org-1", user_id="user-1")
    asked, synced = [], []

    async def owned_slugs(**kw):
        asked.append(kw["slugs"])
        return OwnedSlugs(owned=list(kw["slugs"]) if owned else [], not_owner=0 if owned else 1, owner_unknown=0)

    async def fake_sync(scope, live_folder, **_kw):
        synced.append(live_folder)
        return "updated"

    monkeypatch.setattr("cowork.services.artifact_autopublish._owned_slugs", owned_slugs)
    monkeypatch.setattr(rename, "title_publish_url", _returns(MINDSHUB))
    monkeypatch.setattr(rename, "publish_credential", _returns(_credential()))
    monkeypatch.setattr(rename, "sync_link_title", fake_sync)

    await rename.sync_turn_link_titles(base, org, project_id=project_id, tracked={folder.name})

    assert asked == ([[folder.name]] if asks else [])
    assert synced == ([folder] if syncs else [])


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
    synced = []
    key = RecordingKey()

    async def fake_sync(scope, live_folder, **_kw):
        synced.append(live_folder.name)
        if len(synced) == 1:
            raise RuntimeError("boom")
        return "updated"

    monkeypatch.setattr(rename, "publish_credential", _returns(_credential(key)))
    monkeypatch.setattr(rename, "title_publish_url", _returns(MINDSHUB))
    monkeypatch.setattr(rename, "sync_link_title", fake_sync)

    await rename.sync_turn_link_titles(base, LOCAL_SCOPE, project_id=None, tracked={first.name, second.name})

    assert sorted(synced) == sorted([first.name, second.name])
    assert key.revoked == 1
