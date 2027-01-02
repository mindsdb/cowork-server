"""Which docs are shared, catching them up at startup, and the debouncer their follow-ups run on."""
from __future__ import annotations

import asyncio
import contextvars
import json
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import SecretStr
from starlette.requests import Request

from cowork.db.scoped import LOCAL_SCOPE, TenantScope
from cowork.docs import republish, sharing, sync
from cowork.docs.debounce import Debouncer
from cowork.docs.service import create_doc
from cowork.docs.store import DOC_HTML
from cowork.models.published_page import PageClaim
from cowork.services import app_written, publish
from cowork.services import published_page_ownership as ownership
from cowork.services.artifacts import ProjectArtifacts, _unpublish_folder, delete_artifact_from_source
from cowork.services.publish import take_doc_as_it_is
from tests.anton_minds_fake import fake_minds_requests

PAGE_URL = "https://view.staging.mindshub.ai/view/215f76ea7/4bbd890f"
PUBLISHER = "https://publisher.invalid"
KEY = "artifact/814c74db-0218-48d5-a29d-50be7bbfa243"


def _publish_record(folder: Path, **entry) -> None:
    (folder / ".published.json").write_text(json.dumps({DOC_HTML: {
        "url": PAGE_URL, "published": True, "artifact_key": KEY, "report_id": "4bbd890f", **entry,
    }}))


def _settle(pending, timeout: float = 2.0) -> None:
    end = time.monotonic() + timeout
    while pending() and time.monotonic() < end:
        time.sleep(0.01)


@pytest.fixture(autouse=True)
def _no_republish_left_waiting():
    """The republish debouncer is one for the process. A republish an earlier
    test left waiting would fire during a later one, against that test's
    stand-ins, so none crosses a test's edge."""
    republish._republishes.cancel_all()
    yield
    republish._republishes.cancel_all()


@pytest.fixture
def folder(tmp_path):
    """A doc, shared at PAGE_URL."""
    made = create_doc(tmp_path / ".anton" / "artifacts", title="Launch plan", markdown="Launch is Nov 18.").folder
    _publish_record(made)
    return made


# --- which docs are shared ---


def test_the_shared_docs_are_the_doc_folders_with_a_live_page(folder, tmp_path, monkeypatch):
    root = folder.parent
    unshared = create_doc(root, title="Not shared", markdown="x").folder
    (root / ".hidden").mkdir()
    (root / "notes").mkdir()
    monkeypatch.setattr(sharing, "artifacts_sources_for_scan",
                        lambda scope: [SimpleNamespace(base=str(root)), SimpleNamespace(base=str(tmp_path / "gone"))])
    assert sorted(sharing.doc_folders()) == sorted([folder, unshared])
    assert [f for f in sharing.doc_folders() if sharing.is_shared(f)] == [folder]
    _publish_record(unshared)
    assert sharing.is_shared(unshared)
    _publish_record(unshared, published=False)
    assert not sharing.is_shared(unshared)


def _stops_sharing(folder: Path) -> None:
    publish.unpublish_artifact(folder / DOC_HTML, artifacts_base=folder.parent, api_key="k", publish_url=PUBLISHER)


def _is_deleted(folder: Path) -> None:
    _unpublish_folder(folder, artifacts_base=folder.parent, api_key="k", publish_url=PUBLISHER)


def _is_deleted_as_a_copy(folder: Path) -> None:
    """Another page's record says that the same page is down already."""
    record = json.loads((folder / ".published.json").read_text())
    record["copy.html"] = {**record[DOC_HTML], "published": False}
    (folder / ".published.json").write_text(json.dumps(record))
    _is_deleted(folder)


def _is_deleted_through_its_row(folder: Path) -> None:
    """As a deleted project takes its pages down, before its files."""
    asyncio.run(delete_artifact_from_source(
        source=ProjectArtifacts(base=folder.parent, project_id=None, project_name="project"), folder_name=folder.name,
        expected_artifact_id=None, api_key="k", publish_url=PUBLISHER, scope=LOCAL_SCOPE, remove=False,
    ))


@pytest.mark.parametrize("claim", [None, PageClaim.OWNED, PageClaim.NO_OWNER_RECORD])
@pytest.mark.parametrize("comes_down", [
    _stops_sharing, _is_deleted, _is_deleted_as_a_copy, _is_deleted_through_its_row,
])
def test_a_docs_page_that_comes_down_leaves_the_doc_noted_as_not_shared(folder, monkeypatch, comes_down, claim):
    """Each way a page comes down while its doc can stay, with and without a record of who owns each page."""
    monkeypatch.setattr("anton.publisher.unpublish", lambda *_args, **_kwargs: {"deleted": True})
    if claim is not None:
        owner = SimpleNamespace(
            claim=lambda *_args, **_kwargs: claim,
            checked_report_id=lambda report_id, **_kwargs: report_id if claim is PageClaim.OWNED else None,
        )
        monkeypatch.setattr(ownership, "protects_publisher", lambda _url: True)
        monkeypatch.setattr(ownership, "publication_owner", lambda *_args, **_kwargs: nullcontext(owner))
    shared = json.loads((folder / ".published.json").read_text())[DOC_HTML]
    app_written.record(folder, {app_written.SHARING_PART: publish.shared_with(shared)})
    comes_down(folder)
    if comes_down is _is_deleted_as_a_copy and claim is PageClaim.NO_OWNER_RECORD:
        return  # nothing is sent and nothing is recorded
    assert not sharing.is_shared(folder)
    assert app_written.recorded(folder, app_written.SHARING_PART) == app_written.NOT_SHARED


def test_another_page_that_comes_down_says_nothing_about_the_doc(folder, monkeypatch):
    monkeypatch.setattr("anton.publisher.unpublish", lambda *_args, **_kwargs: {"deleted": True})
    record = json.loads((folder / ".published.json").read_text())
    shared = publish.shared_with(record[DOC_HTML])
    app_written.record(folder, {app_written.SHARING_PART: shared})
    (folder / "notes.html").write_text("<html></html>")
    (folder / ".published.json").write_text(json.dumps({**record, "notes.html": {**record[DOC_HTML], "report_id": "n"}}))
    publish.unpublish_artifact(folder / "notes.html", artifacts_base=folder.parent, api_key="k", publish_url=PUBLISHER)
    assert app_written.recorded(folder, app_written.SHARING_PART) == shared


def test_the_scan_reads_no_metadata_of_a_folder_without_a_doc_page(folder, monkeypatch):
    root = folder.parent
    other = root / "chart-1234abcd"
    other.mkdir()
    (other / "index.html").write_text("<p>chart</p>")
    read = []
    real = sharing.is_doc_folder
    monkeypatch.setattr(sharing, "is_doc_folder", lambda f: read.append(f.name) or real(f))
    monkeypatch.setattr(sharing, "artifacts_sources_for_scan", lambda scope: [SimpleNamespace(base=str(root))])
    assert list(sharing.doc_folders()) == [folder]
    assert read == [folder.name]


# --- catching up at startup ---


def test_startup_republishes_a_page_that_changed_since_it_went_out(folder, monkeypatch, tmp_path):
    scheduled = []
    monkeypatch.setattr(app_written, "_folder", lambda: tmp_path / "app-written")
    monkeypatch.setattr(republish, "schedule", lambda f, **kw: scheduled.append(f) or True)
    monkeypatch.setattr(republish, "compute_publish_md5", lambda page, **kw: "new")
    _publish_record(folder, last_md5="new")
    republish.catch_up(folder)
    assert scheduled == []  # what went out is what the page is
    _publish_record(folder, last_md5="old")  # e.g. an edit just before the app quit
    republish.catch_up(folder)
    assert scheduled == [folder]
    app_written.note_agent_ran()
    republish.catch_up(folder)
    assert scheduled == [folder]  # a record the app didn't write
    take_doc_as_it_is(folder)
    republish.catch_up(folder)
    assert scheduled == [folder, folder]


def test_startup_catches_each_shared_doc_up_and_one_failing_holds_none_back(folder, tmp_path, monkeypatch):
    other = create_doc(tmp_path / "b" / ".anton" / "artifacts", title="Other", markdown="x").folder
    _publish_record(other)
    caught = []

    def catch_up(f, **kw):
        if f == folder:
            raise OSError("disk full")
        caught.append(f)

    monkeypatch.setattr(sync, "doc_folders", lambda: [folder, other])
    monkeypatch.setattr(sync.republish, "catch_up", catch_up)
    sync.catch_up_shared_docs()
    assert caught == [other]


def test_a_server_several_people_share_catches_nothing_up_at_startup(monkeypatch):
    monkeypatch.setattr(sync, "tenant_scope_required", lambda: True)
    monkeypatch.setattr(sync.threading, "Thread", lambda **kw: pytest.fail("walked the projects"))
    sync.start()


# --- the debouncer ---


def test_only_the_newest_of_a_burst_runs_in_the_context_it_was_asked_in():
    runs = []
    who = contextvars.ContextVar("who", default="nobody")
    debouncer = Debouncer(0.02, what="test")
    for n in range(3):
        who.set(f"call {n}")
        debouncer.schedule("k", lambda: runs.append(who.get()))
    _settle(debouncer.pending)
    time.sleep(0.05)
    assert runs == ["call 2"]


def test_a_replaced_run_that_already_fired_stands_down():
    runs = []
    debouncer = Debouncer(0.0, what="test")
    debouncer._waiting["k"] = threading.Timer(1, lambda: None)  # a newer schedule took its place
    debouncer._fire("k", contextvars.copy_context(), lambda: runs.append("old"))
    assert runs == [] and debouncer.pending() == ["k"]
    debouncer.cancel_all()
    assert debouncer.pending() == []


def test_a_republish_asks_whether_the_doc_is_still_shared_under_the_pages_publish_lock(tmp_path, monkeypatch):
    """Stop sharing takes the page's publish lock while it takes the page down, so
    the check and the upload under it can't have an unshare land between them."""
    import contextlib

    folder = create_doc(tmp_path, title="Plan", markdown="Hi.", by="user").folder
    events = []
    # The debouncer is the module's own: a republish another test in this
    # worker scheduled can still fire under these fakes, so only this doc's
    # steps are recorded, and nothing is left waiting from before.
    republish._republishes.cancel_all()
    page = str(folder / DOC_HTML)

    @contextlib.contextmanager
    def publish_lock(artifact, *, published_dir, publish_url, scope):
        mine = (artifact, published_dir) == (folder / DOC_HTML, folder)
        if mine:
            events.append("lock")
        yield
        if mine:
            events.append("unlock")

    def is_shared(f):
        if f == folder:
            events.append("shared?")
        return True

    def update_artifact(target, **_kwargs):
        if target == page:
            events.append("upload")

    monkeypatch.setattr(republish, "publication_owner", publish_lock)
    monkeypatch.setattr(republish, "desktop_publish_credential", lambda: ("key", "https://publish.test"))
    monkeypatch.setattr(republish, "is_shared", is_shared)
    monkeypatch.setattr(republish, "update_artifact", update_artifact)
    monkeypatch.setattr(republish._republishes, "delay", 0.0)
    assert republish.schedule(folder)
    _settle(republish.pending)
    end = time.monotonic() + 2
    while "unlock" not in events and time.monotonic() < end:
        time.sleep(0.01)
    assert events == ["shared?", "lock", "shared?", "upload", "unlock"]


def test_a_republish_that_found_the_doc_being_saved_goes_again(tmp_path, monkeypatch):
    import contextlib

    from cowork.services.publish import DocBeingSaved

    folder = create_doc(tmp_path, title="Plan", markdown="Hi.", by="user").folder
    republish._republishes.cancel_all()
    tries = []

    def update_artifact(target, **_kwargs):
        if target == str(folder / DOC_HTML):
            tries.append(target)
            if len(tries) == 1:
                raise DocBeingSaved("held")

    monkeypatch.setattr(republish, "publication_owner", lambda *a, **kw: contextlib.nullcontext())
    monkeypatch.setattr(republish, "desktop_publish_credential", lambda: ("key", "https://publish.test"))
    monkeypatch.setattr(republish, "is_shared", lambda f: True)
    monkeypatch.setattr(republish, "update_artifact", update_artifact)
    monkeypatch.setattr(republish._republishes, "delay", 0.0)
    assert republish.schedule(folder)
    end = time.monotonic() + 2
    while len(tries) < 2 and time.monotonic() < end:
        time.sleep(0.01)
    assert len(tries) == 2


def test_desktop_publish_lifecycle_uses_the_launch_origin(folder, private_inference_launch, offline_publisher_transport, monkeypatch):
    from cowork.api.v1.endpoints import publish as routes
    from cowork.harnesses.anton_harness import tools
    from cowork.services import artifacts, publish

    page = str(folder / DOC_HTML)
    monkeypatch.setenv("ANTON_PUBLISH_URL", "https://old-publisher.example.test")
    settings = SimpleNamespace(minds_api_key=SecretStr("example-account-key"), openai_base_url="",
                               minds_url="https://old-api.example.test", publish_url="https://saved.example.test")
    monkeypatch.setattr(publish, "get_user_settings", lambda: settings)
    monkeypatch.setattr(artifacts, "_scan_artifact_dirs", lambda *, scope: [folder.parent])
    monkeypatch.setattr(publish, "_scan_artifact_dirs", lambda *, scope: [folder.parent])
    requests = []

    def transport(url, key, *, method, **kwargs):
        requests.append((method, url, key))
        if method == "DELETE":
            return json.dumps({"deleted": True, "report_id": "rep-7"}).encode()
        return json.dumps({"report_id": "rep-7", "md5": "v2", "view_url": f"{private_inference_launch}/view/rep-7",
                           "current_md5": "v2", "versions": []}).encode()

    fake_minds_requests(monkeypatch, transport)
    monkeypatch.setattr(republish._republishes, "schedule", lambda _key, fn: fn())
    routes.publish_artifact(routes._PublishBody(path=page), Request({"type": "http", "headers": []}), LOCAL_SCOPE)
    tools._publish_artifact(page)
    assert republish.schedule(folder, scope=LOCAL_SCOPE)
    publish.list_versions(page, scope=LOCAL_SCOPE)
    publish.activate_version(page, "v2", scope=LOCAL_SCOPE)
    routes.unpublish_artifact(LOCAL_SCOPE, page)

    assert requests == [(method, private_inference_launch + path, "example-account-key") for method, path in (
        ("POST", "/upload"), ("POST", "/upload"), ("POST", "/upload"), ("GET", "/versions/rep-7"),
        ("POST", "/activate/rep-7"), ("DELETE", "/delete/rep-7"),
    )]


def test_old_publisher_keeps_desktop_shares_readable_and_rejects_network_operations(folder, private_inference_launch, monkeypatch):
    import asyncio

    from anton import minds_client
    from fastapi import HTTPException
    from sqlmodel import Session, create_engine

    from cowork.api.v1.endpoints import artifacts as artifact_routes, publish as routes
    from cowork.common.settings import runtime_credential
    from cowork.models.setting import Setting
    from cowork.services import artifacts, publish
    from cowork.services.settings import SettingService

    monkeypatch.delattr(minds_client, "open_same_origin_request", raising=False)

    def unexpected_request(*args, **kwargs):
        pytest.fail("The old publisher must never issue a network request for the desktop")

    fake_minds_requests(monkeypatch, unexpected_request)
    monkeypatch.setattr(minds_client, "minds_request", unexpected_request)
    monkeypatch.setattr(runtime_credential, "_minds_credential", None)
    engine = create_engine("sqlite://")
    Setting.__table__.create(engine)
    with Session(engine) as session:
        service = SettingService(session)
        service.upsert_setting("minds_api_key", "test-key")
        settings = service.load()
    monkeypatch.setattr(publish, "get_user_settings", lambda: settings)
    monkeypatch.setattr(artifacts, "_scan_artifact_dirs", lambda *, scope: [folder.parent])
    monkeypatch.setattr(publish, "_scan_artifact_dirs", lambda *, scope: [folder.parent])
    page = str(folder / DOC_HTML)
    request = Request({"type": "http", "headers": []})
    for operation in (
        lambda: routes.publish_artifact(routes._PublishBody(path=page), request, LOCAL_SCOPE),
        lambda: routes.update_artifact(routes._UpdateBody(path=page), request, LOCAL_SCOPE),
        lambda: asyncio.run(routes.list_versions_endpoint(LOCAL_SCOPE, path=page)),
        lambda: routes.activate_version_endpoint(routes._ActivateBody(path=page, md5="test"), LOCAL_SCOPE),
        lambda: routes.artifact_stats_endpoint(LOCAL_SCOPE, path=page),
        lambda: routes.unpublish_artifact(LOCAL_SCOPE, path=page),
        lambda: artifact_routes.delete_artifact_endpoint(LOCAL_SCOPE, path=page),
    ):
        with pytest.raises(HTTPException) as error:
            operation()
        assert error.value.status_code == 503
        assert "updated Anton publisher" in error.value.detail
    # Legacy records require a list request to verify before deleting. A newer
    # record can identify its publisher locally and would proceed directly to delete.
    _publish_record(folder, publisher_origin=private_inference_launch)
    with pytest.raises(HTTPException) as error:
        routes.unpublish_artifact(LOCAL_SCOPE, path=page)
    assert error.value.status_code == 503
    assert publish.published_state(page, scope=LOCAL_SCOPE)["url"] == PAGE_URL


def test_two_runs_of_one_key_never_overlap():
    """A publish that outlasts the delay: the next one waits for it rather than racing it."""
    active, most, runs = [0], [0], []
    guard = threading.Lock()

    def run(n):
        with guard:
            active[0] += 1
            most[0] = max(most[0], active[0])
        time.sleep(0.15)
        with guard:
            active[0] -= 1
        runs.append(n)

    debouncer = Debouncer(0.0, what="test")
    debouncer.schedule("k", lambda: run(1))
    time.sleep(0.05)  # the first is running now
    debouncer.schedule("k", lambda: run(2))
    end = time.monotonic() + 2
    while len(runs) < 2 and time.monotonic() < end:
        time.sleep(0.01)
    assert runs == [1, 2] and most[0] == 1


ORG = TenantScope(org_mode=True, org_id="org-1", user_id="u1")


def _deployment(monkeypatch, *, mode="org"):
    monkeypatch.setattr(republish, "get_app_settings", lambda: SimpleNamespace(tenancy_mode=mode))
    queued = []
    monkeypatch.setattr("cowork.docs.publish_queue.schedule_enqueue", lambda job: queued.append(job) or True)
    return queued


def test_an_org_deployment_queues_the_page_in_redis(folder, monkeypatch):
    queued = _deployment(monkeypatch)
    assert republish.schedule(folder, scope=ORG, project_id="p1", artifact_id="a1")
    job = queued[0]
    assert (job.artifact_id, job.project_id, job.slug, job.org_id) == ("a1", "p1", folder.name, "org-1")
    assert job.artifacts_base == str(folder.parent)


def test_an_org_deployment_queues_nothing_without_an_org_scope_a_project_or_a_doc_id(folder, monkeypatch):
    queued = _deployment(monkeypatch)
    assert not republish.schedule(folder, scope=LOCAL_SCOPE, project_id="p1", artifact_id="a1")
    assert not republish.schedule(folder, scope=ORG, project_id=None, artifact_id="a1")
    assert not republish.schedule(folder, scope=ORG, project_id="p1", artifact_id=None)
    assert queued == []


def test_a_local_deployment_that_trusts_identity_headers_keeps_the_desktop_republish(folder, monkeypatch):
    queued = _deployment(monkeypatch, mode="local")
    monkeypatch.setattr(republish, "is_shared", lambda f: True)
    debounced = []
    monkeypatch.setattr(republish._republishes, "schedule", lambda key, fn: debounced.append(key))
    personal = TenantScope(personal=True, org_id="me", user_id="me")
    assert republish.schedule(folder, scope=personal, project_id="p1", artifact_id="a1")
    assert debounced == [str(folder / "doc.html")] and queued == []


def test_importing_the_republish_module_leaves_the_org_queue_unloaded():
    import subprocess
    import sys

    org_only = ("cowork.docs.publish_queue", "cowork.docs.redis_changelog", "cowork.turnqueue.redis_client",
                "cowork.services.live_publish", "cowork.services.artifact_autopublish")
    code = ("import sys, cowork.docs.republish; "
            f"print(sorted(m for m in {org_only!r} if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=Path(__file__).resolve().parents[1], timeout=120)
    assert out.stdout.strip() == "[]"
