"""Artifact routes find their folder off the event loop, with no pooled
connection held, and a stuck file store refuses only the requests that need it.

On 28 Oct a slow shared file store froze staging pods: the artifact review
and workspace routes ran their folder lookup on the event loop, so liveness
waited behind them until the kubelet restarted the pod. These tests make the
lookup slow, or stuck, at the lowest file store helper every route reaches
(``artifact_identity.opened_artifact_root``), the way the file store was.

Requests go through httpx.ASGITransport on the test's own loop, so a lookup
that blocked the loop shows up as missing heartbeat ticks and a slow
liveness answer, not only as a slow request.
"""
from __future__ import annotations

import asyncio
import builtins
import contextlib
import contextvars
import io
import json
import os
import shutil
import stat
import threading
import time
from functools import partial
from pathlib import Path
from collections.abc import Iterator
from types import SimpleNamespace
from typing import NamedTuple
from uuid import UUID, uuid4

import anyio
import httpx
import pytest
from _artifact_sharing import artifacts_shared_with_the_org  # noqa: F401
from fastapi import HTTPException
from sqlmodel import Session, select
from starlette.types import ASGIApp

import cowork.db.session as db_session
from cowork.api.v1 import artifact_scope
from cowork.api.v1.endpoints import artifact_workspace
from cowork.coding.service import close_cached_coding_service
from cowork.common import private_project
from cowork.common.settings.app_settings import get_app_settings
from cowork.db import units
from cowork.db.scoped import LOCAL_SCOPE, TenantScope
from cowork.draft_host import app as draft_app
from cowork.models.artifact_location import ArtifactLocation
from cowork.models.project import Project
from cowork.server import create_app
from cowork.services import artifact_files, artifact_identity, artifact_roots
from cowork.services.artifact_identity import ensure_full_id
from cowork.services.projects import ProjectService
from tests.support.pinned_responses import served_body

import _blocking_guard as blocking_guard
import test_artifacts_api_tenancy as tenancy
from draft_host_support import DRAFT_HOST, FETCH, configure_draft_env, draft_token
from test_artifact_roots import _count_hops
from test_artifacts_api_tenancy import session  # noqa: F401  (fixture)

ARTIFACT_ID = "0f9e8d7c6b5a49388271605f4e3d2c1b"
SLOW_SECONDS = 3.0
# A blocked loop holds liveness for the whole SLOW_SECONDS, so half of it still
# catches one and leaves a loaded CI runner room.
LIVE_BUDGET_SECONDS = SLOW_SECONDS / 2
LIVE = "/api/v1/health/live"
WORKSPACE = f"/api/v1/artifacts/workspace/local/{ARTIFACT_ID}"
REVIEW = f"{WORKSPACE}/review"

# These tests time the event loop; see without_gc_pauses.
pytestmark = pytest.mark.usefixtures("artifacts_shared_with_the_org", "without_gc_pauses")

# Every route that resolves an artifact folder: the review and source routes,
# the owner-gated workspace routes, the audience any reviewer reads, and the
# private draft. Each body passes
# validation, so the request reaches the lookup.
ROUTES = [
    ("GET", REVIEW, None),
    ("GET", WORKSPACE, None),
    ("PUT", WORKSPACE, {"content": "x", "expectedRevisionId": "r1"}),
    ("POST", f"{WORKSPACE}/export", {"format": "html"}),
    ("GET", f"{WORKSPACE}/revisions", None),
    ("GET", f"{WORKSPACE}/access", None),
    ("GET", f"{WORKSPACE}/audience", None),
    ("PUT", f"{WORKSPACE}/access", {"access": {"mode": "public"}}),
    ("POST", f"{WORKSPACE}/comments-access", None),
    ("GET", f"{WORKSPACE}/revisions/r1", None),
    ("POST", f"{WORKSPACE}/revisions/r1/restore", {"expectedRevisionId": "r1"}),
    (
        "POST",
        f"{WORKSPACE}/agent-repairs",
        {
            "expectedRevisionId": "r1",
            "commentThreadId": "t1",
            "thread": [{"text": "fix it"}],
            "conversationId": str(UUID(int=7)),
        },
    ),
    ("GET", f"{WORKSPACE}/agent-repairs/rep1", None),
    ("POST", f"{WORKSPACE}/agent-repairs/release", {"commentThreadId": "t1"}),
    ("POST", f"{WORKSPACE}/agent-repairs/rep1/cancel", None),
    ("POST", f"{WORKSPACE}/agent-repairs/rep1/decision", {"status": "rejected"}),
    ("GET", f"/api/v1/artifacts/drafts/local/{ARTIFACT_ID}/index.html", None),
]

# The request a lookup belongs to: set by `_marked` on the request's task,
# copied into every worker thread the request's work runs on.
_request: contextvars.ContextVar[dict] = contextvars.ContextVar("request")


def _marked(app):
    async def marked(scope, receive, send):
        if scope["type"] == "http":
            headers = dict(scope["headers"])
            _request.set({
                "route": (scope["method"], scope["path"]),
                "user": headers.get(b"x-user-id", b"").decode(),
                "slept": False,
            })
        await app(scope, receive, send)

    return marked


@pytest.fixture
def seeded_artifact():
    """One artifact in the desktop's general project, which `local` resolves."""
    folder = Path(get_app_settings().project.root_dir) / "general" / ".anton" / "artifacts" / "brief"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metadata.json").write_text(
        json.dumps({"id": ARTIFACT_ID, "type": "html-app", "title": "Brief", "primary": "index.html"})
    )
    (folder / "index.html").write_text("<!doctype html><p>brief</p>")
    artifact_identity._clear_identity_indexes()
    yield folder
    shutil.rmtree(folder, ignore_errors=True)
    artifact_identity._clear_identity_indexes()


@pytest.fixture
def slow_lookup(monkeypatch, seeded_artifact):
    """Each request's first artifact root lookup sleeps SLOW_SECONDS. Returns
    the routes whose lookup slept."""
    real = artifact_identity.opened_artifact_root
    reached: list[tuple[str, str]] = []

    @contextlib.contextmanager
    def slow(source):
        request = _request.get(None)
        if request is not None and not request["slept"]:
            request["slept"] = True
            reached.append(request["route"])
            time.sleep(SLOW_SECONDS)
        with real(source) as root:
            yield root

    monkeypatch.setattr(artifact_identity, "opened_artifact_root", slow)
    return reached


async def _heartbeat(counter: list[int]) -> None:
    while True:
        await asyncio.sleep(0.01)
        counter[0] += 1


async def _live_latencies(client, loop, until) -> list[float]:
    """Ask liveness every 0.2 s and time each answer from when it was due, so
    a stalled loop counts against it even when the ask itself starts late."""
    latencies = []
    first = loop.time()
    while not until():
        due = first + 0.2 * len(latencies)
        await asyncio.sleep(max(0.0, due - loop.time()))
        response = await client.get(LIVE)
        latencies.append(loop.time() - due)
        assert response.status_code == 200
    return latencies


async def test_every_artifact_route_leaves_the_loop_and_liveness_free_while_its_lookup_is_slow(
    slow_lookup, granted_product_permissions,
):
    loop = asyncio.get_running_loop()
    ticks = [0]
    transport = httpx.ASGITransport(app=_marked(create_app()), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        beat = asyncio.create_task(_heartbeat(ticks))
        started = loop.time()
        routes = [asyncio.create_task(client.request(m, p, json=b)) for m, p, b in ROUTES]
        try:
            latencies = await _live_latencies(client, loop, lambda: all(t.done() for t in routes))
            await asyncio.gather(*routes)
        finally:
            beat.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await beat
        elapsed = loop.time() - started

    assert latencies, "every route finished before liveness was asked"
    assert max(latencies) < LIVE_BUDGET_SECONDS, f"liveness waited {max(latencies):.2f}s"
    # A free loop ticks about 100 times a second here; a blocked one stops.
    assert ticks[0] >= 50 * elapsed * 0.5, f"{ticks[0]} heartbeat ticks in {elapsed:.1f}s"
    assert sorted(slow_lookup) == sorted((method, path) for method, path, _ in ROUTES)


@pytest.fixture
def older_desktop_anton(monkeypatch, seeded_artifact):
    """The desktop, with the seeded project's .anton open to the group and others, as an older build left it.

    Each artifact route's lookup then checks the folder before it reads from
    it (check_before_reading), which makes it private again, and that check
    walks every entry below it (_check_tree_once). Yields the .anton.
    """
    monkeypatch.setenv("COWORK_PRIVATE_PROJECT_DIRS", "true")
    get_app_settings.cache_clear()
    assert get_app_settings().protect_desktop_project_dirs
    anton = seeded_artifact.parents[1]
    mode = stat.S_IMODE(anton.stat().st_mode)
    anton.chmod(0o755)
    yield anton
    for name in private_project._TREE_MARKERS:
        (anton / name).unlink(missing_ok=True)
    anton.chmod(mode)
    get_app_settings.cache_clear()


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes reopen .anton for the check")
@pytest.mark.parametrize(("method", "path", "body"), ROUTES)
async def test_every_artifact_route_checks_and_walks_an_older_desktop_anton_off_the_loop(
    older_desktop_anton, monkeypatch, granted_product_permissions, method, path, body
):
    """On the desktop the route's check of the project's .anton, and the
    walk below it that the check runs, never run on the event loop, as
    _check_tree_once promises. The walk is wrapped where the check calls it
    each time, its marker shortcut included, so a check moved onto the loop
    fails here whatever the tree's size or the runner's load."""
    loop_thread = threading.get_ident()
    checked_on: list[int] = []
    real_walk = private_project._check_tree_once

    def walk(anton, **kwargs):
        checked_on.append(threading.get_ident())
        return real_walk(anton, **kwargs)

    monkeypatch.setattr(private_project, "_check_tree_once", walk)
    transport = httpx.ASGITransport(app=create_app(), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        await client.request(method, path, json=body)

    assert checked_on, "the route never checked the project's .anton"
    assert loop_thread not in checked_on
    # The first check closed .anton again, so its walk ran in full.
    assert stat.S_IMODE(older_desktop_anton.stat().st_mode) == 0o700
    assert (older_desktop_anton / private_project.PRIVATE_TREE_MARKER).is_file()


class _DraftRequest(NamedTuple):
    """A request for a draft's index.html, and the app that serves it."""

    app: ASGIApp
    base_url: str
    path: str
    headers: dict[str, str]


@pytest.fixture(params=["drafts", "draft_host"])
def owners_draft(request, session, tmp_path, cleanup_tmp_projects, granted_product_permissions, monkeypatch):
    """USER_A's draft, whose index.html reads "brief", as USER_A asks for it:
    through the authenticated /drafts route, or through the draft host with a
    link issued to them."""
    configure_draft_env(monkeypatch)
    row, folder = tenancy._project_with_artifact(
        session, tmp_path, name="mine", org_id=tenancy.ORG_A, slug="dash"
    )
    (folder / "index.html").write_text("<!doctype html><p>brief</p>")
    artifact_id, _metadata = ensure_full_id(folder)
    if request.param == "drafts":
        yield _DraftRequest(
            create_app(),
            "http://test",
            f"/api/v1/artifacts/drafts/{row.id}/{artifact_id}/index.html",
            tenancy._IDENTITY,
        )
    else:
        token = draft_token(sub=tenancy.USER_A, org=tenancy.ORG_A, proj=str(row.id), art=artifact_id)
        yield _DraftRequest(draft_app.create_draft_app(), f"https://{DRAFT_HOST}", f"/_t/{token}/index.html", FETCH)
    get_app_settings.cache_clear()


@pytest.mark.parametrize("step", ["open", "preview"])
async def test_a_draft_leaves_the_loop_and_liveness_free_while_its_file_is_slow(owners_draft, monkeypatch, step):
    """Once its lookup lets the caller in, the private draft and the draft
    host open the file and build the preview from it, in the lookup's file
    store call. Each step is made slow here, and the loop keeps ticking."""
    module, name = (
        (artifact_files, "open_pinned_draft_file") if step == "open"
        else (artifact_workspace, "_preview_html_from_fd")
    )
    real = getattr(module, name)

    def slow(*args, **kwargs):
        time.sleep(SLOW_SECONDS)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, slow)
    loop = asyncio.get_running_loop()
    ticks = [0]
    api = httpx.ASGITransport(app=create_app(), raise_app_exceptions=False)
    drafts = httpx.ASGITransport(app=owners_draft.app, raise_app_exceptions=False)
    async with (
        httpx.AsyncClient(transport=api, base_url="http://testserver") as client,
        httpx.AsyncClient(transport=drafts, base_url=owners_draft.base_url) as draft_client,
    ):
        beat = asyncio.create_task(_heartbeat(ticks))
        started = loop.time()
        draft = asyncio.create_task(draft_client.get(owners_draft.path, headers=owners_draft.headers))
        try:
            latencies = await _live_latencies(client, loop, draft.done)
            response = await draft
        finally:
            beat.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await beat
        elapsed = loop.time() - started

    assert response.status_code == 200, response.text
    assert "brief" in response.text
    assert elapsed >= SLOW_SECONDS
    assert latencies, "the draft answered before liveness was asked"
    assert max(latencies) < LIVE_BUDGET_SECONDS, f"liveness waited {max(latencies):.2f}s"
    # A free loop ticks about 100 times a second here; a blocked one stops.
    assert ticks[0] >= 50 * elapsed * 0.5, f"{ticks[0]} heartbeat ticks in {elapsed:.1f}s"


async def test_a_draft_builds_its_preview_in_the_slot_it_opened_the_file_in(owners_draft, monkeypatch):
    """Every other file store slot fills while the draft opens its file, and
    the next one to free is promised to another caller. The draft still
    answers with its preview: it never waits for a second slot after the
    open, so it is not refused with 503 once its file is open."""
    real = artifact_files.open_pinned_draft_file
    opening = threading.Event()
    filled = threading.Event()

    def open_while_the_store_fills(*args, **kwargs):
        opening.set()
        filled.wait(timeout=10)
        return real(*args, **kwargs)

    monkeypatch.setattr(artifact_files, "open_pinned_draft_file", open_while_the_store_fills)
    monkeypatch.setattr(db_session.settings.database, "pool_timeout", 1)
    slots = units._efs_slots()
    holders = [object() for _ in range(db_session.settings.storage.efs_slots)]
    next_free: asyncio.Task | None = None
    transport = httpx.ASGITransport(app=owners_draft.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url=owners_draft.base_url) as client:
        draft = asyncio.create_task(client.get(owners_draft.path, headers=owners_draft.headers))
        try:
            assert await asyncio.to_thread(opening.wait, 5), "the draft never opened its file"
            # Every slot but the draft's, then a wait for the draft's.
            for holder in holders[:-1]:
                await slots.acquire_on_behalf_of(holder)
            next_free = asyncio.create_task(slots.acquire_on_behalf_of(holders[-1]))
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 5
            while slots.statistics().tasks_waiting == 0:
                assert loop.time() < deadline, "the draft held no file store slot while it opened"
                await asyncio.sleep(0.01)
            filled.set()
            response = await asyncio.wait_for(draft, timeout=5)
        finally:
            filled.set()
            if next_free is not None:
                await asyncio.gather(next_free, return_exceptions=True)
            for holder in holders:
                if holder in slots.statistics().borrowers:
                    slots.release_on_behalf_of(holder)
            await asyncio.gather(draft, return_exceptions=True)

    assert response.status_code == 200, response.text
    assert "brief" in response.text


def _stick_lookups(monkeypatch, *, sticks=lambda _request: True):
    """Make each artifact root lookup whose request ``sticks`` picks block
    until the returned event is set, as a call on a hard NFS mount does while
    the file server doesn't answer. Other lookups run. Returns the counts of
    lookups blocked now and at most, and the event. Also cuts POOL_TIMEOUT to
    1 s."""
    real = artifact_identity.opened_artifact_root
    released = threading.Event()
    state = {"blocked": 0, "most": 0}
    lock = threading.Lock()

    @contextlib.contextmanager
    def stuck(source):
        if not sticks(_request.get(None)):
            with real(source) as root:
                yield root
            return
        with lock:
            state["blocked"] += 1
            state["most"] = max(state["most"], state["blocked"])
        try:
            released.wait(timeout=60)
        finally:
            with lock:
                state["blocked"] -= 1
        raise FileNotFoundError("released")

    monkeypatch.setattr(artifact_identity, "opened_artifact_root", stuck)
    monkeypatch.setattr(db_session.settings.database, "pool_timeout", 1)
    return state, released


async def _plan_once(monkeypatch, project_ref: str, *scopes: TenantScope) -> None:
    """Build each caller's roots plan for ``project_ref`` once, before a
    burst, and answer every lookup's database half from it. The burst's
    database work then stays the same whatever rows other tests left in the
    session database, so under the 1 s POOL_TIMEOUT its requests reach the
    file store, and only the file store's slots refuse them."""
    plans = {
        scope.user_id: await units.run_db(
            partial(artifact_scope._plan_for_project_ref, project_ref=project_ref), scope=scope
        )
        for scope in scopes
    }

    def planned(session, **_ref):
        return plans[session.scope.user_id]

    monkeypatch.setattr(artifact_scope, "_plan_for_project_ref", planned)


@pytest.fixture
def stuck_lookup(monkeypatch, seeded_artifact):
    """Every artifact root lookup blocks until the test releases it."""
    state, released = _stick_lookups(monkeypatch)
    yield state, released
    released.set()


async def _until_blocked(state: dict[str, int], count: int) -> None:
    """Wait until ``count`` lookups are stuck on the file store."""
    for _ in range(500):
        if state["blocked"] >= count:
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"review {count} never reached its lookup: {state['blocked']} stuck")


async def test_a_stuck_file_store_refuses_artifact_reviews_and_nothing_else(stuck_lookup, monkeypatch, caplog):
    state, released = stuck_lookup
    await _plan_once(monkeypatch, "local", LOCAL_SCOPE)
    loop = asyncio.get_running_loop()
    slots = db_session.settings.storage.efs_slots
    extra = 4
    transport = httpx.ASGITransport(app=_marked(create_app()), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        reviews: list[asyncio.Task[httpx.Response]] = []
        refused: list[tuple[httpx.Response, float]] = []
        try:
            # Fill the slots one review at a time. Each review's lookup runs a
            # database unit first, and SQLite gives the app one unit slot, so
            # a burst of every review at once queues those units, and a loaded
            # runner refuses the last ones at POOL_TIMEOUT before they reach
            # the file store.
            for _ in range(slots):
                reviews.append(asyncio.create_task(client.get(REVIEW)))
                await _until_blocked(state, len(reviews))
            started = loop.time()
            reviews += [asyncio.create_task(client.get(REVIEW)) for _ in range(extra)]
            while len(refused) < extra and loop.time() - started < 5:
                for task in [t for t in reviews if t.done()]:
                    reviews.remove(task)
                    refused.append((task.result(), loop.time() - started))
                await asyncio.sleep(0.05)

            live_started = loop.time()
            live = await client.get(LIVE)
            live_seconds = loop.time() - live_started
            projects_started = loop.time()
            projects = await client.get("/api/v1/projects/")
            projects_seconds = loop.time() - projects_started
            blocked_now = state["blocked"]
        finally:
            released.set()
            await asyncio.gather(*reviews)

    assert len(refused) == extra
    for response, seconds in refused:
        assert response.status_code == 503, response.text
        assert response.json()["code"] == "server_busy"
        assert response.headers["retry-after"] == "1"
        assert seconds <= 1 + 1
    # The file store's slots refused them, not the database: both answer the
    # same 503, and only the log tells them apart.
    file_store_refusals = [r for r in caplog.records if getattr(r, "event", None) == "filesystem_busy"]
    assert len(file_store_refusals) == extra
    assert not [r for r in caplog.records if "no database connection freed" in r.getMessage()]
    assert live.status_code == 200 and live_seconds < LIVE_BUDGET_SECONDS
    assert projects.status_code == 200 and projects_seconds < LIVE_BUDGET_SECONDS
    assert blocked_now == slots
    assert state["most"] == slots


async def test_a_lookup_waiting_on_the_file_store_holds_no_pooled_connection(stuck_lookup):
    state, released = stuck_lookup
    engine = db_session.get_engine(db_session.settings.database.uri)
    transport = httpx.ASGITransport(app=_marked(create_app()), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        review = asyncio.create_task(client.get(REVIEW))
        try:
            for _ in range(100):
                if state["blocked"]:
                    break
                await asyncio.sleep(0.02)
            assert state["blocked"] == 1, "the review never reached its lookup"
            checked_out = engine.pool.checkedout()
        finally:
            released.set()
            await review

    assert checked_out == 0


ORG = "5c0a1e5e-0000-4000-8000-000000000001"
FIRST_MEMBER = "5c0a1e5e-0000-4000-8000-0000000000a1"
SECOND_MEMBER = "5c0a1e5e-0000-4000-8000-0000000000b2"


def _as(user_id: str) -> dict[str, str]:
    """What the gateway injects on an org-mode request from ``user_id``."""
    return {"X-User-Id": user_id, "X-Organization-Id": ORG}


@pytest.fixture
def org_project_review(org_deployment, cleanup_tmp_projects, tmp_path):
    """An artifact in the shared base of one of ORG's projects, which every
    member may review. Returns the review route's path."""
    project_id = uuid4()
    project = tmp_path / "shared"
    folder = project / ".anton" / "artifacts" / "brief"
    folder.mkdir(parents=True)
    (folder / "metadata.json").write_text(
        json.dumps({"id": ARTIFACT_ID, "type": "html-app", "title": "Brief", "primary": "index.html"})
    )
    (folder / "index.html").write_text("<!doctype html><p>brief</p>")
    with Session(db_session.get_engine(get_app_settings().database.uri)) as session:
        session.add(Project(id=project_id, name="shared", path=str(project), org_id=ORG))
        session.commit()
    artifact_identity._clear_identity_indexes()
    yield f"/api/v1/artifacts/workspace/{project_id}/{ARTIFACT_ID}/review"
    artifact_identity._clear_identity_indexes()


@pytest.fixture
def first_members_lookups_stuck(monkeypatch, org_project_review):
    """FIRST_MEMBER's artifact root lookups block until the test releases
    them; SECOND_MEMBER's run."""
    state, released = _stick_lookups(
        monkeypatch, sticks=lambda request: request is not None and request["user"] == FIRST_MEMBER
    )
    yield state, released
    released.set()


async def test_a_second_member_gets_a_slot_while_the_first_holds_their_share(
    org_project_review, first_members_lookups_stuck, granted_product_permissions, monkeypatch,
):
    """Two members of one organization. The first fires as many reviews as
    there are file store slots, and every one sticks on the file store: the
    first member holds their share, the rest of their reviews are refused,
    and the second member's review still gets a slot and answers."""
    state, released = first_members_lookups_stuck
    project_ref = org_project_review.removeprefix("/api/v1/artifacts/workspace/").split("/")[0]
    await _plan_once(
        monkeypatch,
        project_ref,
        *(TenantScope(org_mode=True, org_id=ORG, user_id=user) for user in (FIRST_MEMBER, SECOND_MEMBER)),
    )
    loop = asyncio.get_running_loop()
    held = db_session.settings.storage.efs_share
    transport = httpx.ASGITransport(app=_marked(create_app()), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        firsts = [
            asyncio.create_task(client.get(org_project_review, headers=_as(FIRST_MEMBER)))
            for _ in range(db_session.settings.storage.efs_slots)
        ]
        refused: list[httpx.Response] = []
        try:
            started = loop.time()
            while len(refused) < db_session.settings.storage.efs_slots - held and loop.time() - started < 5:
                for task in [t for t in firsts if t.done()]:
                    firsts.remove(task)
                    refused.append(task.result())
                await asyncio.sleep(0.05)
            blocked_before = state["blocked"]
            second = await client.get(org_project_review, headers=_as(SECOND_MEMBER))
            blocked_after = state["blocked"]
        finally:
            released.set()
            await asyncio.gather(*firsts)

    assert second.status_code == 200, second.text
    assert blocked_before == blocked_after == held
    assert len(refused) == db_session.settings.storage.efs_slots - held
    for response in refused:
        assert response.status_code == 503, response.text
        assert response.json()["code"] == "server_busy"


class _FileCalls:
    """Counts filesystem calls under one directory, the ones a lookup makes."""

    NAMES = ("stat", "lstat", "fstat", "open", "scandir", "listdir")

    def __init__(self, monkeypatch, root: Path):
        self.count = 0
        self.counting = False
        root_text = str(root)
        for name in self.NAMES:
            real = getattr(os, name)

            def counted(path, *args, _real=real, **kwargs):
                # A call on a descriptor, or on a name relative to one
                # (dir_fd), is the identity index's own pinned walk.
                if self.counting and (
                    isinstance(path, int)
                    or kwargs.get("dir_fd") is not None
                    or (isinstance(path, (str, os.PathLike)) and os.fspath(path).startswith(root_text))
                ):
                    self.count += 1
                return _real(path, *args, **kwargs)

            monkeypatch.setattr(os, name, counted)


@pytest.mark.parametrize("roots", ["owner_filtered", "every_one_owned", "unfiltered"])
def test_a_warm_lookup_skips_conversation_folders_that_hold_no_artifacts(tmp_path, monkeypatch, roots):
    """Org mode, a project with 100 conversation folders and no legacy
    artifacts: the folders are not roots, so a lookup doesn't index each one.

    The saving shows where every folder would be searched: a lookup's scan,
    which reads every root, or a caller who owns every conversation. There an
    empty folder counted as a root costs about 1,039 calls. The caller's own
    roots (`readable_sources`) skip another member's folders by name before
    any stat, so a read of them is the same with or without the saving."""
    monkeypatch.setattr(artifact_roots, "_org_mode", lambda: True)
    project = tmp_path / "project"
    folder = project / ".anton" / "artifacts" / "brief"
    folder.mkdir(parents=True)
    (folder / "metadata.json").write_text(json.dumps({"id": ARTIFACT_ID, "type": "document"}))
    conversation_ids = [uuid4() for _ in range(100)]
    for conversation_id in conversation_ids:
        (project / "conversations" / str(conversation_id)).mkdir(parents=True)
    row = artifact_roots.ProjectRow(id=UUID(int=1), name="project", path=str(project), external=False)
    owned = frozenset(conversation_ids) if roots == "every_one_owned" else frozenset()
    plan = artifact_roots.RootsPlan(projects=(row,), owner_filter=True, owned=owned)
    artifact_identity._clear_identity_indexes()

    def lookup():
        found = artifact_roots.discover_roots(plan, own_only=roots != "unfiltered")
        assert [root for root in found.roots if root.legacy] == []
        sources = found.unfiltered() if roots == "unfiltered" else found.sources()
        return artifact_identity.resolve_artifact_folder(sources, ARTIFACT_ID)

    lookup()  # cold: builds the index
    calls = _FileCalls(monkeypatch, tmp_path)
    calls.counting = True
    _source, resolved, _metadata = lookup()
    calls.counting = False

    assert resolved.name == "brief"
    assert calls.count <= 300, f"{calls.count} filesystem calls for one warm lookup"


async def test_the_artifacts_list_finds_each_cards_export_source_on_a_file_store_thread(
    seeded_artifact, monkeypatch,
):
    """A card's export source lstats its primary file where export is on. The
    list finds it in its file store call, so the database unit after it reads
    no artifact folder and holds no pooled connection while a stat waits."""
    from cowork.services import artifact_export
    from cowork.services.projects import GENERAL_PROJECT_ID

    monkeypatch.setattr(artifact_export, "ORG_EXPORT_ENABLED", True)
    real = artifact_export._is_single_named_file
    on_file_store_thread: list[bool] = []

    def spy(path):
        on_file_store_thread.append(units.on_efs_thread())
        return real(path)

    monkeypatch.setattr(artifact_export, "_is_single_named_file", spy)
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.get("/api/v1/artifacts/", params={"project_id": str(GENERAL_PROJECT_ID)})

    assert response.status_code == 200, response.text
    assert [card["slug"] for card in response.json()] == ["brief"]
    assert on_file_store_thread == [True]


@pytest.mark.parametrize(
    ("method", "path", "body", "step"),
    [
        ("POST", f"{WORKSPACE}/export", {"format": "html"}, "export_primary_file"),
        ("DELETE", f"/api/v1/artifacts/{ARTIFACT_ID}", None, "_delete_artifact_from_source"),
    ],
    ids=["export", "delete"],
)
async def test_a_busy_file_store_answers_503_not_a_failed_operation(
    seeded_artifact, granted_product_permissions, monkeypatch, method, path, body, step,
):
    """Both routes turn an unexpected error into a 500. A busy file store is
    not one: the client should wait Retry-After and try again."""
    from cowork.api.v1.endpoints import artifact_workspace, artifacts
    from cowork.services.projects import GENERAL_PROJECT_ID

    def busy(*_args, **_kwargs):
        raise units.FilesystemBusy("no shared file store slot freed within POOL_TIMEOUT")

    module = artifact_workspace if step == "export_primary_file" else artifacts
    monkeypatch.setattr(module, step, busy)
    params = {"project_id": str(GENERAL_PROJECT_ID)} if method == "DELETE" else None
    transport = httpx.ASGITransport(app=create_app(), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.request(method, path, json=body, params=params)

    assert response.status_code == 503, response.text
    assert response.json()["code"] == "server_busy"
    assert "retry-after" in response.headers


async def test_taking_the_live_publish_lock_waits_out_a_busy_file_store(monkeypatch, tmp_path):
    from cowork.api.v1.endpoints import artifact_workspace
    from cowork.db.scoped import LOCAL_SCOPE

    answers = iter([units.FilesystemBusy("busy"), True])

    async def run_efs(fn, *, scope, deadline=True):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(artifact_workspace, "run_efs", run_efs)

    assert await artifact_workspace._acquire_live_publish_lock(tmp_path / "report", LOCAL_SCOPE) is True


# ─── one file store wait per read ──────────────────────────────────────────
#
# Each run_efs call waits for a file store slot and can refuse the request
# with 503 when none frees in time, so a route that waited again after its
# lookup could be refused with the lookup's work done. A route whose
# authorization ends with the review reads in the lookup's own call for the
# owner, and in one more, after the sharing check, for anyone else. An
# owner-only route checks ownership in a database unit after the lookup, so
# it reads in one more call, and only once that check has passed.

# The project row, the owned conversations and the location row, then the
# lookup.
LOOKUP = ["run_db", "run_efs"]
# A lookup whose location row does not answer it: the scan, then the unit that
# records what the scan found, whose refusal is only logged.
SCANNED_LOOKUP = [*LOOKUP, "record"]
# The lookup, the owner check, then the route's one read.
OWNER_READ = [*LOOKUP, "run_db", "run_efs"]
# The lookup, the check that the artifact's sharing includes the caller, then
# the read.
REVIEWER_READ = [*LOOKUP, "run_db", "run_efs"]


def _own_slug() -> str:
    """A slug no other test's folder has. An artifact with no id in its
    metadata takes one from its slug, so a shared slug gives every test's
    artifact one id, whose location row another module's test may leave
    naming its own project."""
    return f"dash-{uuid4().hex[:8]}"


@pytest.fixture
async def owned(session, tmp_path, org_deployment, cleanup_tmp_projects, granted_product_permissions, monkeypatch):
    """USER_A's artifact in an ORG_A project, opened for same-org review.
    Returns (project_id, artifact_id)."""
    row, _folder, card = await tenancy._grant_draft_review(session, tmp_path, monkeypatch, slug=_own_slug())
    with Session(db_session.get_engine(get_app_settings().database.uri)) as raw:
        location = raw.exec(
            select(ArtifactLocation).where(
                ArtifactLocation.org_id == tenancy.ORG_A, ArtifactLocation.artifact_id == card["id"]
            )
        ).first()
    # Opening the review looked the artifact up, which recorded its row here.
    assert location is not None and location.project_id == row.id, "the artifact's location row names another project"
    return str(row.id), card["id"]


def _caller(user_id: str = tenancy.USER_A) -> TenantScope:
    """The tenant scope a request of ``user_id`` of ORG_A carries."""
    return TenantScope(org_mode=True, org_id=tenancy.ORG_A, user_id=user_id)


def _access_reads(monkeypatch) -> list[Path]:
    """Record each read of an artifact's access state, by folder."""
    from cowork.services import artifacts

    reads: list[Path] = []
    real = artifacts.published_access_view

    def published_access_view(folder, primary, **kwargs):
        reads.append(folder)
        return real(folder, primary, **kwargs)

    monkeypatch.setattr(artifacts, "published_access_view", published_access_view)
    return reads


def _on_efs_threads(monkeypatch, module, name: str) -> list[bool]:
    """Record, for each call of ``module.name``, whether it ran in a file
    store call (run_efs) rather than on the event loop."""
    calls: list[bool] = []
    real = getattr(module, name)

    def spy(*args, **kwargs):
        calls.append(units.on_efs_thread())
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, spy)
    return calls


@pytest.mark.parametrize(("user_id", "role"), [(tenancy.USER_A, "owner"), (tenancy.USER_A2, "commenter")])
async def test_a_review_entry_reads_its_revision_in_the_lookups_file_store_call(
    owned, monkeypatch, user_id, role,
):
    project_id, artifact_id = owned
    reads = _on_efs_threads(monkeypatch, artifact_workspace, "current_source")
    hops = _count_hops(monkeypatch, artifact_scope, artifact_workspace)

    entry = await artifact_workspace.artifact_review_entry(project_id, artifact_id, _caller(user_id))

    assert entry["capabilities"]["role"] == role
    assert entry["currentRevision"]["artifactId"] == artifact_id
    assert reads == [True]
    # Then the capabilities, and whether the artifact's rule lets a reviewer comment.
    assert hops == ([*LOOKUP, "run_db"] if role == "owner" else [*REVIEWER_READ, "run_db", "run_db"])
    assert entry["capabilities"]["canComment"] is True


@pytest.mark.parametrize("error", [FileNotFoundError, OSError, ValueError, TimeoutError])
async def test_a_review_entry_with_no_readable_source_still_answers_without_a_revision(
    owned, monkeypatch, error,
):
    project_id, artifact_id = owned

    def unreadable(*_args):
        raise error("binary or oversized")

    monkeypatch.setattr(artifact_workspace, "current_source", unreadable)
    hops = _count_hops(monkeypatch, artifact_scope, artifact_workspace)

    entry = await artifact_workspace.artifact_review_entry(project_id, artifact_id, _caller(tenancy.USER_A2))

    assert entry["currentRevision"] is None
    assert entry["capabilities"]["role"] == "commenter"
    assert hops == [*REVIEWER_READ, "run_db", "run_db"]


async def test_a_draft_link_names_its_file_in_the_lookups_file_store_call(
    session, tmp_path, cleanup_tmp_projects, granted_product_permissions, monkeypatch,
):
    configure_draft_env(monkeypatch)
    row, folder = tenancy._project_with_artifact(
        session, tmp_path, name="mine", org_id=tenancy.ORG_A, slug="dash"
    )
    artifact_id, _metadata = ensure_full_id(folder)
    names = _on_efs_threads(monkeypatch, artifact_workspace, "_draft_link_file_parts")
    hops = _count_hops(monkeypatch, artifact_scope, artifact_workspace)

    try:
        response = await artifact_workspace.create_draft_link(str(row.id), artifact_id, _caller())
    finally:
        get_app_settings.cache_clear()

    assert response.status_code == 200, response.body
    assert json.loads(response.body)["url"].endswith("/index.html")
    assert names == [True]
    # No row yet says who owns it, so the check runs before the read.
    assert hops == [*SCANNED_LOOKUP, "run_db", "run_efs"]


class _PinnedOpen(NamedTuple):
    """One pinned open of a draft file, as its spy saw it."""

    parts: tuple[str, ...]
    on_efs_thread: bool


def _pinned_opens(monkeypatch) -> list[_PinnedOpen]:
    """Record each pinned open of a draft file, by its path parts, and
    whether it ran in a file store call."""
    opens: list[_PinnedOpen] = []
    real = artifact_files.open_pinned_draft_file

    def open_pinned_draft_file(source, folder, parts):
        opens.append(_PinnedOpen(tuple(parts), units.on_efs_thread()))
        return real(source, folder, parts)

    monkeypatch.setattr(artifact_files, "open_pinned_draft_file", open_pinned_draft_file)
    return opens


async def _preview(route: str, project_id: str, artifact_id: str, caller):
    """The draft's index.html as ``caller`` asks for it: through the
    authenticated /drafts route, or through the draft host with a link
    issued to the same person."""
    if route == "drafts":
        return await artifact_workspace.serve_private_draft(
            project_id, artifact_id, "index.html", SimpleNamespace(query_params={}), caller
        )
    grant = draft_app._DraftGrant(
        user_id=str(caller.user_id),
        org_id=str(caller.org_id),
        project_ref=project_id,
        artifact_id=artifact_id,
    )
    request = SimpleNamespace(path_params={"rel_path": "index.html", "token": draft_token()}, query_params={}, headers={})
    return await draft_app._draft_response(request, grant)


@pytest.mark.parametrize("route", ["drafts", "draft_host"])
@pytest.mark.parametrize("user_id", [tenancy.USER_A, tenancy.USER_A2], ids=["owner", "reviewer"])
async def test_a_draft_file_is_opened_in_the_lookups_file_store_call(owned, monkeypatch, route, user_id):
    """Every asset of a preview is a request of its own, so the path checks
    and the open run in the lookup's file store call: one wait for a slot.
    A reviewer's file is opened only once they are known to see the artifact."""
    project_id, artifact_id = owned
    opens = _pinned_opens(monkeypatch)
    hops = _count_hops(monkeypatch, artifact_scope, artifact_workspace)

    response = await _preview(route, project_id, artifact_id, _caller(user_id))

    assert response.status_code == 200
    assert opens == [_PinnedOpen(("index.html",), True)]
    assert hops == (LOOKUP if user_id == tenancy.USER_A else REVIEWER_READ)


@pytest.mark.parametrize("route", ["drafts", "draft_host"])
async def test_a_draft_file_is_never_opened_for_a_caller_the_lookup_refuses(
    session, tmp_path, org_deployment, cleanup_tmp_projects, granted_product_permissions, monkeypatch, route,
):
    row, folder = tenancy._project_with_artifact(
        session, tmp_path, name="mine", org_id=tenancy.ORG_A, slug="dash"
    )
    artifact_id, _metadata = ensure_full_id(folder)
    opens = _pinned_opens(monkeypatch)
    hops = _count_hops(monkeypatch, artifact_scope, artifact_workspace)

    # A co-member, and the owner never opened the draft for review.
    with pytest.raises(HTTPException) as refused:
        await _preview(route, str(row.id), artifact_id, _caller(tenancy.USER_A2))

    assert refused.value.status_code == 404
    assert opens == []
    assert hops == SCANNED_LOOKUP


async def _edit(project_id: str, artifact_id: str, caller):
    """The owner's save of a new source, ready to call."""
    current = await artifact_workspace.artifact_source(project_id, artifact_id, caller, path=None)
    return partial(
        artifact_workspace.update_artifact_source,
        project_id,
        artifact_id,
        artifact_workspace._SourceUpdateBody(
            content="<html><h1>Edited</h1></html>",
            expectedRevisionId=current["revision"]["id"],
            path="index.html",
        ),
        caller,
    )


async def _restore_the_first_revision(project_id: str, artifact_id: str, caller):
    """After one edit, the owner's restore of the source before it, ready to call."""
    await (await _edit(project_id, artifact_id, caller))()
    revisions = (await artifact_workspace.artifact_revisions(project_id, artifact_id, caller, path=None))[
        "revisions"
    ]
    first, head = revisions[-1], revisions[0]
    return partial(
        artifact_workspace.restore_artifact_revision,
        project_id,
        artifact_id,
        first["id"],
        artifact_workspace._RestoreBody(expectedRevisionId=head["id"]),
        caller,
    )


@pytest.mark.parametrize("route", ["workspace", "save", "access", "comments_access", "restore"])
async def test_an_owner_route_reads_once_after_its_owner_check(owned, monkeypatch, route):
    project_id, artifact_id = owned
    synced: list[Path] = []

    async def sync_live_artifact(_scope, folder, *, project_id=None):
        synced.append(folder)

    # A save that changed the source republishes a live artifact afterwards:
    # its own operation, with the publish lock's waits, not the route's read.
    monkeypatch.setattr(artifact_workspace, "_sync_live_artifact", sync_live_artifact)
    caller = _caller()
    if route == "save":
        call = await _edit(project_id, artifact_id, caller)
    elif route == "restore":
        call = await _restore_the_first_revision(project_id, artifact_id, caller)
    else:
        call = {
            "workspace": partial(artifact_workspace.artifact_source, project_id, artifact_id, caller, path=None),
            "access": partial(artifact_workspace.artifact_access, project_id, artifact_id, caller),
            "comments_access": partial(
                artifact_workspace.enable_artifact_comments, project_id, artifact_id, caller
            ),
        }[route]
    synced.clear()
    access_reads = _access_reads(monkeypatch)
    hops = _count_hops(monkeypatch, artifact_scope, artifact_workspace)

    await call()

    assert hops == OWNER_READ
    assert len(synced) == (1 if route in ("save", "restore") else 0)
    assert len(access_reads) == (1 if route == "access" else 0)


@pytest.mark.parametrize(("granted", "status_code"), [(True, 403), (False, 404)], ids=["reviewer", "no_grant"])
async def test_a_non_owner_is_refused_access_before_any_read(
    session, tmp_path, org_deployment, cleanup_tmp_projects, granted_product_permissions, monkeypatch,
    granted, status_code,
):
    if granted:
        row, _folder, card = await tenancy._grant_draft_review(session, tmp_path, monkeypatch, slug=_own_slug())
        artifact_id = card["id"]
    else:
        row, folder = tenancy._project_with_artifact(
            session, tmp_path, name="mine", org_id=tenancy.ORG_A, slug=_own_slug()
        )
        artifact_id, _metadata = ensure_full_id(folder)
    access_reads = _access_reads(monkeypatch)
    hops = _count_hops(monkeypatch, artifact_scope, artifact_workspace)

    with pytest.raises(HTTPException) as refused:
        await artifact_workspace.artifact_access(str(row.id), artifact_id, _caller(tenancy.USER_A2))

    assert refused.value.status_code == status_code
    # A reviewer's lookup opens the row's folder, their sharing check passes and the owner check refuses;
    # with no grant, the lookup scans, records its folder and refuses. Either
    # way the access state is never read.
    assert access_reads == []
    assert hops == ([*LOOKUP, "run_db", "run_db"] if granted else SCANNED_LOOKUP)


# In org tenancy, where COWORK_HOME is the shared file store: with every file
# store call stuck, the requests that need the store are refused, and the
# projects list, a database route, still answers.


class _StuckFileStore:
    """Every call that names a path under COWORK_HOME, made on a worker
    thread, blocks until ``release``, as calls on a hard NFS mount do while
    the file server doesn't answer. Counts the calls blocked now and at most.
    A call on a descriptor alone goes through: its open already stuck."""

    def __init__(self) -> None:
        self.blocked = 0
        self.most = 0
        self._released = threading.Event()
        self._lock = threading.Lock()

    def release(self) -> None:
        self._released.set()

    @staticmethod
    def _names_the_store(*, parameters, args, kwargs) -> bool:
        if any(kwargs.get(name) is not None for name in blocking_guard._DIR_FD_KEYWORDS):
            return True
        for position, name in enumerate(parameters):
            if name is None:
                continue
            target = args[position] if position < len(args) else kwargs.get(name)
            if target is not None and not isinstance(target, int) and blocking_guard._names_the_file_store(target):
                return True
        return False

    def wrap(self, *, real, parameters):
        def call(*args, **kwargs):
            if threading.current_thread() is not threading.main_thread() and self._names_the_store(
                parameters=parameters, args=args, kwargs=kwargs
            ):
                with self._lock:
                    self.blocked += 1
                    self.most = max(self.most, self.blocked)
                try:
                    self._released.wait(timeout=60)
                finally:
                    with self._lock:
                        self.blocked -= 1
            return real(*args, **kwargs)

        return call


@contextlib.contextmanager
def _every_file_store_call_stuck(monkeypatch) -> Iterator[_StuckFileStore]:
    """_StuckFileStore over every os call the blocking guard wraps, and open.
    Code that asks os which calls take a descriptor or a dir_fd, as shutil
    does, gets the same answer for each wrapper as for the call it wraps."""
    stuck = _StuckFileStore()
    blocking_guard._home_prefixes()  # resolved now, before its own stat could stick
    added: list[tuple[set, object]] = []
    targets = [(os, name, parameters) for name, parameters in blocking_guard._PATH_PARAMETERS.items() if hasattr(os, name)]
    targets += [(io, "open", blocking_guard._OPEN_PARAMETERS), (builtins, "open", blocking_guard._OPEN_PARAMETERS)]
    for owner, name, parameters in targets:
        real = getattr(owner, name)
        wrapper = stuck.wrap(real=real, parameters=parameters)
        monkeypatch.setattr(owner, name, wrapper)
        for supported in blocking_guard._SUPPORTS:
            if real in supported:
                supported.add(wrapper)
                added.append((supported, wrapper))
    try:
        yield stuck
    finally:
        stuck.release()
        for supported, wrapper in added:
            supported.discard(wrapper)


async def _until(*, condition, seconds: float) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + seconds
    while not condition() and loop.time() < deadline:
        await asyncio.sleep(0.02)


async def _answered_within(*, request, seconds: float) -> httpx.Response | None:
    """``request``'s response, or None when it took longer than ``seconds``.
    The request keeps running: a cancel would wait for a unit stuck on the
    file store, so the test releases the store before it awaits the rest."""
    task = asyncio.ensure_future(request)
    done, _pending = await asyncio.wait({task}, timeout=seconds)
    return task.result() if done else None


@pytest.fixture
def no_code_service():
    """Close the Code service an earlier test left running. Its expiry thread
    reads the file store every few seconds, outside the requests' slots, so a
    test that counts blocked threads would count that one too."""
    close_cached_coding_service()


async def test_with_every_file_store_call_stuck_the_projects_list_answers(
    org_project_review, granted_product_permissions, no_code_service, monkeypatch
):
    """Enough members' reviews to take every file store slot, each stuck in
    its lookup. Liveness and a member's projects list answer within budget,
    and no more threads block than the file store has slots: the list reads
    rows only once the organization's general project exists."""
    # Every review's database units share the pool before they reach the
    # store, so on a loaded runner 1 s refused most of them there and few
    # filled a slot. The reviews past the slots still wait this long, then 503.
    monkeypatch.setattr(db_session.settings.database, "pool_timeout", 10)
    storage = db_session.settings.storage
    members = [f"5c0a1e5e-0000-4000-8000-0000000001{n:02d}" for n in range(storage.efs_slots // storage.efs_share + 1)]
    transport = httpx.ASGITransport(app=create_app(), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        warm = await client.get("/api/v1/projects/", headers=_as(FIRST_MEMBER))
        assert warm.status_code == 200, warm.text
        with _every_file_store_call_stuck(monkeypatch) as stuck:
            reviews = [
                asyncio.create_task(client.get(org_project_review, headers=_as(member)))
                for member in members
                for _ in range(storage.efs_share)
            ]
            try:
                # Each review authenticates and reads its rows before it reaches the
                # stuck store, so a slow runner takes a while to fill every slot.
                await _until(condition=lambda: stuck.blocked >= storage.efs_slots, seconds=30)
                live = await _answered_within(request=client.get(LIVE), seconds=LIVE_BUDGET_SECONDS)
                listed = await _answered_within(
                    request=client.get("/api/v1/projects/", headers=_as(SECOND_MEMBER)), seconds=LIVE_BUDGET_SECONDS
                )
                most = stuck.most
            finally:
                stuck.release()
                await asyncio.gather(*reviews, return_exceptions=True)

    assert live is not None and live.status_code == 200
    assert listed is not None, "the projects list waited on the stuck file store"
    assert listed.status_code == 200, listed.text
    assert most == storage.efs_slots


async def test_lists_stuck_on_the_general_folder_leave_database_routes_answering(org_deployment, monkeypatch):
    """Four database unit slots, and the general project's folder check
    stuck. Five lists at once all answer, and database-only routes keep
    their slots: a list that checked the folder in its unit would hold a slot
    each until the mount answered, and the rest would be refused."""
    monkeypatch.setattr(db_session.settings.database, "pool_timeout", 1)
    headers = _as(FIRST_MEMBER)
    transport = httpx.ASGITransport(app=create_app(), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        warm = await client.get("/api/v1/projects/", headers=headers)
        assert warm.status_code == 200, warm.text
        slots = anyio.CapacityLimiter(4)
        monkeypatch.setattr(units, "_slots", lambda _engine: slots)
        released = threading.Event()
        for name in ("_in_scoped_root", "ensure_dir_exists"):
            real = getattr(ProjectService, name)

            def stuck(self, *args, _real=real, **kwargs):
                released.wait(timeout=60)
                return _real(self, *args, **kwargs)

            monkeypatch.setattr(ProjectService, name, stuck)
        lists = [asyncio.ensure_future(client.get("/api/v1/projects/", headers=headers)) for _ in range(5)]
        try:
            _done, slow = await asyncio.wait(lists, timeout=LIVE_BUDGET_SECONDS)
            search = await client.get("/api/v1/search", params={"q": "x"}, headers=headers)
            models = await client.get("/api/v1/settings/recommended-models", headers=headers)
        finally:
            released.set()
            await asyncio.gather(*lists, return_exceptions=True)

    assert not slow, f"{len(slow)} of 5 lists waited on the general project's folder"
    assert [task.result().status_code for task in lists] == [200] * 5
    assert search.status_code == 200, search.text
    assert models.status_code == 200, models.text


async def test_the_org_drafts_route_gives_the_shim_no_pdf_viewer_address(owned):
    """In org mode /drafts serves only the legacy srcdoc path, where no PDF
    embed is replaced."""
    project_id, artifact_id = owned
    response = await _preview("drafts", project_id, artifact_id, _caller(tenancy.USER_A))
    assert response.status_code == 200
    assert 'var PDF_ASSETS = "";' in response.body.decode()


async def test_the_org_drafts_route_serves_no_pdf_viewer_files(owned):
    project_id, artifact_id = owned
    with pytest.raises(HTTPException) as refused:
        await artifact_workspace.serve_private_draft(
            project_id, artifact_id, "_anton_pdf/viewer.mjs", SimpleNamespace(query_params={}), _caller(tenancy.USER_A)
        )
    assert refused.value.status_code == 404


async def test_a_frame_navigation_to_a_pdf_gets_its_bytes_on_the_org_drafts_route(owned, tmp_path):
    project_id, artifact_id = owned
    folder = next(p.parent for p in tmp_path.rglob("metadata.json") if "artifacts" in p.parts)
    (folder / "report.pdf").write_bytes(b"%PDF-1.4 org draft")
    response = await artifact_workspace.serve_private_draft(
        project_id, artifact_id, "report.pdf", SimpleNamespace(query_params={}), _caller(tenancy.USER_A),
        sec_fetch_dest="iframe",
    )
    assert response.headers["content-type"] == "application/pdf"
    assert "vary" not in response.headers
    assert "access-control-allow-origin" not in response.headers
    assert await served_body(response) == b"%PDF-1.4 org draft"
