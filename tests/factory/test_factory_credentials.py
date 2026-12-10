"""The desktop API and private socket resolve tokens in the same store."""

import asyncio
import hashlib
import json
import threading
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from cowork import app_secret
from cowork import capability_tokens as caps
from cowork.api.v1.endpoints import coding
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import events, token_routes
from cowork.factory.credentials import HOOKS_PATH, SocketCapabilityMiddleware
from cowork.factory.event_stream import append_event
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.token_routes import router
from cowork.factory.write_path import writer_lock
from cowork.server import create_app

SESSION = "hosted-build"
REGISTRATION = f"/api/v1/factory/sessions/{SESSION}/tokens"
TEST_HANDOFF = app_secret.LaunchHandoff(app_secret="a" * 64, auth_token="b" * 64, window_proof="c" * 64)
BEARER = {"Authorization": f"Bearer {TEST_HANDOFF.auth_token}"}
PURPOSES = ("hooks", "mcp", "telemetry", "inference")


def _hash(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def _hashes(session: str = SESSION) -> dict[str, str]:
    return {p: _hash(f"{session}-{p}") for p in PURPOSES}


def _launch(db_uri, *, session=SESSION, source="launcher", launch_mode="mindshub", harness="claude_code"):
    event = events.SessionLaunching(
        user_id="owner", project_id="project", session_id=session, work_item_id="work",
        harness=harness, source=source,
        data=events.SessionLaunchingData(name="Build", mode="manual", flow_agent="build", launch_mode=launch_mode),
    )
    return append_event(db_uri=db_uri, event=event).row.seq


def _client(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8769")


@pytest.fixture(autouse=True)
def empty_registry(monkeypatch):
    monkeypatch.setattr(caps, "_records", {})
    monkeypatch.setattr(caps, "_denied_hosted_inference", set())
    monkeypatch.setattr(caps, "_hosted_launches", {})


@pytest.fixture
def db_uri(factory_home, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setattr(app_secret, "_handoff", TEST_HANDOFF)
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    _launch(factory_home.db_uri)
    return factory_home.db_uri


def _socket_app(db_uri):
    app = FastAPI()
    app.add_middleware(SocketCapabilityMiddleware, db_uri=db_uri)

    @app.post(HOOKS_PATH)
    @app.post("/mcp")
    async def consumer(request: Request):
        row = request.state.capability
        return [row.session_id, row.scope.user_id, row.scope.work_item_id, row.scope.flow_agent, row.purpose]

    return app


async def test_registration_and_both_transports(db_uri, factory_home):
    tcp = create_app()
    async with _client(tcp) as main, _client(_socket_app(db_uri)) as unix:
        assert (await main.put(REGISTRATION, json=_hashes())).status_code == 401
        assert (await main.delete(REGISTRATION)).status_code == 401
        assert (await main.put(REGISTRATION, json=_hashes(), headers=BEARER)).status_code == 204

        hooks = {"X-Cowork-Hook-Token": f"{SESSION}-hooks"}
        response = await unix.post(HOOKS_PATH, headers=hooks)
        assert response.json() == [SESSION, "owner", "work", "build", "hooks"]
        mcp = await unix.post("/mcp", headers={"X-Cowork-MCP-Token": f"{SESSION}-mcp"})
        assert mcp.json()[-1] == "mcp"
        assert (await main.post(HOOKS_PATH, headers=hooks)).status_code == 404
        assert (await unix.post(HOOKS_PATH, headers=BEARER)).status_code == 401
        assert (await unix.put(REGISTRATION, json=_hashes(), headers=BEARER)).status_code == 404
        hooks_as_bearer = {"Authorization": f"Bearer {SESSION}-hooks"}
        assert (await main.get("/api/v1/factory/version", headers=hooks_as_bearer)).status_code == 401
        assert (await main.get("/api/v1/factory/version", headers=BEARER)).status_code == 200
        telemetry = {"Authorization": f"Bearer {SESSION}-telemetry"}
        response = await main.post("/api/v1/factory/otlp/v1/logs", headers=telemetry, json={"resourceLogs": []})
        assert (response.status_code, response.json()) == (200, {})
        transport = httpx.ASGITransport(app=tcp, client=("192.0.2.2", 42000))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8769") as remote:
            refused = await remote.post("/api/v1/factory/otlp/v1/logs", headers=telemetry)
            assert refused.status_code == 403

        inference_token = f"{SESSION}-inference"
        restored = caps.lookup(token=inference_token, db_uri=db_uri)
        assert restored and restored.session_id == SESSION and restored.purpose == "inference"
        # Saved-task Messages requires the per-tab token minted after an entitlement read.
        from_factory = await main.post("/api/v1/coding/anthropic/v1/messages", headers={"x-api-key": inference_token})
        assert from_factory.status_code == 401
        assert from_factory.json()["error"]["type"] == "authentication_error"
        inference = {"Authorization": f"Bearer {inference_token}"}
        assert (await main.get("/api/v1/coding/inference/models", headers=inference)).status_code == 401
        assert (await unix.post(HOOKS_PATH, headers={"X-Cowork-Hook-Token": "missing"})).status_code == 401
        refusal = await unix.post(HOOKS_PATH, headers={"X-Cowork-Hook-Token": f"{SESSION}-mcp"})
        assert refusal.status_code == 403
        assert refusal.headers["X-Cowork-Reason"] == "wrong_purpose"
        async with _client(_socket_app("other-store")) as other:
            assert (await other.post(HOOKS_PATH, headers=hooks)).status_code == 401

    [(session_id, data)] = factory_home.rows(
        sql="SELECT session_id, data FROM factory_events WHERE kind = 'security.denied'"
    )
    assert session_id == SESSION
    assert json.loads(data) == {"reason": "wrong_purpose", "route": HOOKS_PATH}
    for path in factory_home.home.rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            for digest in _hashes().values():
                assert digest.encode() not in content
                assert bytes.fromhex(digest) not in content


async def test_registration_uses_only_trusted_launch_in_this_store(db_uri):
    _launch(db_uri, session="from-hook", source="hook")
    _launch(db_uri, session="own-login", launch_mode="own_login")
    async with _client(create_app()) as main:
        for session in ("missing", "from-hook"):
            result = await main.put(f"/api/v1/factory/sessions/{session}/tokens", json=_hashes(), headers=BEARER)
            assert result.status_code == 404
        refused = await main.put("/api/v1/factory/sessions/own-login/tokens", json=_hashes(), headers=BEARER)
        assert refused.status_code == 403
        assert not caps._records
        for invalid in ({"hooks": "raw-value"}, {"raw-value": _hash("otherwise-valid")}, ["raw-value"]):
            response = await main.put(REGISTRATION, json=invalid, headers=BEARER)
            assert response.status_code == 422
            assert "raw-value" not in response.text
            assert _hash("otherwise-valid") not in response.text
        assert (await main.put(REGISTRATION, json=_hashes(), headers=BEARER)).status_code == 204
        _launch(db_uri, session="other")
        conflict = {"hooks": _hash("fresh"), "mcp": _hash(f"{SESSION}-mcp")}
        assert (await main.put("/api/v1/factory/sessions/other/tokens", json=conflict, headers=BEARER)).status_code == 409
        assert caps.lookup(token="fresh", db_uri=db_uri) is None


async def test_revocation_and_replacement(db_uri, monkeypatch):
    clock = SimpleNamespace(monotonic=lambda: 5.0)
    monkeypatch.setattr(caps, "time", clock)
    async with _client(create_app()) as main:
        assert (await main.put(REGISTRATION, json=_hashes(), headers=BEARER)).status_code == 204
        assert (await main.delete(REGISTRATION, headers=BEARER)).status_code == 204
        clock.monotonic = lambda: 14.9
        assert caps.lookup(token=f"{SESSION}-hooks", db_uri=db_uri).session_id == SESSION
        assert (await main.delete(REGISTRATION, headers=BEARER)).status_code == 204
        assert (await main.put(REGISTRATION, json={"hooks": _hash("replacement")}, headers=BEARER)).status_code == 204
        clock.monotonic = lambda: 15.0
        assert caps.lookup(token=f"{SESSION}-mcp", db_uri=db_uri) is None
        assert caps.lookup(token=f"{SESSION}-hooks", db_uri=db_uri) is None
        assert caps.lookup(token="replacement", db_uri=db_uri) is None
        retry = await main.put(REGISTRATION, json={"hooks": _hash("replacement")}, headers=BEARER)
        assert retry.status_code == 404


async def test_tab_exits_while_its_first_registration_is_in_flight(db_uri, monkeypatch):
    clock = SimpleNamespace(monotonic=lambda: 100.0)
    monkeypatch.setattr(caps, "time", clock)
    registration_started = asyncio.Event()
    resume = threading.Event()
    loop = asyncio.get_running_loop()

    @contextmanager
    def wait_before_first_write(*, db_uri):
        first_registration = not registration_started.is_set()
        if first_registration:
            loop.call_soon_threadsafe(registration_started.set)
            assert resume.wait(timeout=5)
        with writer_lock(db_uri=db_uri):
            yield
            if first_registration:
                # A replacement launch may take the lock as soon as this PUT releases it.
                assert caps.lookup(token=f"{SESSION}-hooks", db_uri=db_uri) is not None

    monkeypatch.setattr(token_routes, "writer_lock", wait_before_first_write)
    async with _client(create_app()) as main:
        async with asyncio.TaskGroup() as group:
            restoring = group.create_task(main.put(REGISTRATION, json=_hashes(), headers=BEARER))
            try:
                await asyncio.wait_for(registration_started.wait(), timeout=5)
                assert not caps._records
                assert (await main.delete(REGISTRATION, headers=BEARER)).status_code == 204
                clock.monotonic = lambda: 109.0
            finally:
                resume.set()
        assert restoring.result().status_code == 204
        old_scope = caps.lookup(token=f"{SESSION}-hooks", db_uri=db_uri).scope
        clock.monotonic = lambda: 110.0
        assert caps.lookup(token=f"{SESSION}-hooks", db_uri=db_uri) is None
        assert (await main.put(REGISTRATION, json=_hashes(), headers=BEARER)).status_code == 404

        new_launch = _launch(db_uri)
        current = {**BEARER, "X-Cowork-Launch-Seq": str(new_launch)}
        assert (await main.put(REGISTRATION, json=_hashes("relaunched"), headers=current)).status_code == 204
        # The registry also ignores a saved scope that predates the new launch.
        with pytest.raises(caps.LaunchClosed):
            caps.register_hashes(session_id=SESSION, scope=old_scope, hashes={"hooks": bytes.fromhex(_hash("old"))})
        assert caps.revoke_session(session_id=SESSION, db_uri=db_uri, launch_seq=old_scope.launch_seq) == 0
        assert caps.lookup(token="relaunched-hooks", db_uri=db_uri).expires_at is None


@pytest.mark.parametrize("method", ["PUT", "DELETE"])
async def test_hosted_request_waits_for_an_engine_relaunch(db_uri, monkeypatch, method):
    async with _client(create_app()) as main:
        assert (await main.put(REGISTRATION, json=_hashes(), headers=BEARER)).status_code == 204
        hosted = caps.lookup(token=f"{SESSION}-mcp", db_uri=db_uri).scope
        requested = asyncio.Event()
        loop = asyncio.get_running_loop()

        def track_lock(*, db_uri):
            loop.call_soon_threadsafe(requested.set)
            return writer_lock(db_uri=db_uri)

        monkeypatch.setattr(token_routes, "writer_lock", track_lock)
        async with asyncio.TaskGroup() as tasks:
            with writer_lock(db_uri=db_uri):
                request = tasks.create_task(main.request(
                    method, REGISTRATION, headers={**BEARER, "X-Cowork-Launch-Seq": str(hosted.launch_seq)},
                    json=_hashes("restored") if method == "PUT" else None,
                ))
                await asyncio.wait_for(requested.wait(), timeout=5)
                engine_seq = _launch(db_uri, harness="codex_engine", launch_mode=None)
                engine_scope = replace(hosted, harness="codex_engine", launch_mode=None, launch_seq=engine_seq)
                engine_token = caps.mint(purpose="mcp", session_id=SESSION, scope=engine_scope)
        assert request.result().status_code == 412
        headerless = await main.request(
            method, REGISTRATION, headers=BEARER, json=_hashes("restored") if method == "PUT" else None,
        )
        assert headerless.status_code == 428
        assert caps.lookup(token=engine_token, db_uri=db_uri).scope == engine_scope
        assert caps.lookup(token="restored-mcp", db_uri=db_uri) is None


async def test_late_desktop_requests_after_a_relaunch_require_their_original_sequence(db_uri):
    async with _client(create_app()) as main:
        # An existing desktop can register and close a session's first launch.
        assert (await main.put(REGISTRATION, json=_hashes(), headers=BEARER)).status_code == 204
        first_seq = caps.lookup(token=f"{SESSION}-hooks", db_uri=db_uri).scope.launch_seq
        assert (await main.delete(REGISTRATION, headers=BEARER)).status_code == 204
        next_seq = _launch(db_uri)
        current = {**BEARER, "X-Cowork-Launch-Seq": str(next_seq)}
        assert (await main.put(REGISTRATION, json=_hashes("new"), headers=current)).status_code == 204

        previous = {**BEARER, "X-Cowork-Launch-Seq": str(first_seq)}
        for headers, expected in [(BEARER, 428), (previous, 412)]:
            assert (await main.put(REGISTRATION, json=_hashes(), headers=headers)).status_code == expected
            assert (await main.delete(REGISTRATION, headers=headers)).status_code == expected
            assert caps.lookup(token=f"{SESSION}-hooks", db_uri=db_uri) is None
            assert caps.lookup(token="new-hooks", db_uri=db_uri).expires_at is None
        assert (await main.delete(REGISTRATION, headers=current)).status_code == 204
        assert caps.lookup(token="new-hooks", db_uri=db_uri).expires_at is not None


@pytest.mark.parametrize(("end_source", "end_reason"), [("launcher", "end_agent"), ("hook", "prompt_input_exit")])
async def test_only_an_open_launch_can_restore_its_hashes(db_uri, end_source, end_reason):
    scope = dict(user_id="owner", project_id="project", session_id=SESSION, harness="claude_code")
    async with _client(create_app()) as main:
        for reason in ("clear", "resume"):
            append_event(db_uri=db_uri, event=events.ConversationEnded(
                **scope, source="hook", data=events.ReasonData(reason=reason),
            ))
            assert (await main.put(REGISTRATION, json=_hashes(), headers=BEARER)).status_code == 204
        assert (await main.delete(REGISTRATION, headers=BEARER)).status_code == 204
        append_event(db_uri=db_uri, event=events.SessionEnded(
            **scope, source=end_source, data=events.ReasonData(reason=end_reason),
        ))
        caps._records.clear()  # Restart after the tab closed.
        caps._hosted_launches.clear()
    async with _client(create_app()) as restarted:
        assert (await restarted.put(REGISTRATION, json=_hashes(), headers=BEARER)).status_code == 404
        assert caps.lookup(token=f"{SESSION}-hooks", db_uri=db_uri) is None
        new_launch = _launch(db_uri)
        current = {**BEARER, "X-Cowork-Launch-Seq": str(new_launch)}
        assert (await restarted.put(REGISTRATION, json=_hashes("new-launch"), headers=current)).status_code == 204
        assert caps.lookup(token="new-launch-hooks", db_uri=db_uri).session_id == SESSION


async def test_restart_reregistration_and_definitive_entitlement_denial(db_uri):
    async with _client(create_app()) as main:
        assert (await main.put(REGISTRATION, json=_hashes(), headers=BEARER)).status_code == 204
        caps._records.clear()  # A new process has no hashes; the launch is still in the database.
        caps._hosted_launches.clear()
    async with _client(create_app()) as restarted:
        assert (await restarted.put(REGISTRATION, json=_hashes(), headers=BEARER)).status_code == 204
        row = caps.lookup(token=f"{SESSION}-inference", db_uri=db_uri)
        scope = replace(row.scope, harness="codex_engine", launch_mode=None)
        engine = caps.mint(purpose="inference", session_id="engine", scope=scope)
        caps.set_hosted_inference_entitlement(db_uri=db_uri, user_id="owner", enabled=False)
        assert caps.lookup(token=f"{SESSION}-inference", db_uri=db_uri) is None
        assert caps.lookup(token=f"{SESSION}-telemetry", db_uri=db_uri).purpose == "telemetry"
        assert caps.lookup(token=engine, db_uri=db_uri).scope.harness == "codex_engine"
        # A different running tab restores all four hashes after the denial.
        _launch(db_uri, session="second")
        second = "/api/v1/factory/sessions/second/tokens"
        hashes = _hashes("second")
        conflict = {**hashes, "inference": _hash(f"{SESSION}-hooks")}
        assert (await restarted.put(second, json=conflict, headers=BEARER)).status_code == 409
        assert caps.lookup(token="second-hooks", db_uri=db_uri) is None
        result = await restarted.put(second, json=hashes, headers=BEARER)
        assert result.status_code == 200
        assert result.json() == {
            "registered": ["hooks", "mcp", "telemetry"],
            "denied": {"inference": "hosted inference is unavailable"},
        }
        assert caps.lookup(token="second-inference", db_uri=db_uri) is None
        for purpose in ("hooks", "mcp", "telemetry"):
            assert caps.lookup(token=f"second-{purpose}", db_uri=db_uri).purpose == purpose
        caps.set_hosted_inference_entitlement(db_uri=db_uri, user_id="owner", enabled=True)
        assert caps.lookup(token=f"{SESSION}-inference", db_uri=db_uri) is None
        # The existing RuntimeManager close call revokes its scoped engine tokens, too.
        caps.revoke_session(session_id="engine")
        assert caps.lookup(token=engine, db_uri=db_uri) is None


async def test_no_bearer_middleware_never_registers_hashes(db_uri):
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/factory")
    async with _client(app) as client:
        assert (await client.put(REGISTRATION, json=_hashes(), headers=BEARER)).status_code == 401


async def test_wrong_purpose_requires_a_factory_identity_for_the_audit(db_uri, factory_home):
    standalone = caps.mint(purpose="inference", session_id="standalone")
    async with _client(create_app()) as main, _client(_socket_app(db_uri)) as unix:
        assert (await main.put(REGISTRATION, json=_hashes(), headers=BEARER)).status_code == 204
        scope = caps.lookup(token=f"{SESSION}-mcp", db_uri=db_uri).scope
        engine = caps.mint(
            purpose="inference", session_id="factory-engine", scope=replace(scope, harness="codex_engine", launch_mode=None)
        )
        assert (await unix.post(HOOKS_PATH, headers={"X-Cowork-Hook-Token": standalone})).status_code == 401
        wrong = await unix.post(HOOKS_PATH, headers={"X-Cowork-Hook-Token": engine})
        assert wrong.status_code == 403
        assert wrong.headers["X-Cowork-Reason"] == "wrong_purpose"
    assert factory_home.rows(sql="SELECT session_id FROM factory_events WHERE kind = 'security.denied'") == [
        ("factory-engine",)
    ]


async def test_hosted_mint_and_reregistration_share_the_entitlement_check(db_uri):
    async with _client(create_app()) as main:
        hooks = f"{SESSION}-hooks"
        assert (await main.put(REGISTRATION, json={"hooks": _hash(hooks)}, headers=BEARER)).status_code == 204
        scope = caps.lookup(token=hooks, db_uri=db_uri).scope
        minted = caps.mint(purpose="inference", session_id=SESSION, scope=scope)
        assert (await main.put(REGISTRATION, json={"inference": _hash(minted)}, headers=BEARER)).status_code == 204
        assert caps.lookup(token=minted, db_uri=db_uri).scope == scope
        caps.set_hosted_inference_entitlement(db_uri=db_uri, user_id=scope.user_id, enabled=False)
        assert caps.lookup(token=minted, db_uri=db_uri) is None
        with pytest.raises(PermissionError, match="hosted inference is unavailable"):
            caps.mint(purpose="inference", session_id=SESSION, scope=scope)
        assert (await main.put(REGISTRATION, json={"inference": _hash(minted)}, headers=BEARER)).status_code == 403


async def test_scoped_engine_token_works_only_on_its_stores_codex_proxy(db_uri, monkeypatch):
    async def upstream(request, path, credentials):
        return JSONResponse(content=[request.state.capability.session_id, path])

    monkeypatch.setattr(coding, "proxy_inference", upstream)
    async with _client(create_app()) as main:
        assert (await main.put(REGISTRATION, json=_hashes(), headers=BEARER)).status_code == 204
        launch = caps.lookup(token=f"{SESSION}-hooks", db_uri=db_uri).scope
        scope = replace(launch, harness="codex_engine", launch_mode=None)
        route = "/api/v1/coding/inference/models"
        token = caps.mint(purpose="inference", session_id="engine", scope=scope)
        headers = {"Authorization": f"Bearer {token}"}
        assert (await main.get(route, headers=headers)).json() == ["engine", "models"]
        other = caps.mint(purpose="inference", session_id="engine", scope=replace(scope, db_uri="other-store"))
        assert (await main.get(route, headers={"Authorization": f"Bearer {other}"})).status_code == 401
        assert (await main.post("/api/v1/coding/anthropic/v1/messages", headers=headers)).status_code == 401
        # A Factory engine can be revoked immediately over the desktop API too.
        closed = await main.delete("/api/v1/factory/sessions/engine/tokens", headers=BEARER)
        assert closed.status_code == 204
        assert (await main.get(route, headers=headers)).status_code == 401
        assert caps.lookup(token=other, db_uri="other-store").session_id == "engine"


async def test_desktop_auth_off_keeps_capability_checks(db_uri, monkeypatch):
    async with _client(create_app()) as with_bearer:
        assert (await with_bearer.put(REGISTRATION, json=_hashes(), headers=BEARER)).status_code == 204

    monkeypatch.setattr(app_secret, "_handoff", None)
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "false")
    get_app_settings.cache_clear()
    app = create_app()

    async with _client(app) as client:
        assert (await client.get("/api/v1/factory/version")).status_code == 200
        for purpose in ("hooks", "mcp"):
            scoped = {"Authorization": f"Bearer {SESSION}-{purpose}"}
            assert (await client.get("/api/v1/factory/version", headers=scoped)).status_code == 401
            assert (await client.get("/api/v1/health/live", headers=scoped)).status_code == 200
        path = "/api/v1/factory/otlp/v1/logs"
        assert (await client.post(path)).status_code == 401
        response = await client.post(path, headers={"Authorization": f"Bearer {SESSION}-telemetry"}, json={"resourceLogs": []})
        assert (response.status_code, response.json()) == (200, {})
        assert (await client.put(REGISTRATION, headers=BEARER, json=_hashes())).status_code == 401
        assert (await client.delete(REGISTRATION, headers=BEARER)).status_code == 401
