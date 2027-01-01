"""The desktop API and private socket resolve tokens in the same store."""

import asyncio
import gzip
import hashlib
import json
import threading
import zlib
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from cowork import app_secret
from cowork import capability_tokens as caps
from cowork.api.v1.endpoints import coding, coding_anthropic, runtime_credential as runtime_endpoint
from cowork.coding import anthropic_access, anthropic_proxy
from cowork.common.settings import runtime_credential
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import claude_proxy_usage, events, token_routes
from cowork.factory.credentials import (
    HOOKS_PATH, MCP_HOOKS_PATH, MCP_TOKEN_HEADER, SEND_GATE_PATH, SocketCapabilityMiddleware,
)
from cowork.factory.event_stream import append_event
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactoryMindshubRead
from cowork.factory.records import launch_pick
from cowork.factory.token_routes import router
from cowork.factory.write_path import read_transaction, writer_lock
from cowork.server import create_app

SESSION = "hosted-build"
REGISTRATION = f"/api/v1/factory/sessions/{SESSION}/tokens"
TEST_HANDOFF = app_secret.LaunchHandoff(app_secret="a" * 64, auth_token="b" * 64, window_proof="c" * 64)
BEARER = {"Authorization": f"Bearer {TEST_HANDOFF.auth_token}"}
MAIN = {**BEARER, app_secret.WINDOW_PROOF_HEADER: TEST_HANDOFF.window_proof}


def _hash(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def _hashes(session: str = SESSION, *, inference: bool = False) -> dict[str, str]:
    purposes = ("hooks", "mcp", "telemetry", "inference") if inference else ("hooks", "mcp", "telemetry")
    return {p: _hash(f"{session}-{p}") for p in purposes}


def _launch(db_uri, *, session=SESSION, source="launcher", launch_mode="mindshub", harness="claude_code"):
    event = events.SessionLaunching(
        user_id="owner", project_id="project", session_id=session, work_item_id="work",
        harness=harness, source=source,
        data=events.SessionLaunchingData(
            name="Build", mode="manual", flow_agent="build", launch_mode=launch_mode, started_by="user",
            launch=launch_pick(launched=events.HarnessPick(harness=harness, launch_mode=launch_mode, mode="manual")),
        ),
    )
    return append_event(db_uri=db_uri, event=event).row.seq


def _client(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8769")


@pytest.fixture(autouse=True)
def empty_registry(monkeypatch):
    monkeypatch.setattr(caps, "_records", {})
    monkeypatch.setattr(caps, "_known_anthropic_sessions", set())
    monkeypatch.setattr(caps, "_pending_anthropic_closes", {})
    monkeypatch.setattr(caps, "_hosted_launches", {})


@pytest.fixture
def db_uri(factory_home, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setattr(app_secret, "_handoff", TEST_HANDOFF)
    get_app_settings.cache_clear()
    access = anthropic_access.ClaudeAccess()
    monkeypatch.setattr(anthropic_access, "desktop_access", access)
    monkeypatch.setattr(runtime_credential, "_minds_credential", "mdb_fixture")
    access.handoff(account_id="owner", active_org="team", key_changed=True)
    run_factory_migrations(db_uri=factory_home.db_uri)
    _launch(factory_home.db_uri)
    return factory_home.db_uri


def _socket_app(db_uri):
    app = FastAPI()
    app.add_middleware(SocketCapabilityMiddleware, db_uri=db_uri)

    @app.post(HOOKS_PATH)
    @app.post(SEND_GATE_PATH)
    @app.post("/mcp")
    @app.post(MCP_HOOKS_PATH)
    async def consumer(request: Request):
        row = request.state.capability
        return [row.session_id, row.scope.user_id, row.scope.work_item_id, row.scope.flow_agent, row.purpose]

    return app


async def test_registration_and_both_transports(db_uri, factory_home):
    tcp = create_app()
    async with _client(tcp) as main, _client(_socket_app(db_uri)) as unix:
        assert (await main.put(REGISTRATION, json=_hashes())).status_code == 401
        assert (await main.delete(REGISTRATION)).status_code == 401
        assert (await main.put(REGISTRATION, json=_hashes(inference=True), headers=MAIN)).status_code == 204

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
        # Claude Code sends its tab token as the bearer credential.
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
            for digest in _hashes(inference=True).values():
                assert digest.encode() not in content
                assert bytes.fromhex(digest) not in content


async def test_the_hooks_relay_route_takes_the_mcp_token_on_the_private_socket_only(db_uri, factory_home):
    """``cowork-mcp hooks`` relays with the session's ``mcp`` token, as the session bridge does at ``/mcp``."""
    async with _client(create_app()) as main, _client(_socket_app(db_uri)) as unix:
        assert (await main.put(REGISTRATION, json=_hashes(), headers=BEARER)).status_code == 204
        mcp = {MCP_TOKEN_HEADER: f"{SESSION}-mcp"}
        assert (await unix.post(MCP_HOOKS_PATH, headers=mcp)).json() == [SESSION, "owner", "work", "build", "mcp"]
        assert (await unix.post(MCP_HOOKS_PATH, headers={MCP_TOKEN_HEADER: "unknown"})).status_code == 401
        wrong = await unix.post(MCP_HOOKS_PATH, headers={MCP_TOKEN_HEADER: f"{SESSION}-hooks"})
        assert (wrong.status_code, wrong.headers["X-Cowork-Reason"]) == (403, "wrong_purpose")
        # The TCP app serves no private route, and refuses a presented token even beside the desktop's bearer.
        for path in (MCP_HOOKS_PATH, MCP_HOOKS_PATH + "/"):
            assert (await main.post(path)).status_code == 404
            assert (await main.post(path, headers=BEARER)).status_code == 404
            assert (await main.post(path, headers={**BEARER, **mcp})).status_code == 401
    [(data,)] = factory_home.rows(sql="SELECT data FROM factory_events WHERE kind = 'security.denied'")
    assert json.loads(data) == {"reason": "wrong_purpose", "route": MCP_HOOKS_PATH}


async def test_the_send_gate_takes_the_hooks_token_on_the_private_socket_only(db_uri):
    async with _client(create_app()) as main, _client(_socket_app(db_uri)) as unix:
        assert (await main.put(REGISTRATION, json=_hashes(), headers=BEARER)).status_code == 204
        hooks = {"X-Cowork-Hook-Token": f"{SESSION}-hooks"}
        assert (await unix.post(SEND_GATE_PATH, headers=hooks)).json() == [SESSION, "owner", "work", "build", "hooks"]
        assert (await unix.post(SEND_GATE_PATH, headers={"X-Cowork-Hook-Token": "unknown"})).status_code == 401
        wrong = await unix.post(SEND_GATE_PATH, headers={"X-Cowork-Hook-Token": f"{SESSION}-mcp"})
        assert (wrong.status_code, wrong.headers["X-Cowork-Reason"]) == (403, "wrong_purpose")
        for path in (SEND_GATE_PATH, SEND_GATE_PATH + "/"):
            assert (await main.post(path, headers=BEARER)).status_code == 404
            assert (await main.post(path, headers={**BEARER, **hooks})).status_code in (401, 404)


async def test_registration_uses_only_trusted_launch_in_this_store(db_uri):
    _launch(db_uri, session="from-hook", source="hook")
    _launch(db_uri, session="own-login", launch_mode="own_login")
    async with _client(create_app()) as main:
        for session in ("missing", "from-hook"):
            result = await main.put(f"/api/v1/factory/sessions/{session}/tokens", json=_hashes(), headers=BEARER)
            assert result.status_code == 404
        refused = await main.put("/api/v1/factory/sessions/own-login/tokens", json=_hashes(inference=True), headers=MAIN)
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


def test_request_model_projects_only_the_top_level_wire_alias(monkeypatch):
    body = b'{"messages":[{"content":"fixture","model":"nested"}],"model":"asked"}'
    assert anthropic_proxy.request_model(body) == "asked"
    assert anthropic_proxy.request_model(gzip.compress(body), "gzip") == "asked"
    assert anthropic_proxy.request_model(zlib.compress(body), "deflate") == "asked"
    for unsupported in [b"{}", b'{"messages":[{"model":"nested"}]}', b'{"model":15}', body[:-1],
                        b'{"model":"' + b"x" * 513 + b'"}']:
        assert anthropic_proxy.request_model(unsupported) is None
    assert anthropic_proxy.request_model(body, "br") is None
    assert anthropic_proxy.request_model(body, "gzip") is None
    monkeypatch.setattr(anthropic_proxy, "MAX_MESSAGES_BODY_BYTES", 128)
    assert anthropic_proxy.request_model(gzip.compress(b" " * 129 + body), "gzip") is None


async def test_only_a_hosted_messages_call_leaves_a_durable_served_model_receipt(db_uri, monkeypatch):
    route = "/api/v1/coding/anthropic"
    session_id = str(uuid4())
    launch_seq = _launch(db_uri, session=session_id)
    registration = f"/api/v1/factory/sessions/{session_id}/tokens"
    async def reply(request, **kwargs):
        if request.headers.get("content-encoding") == "gzip":
            assert json.loads(gzip.decompress(request.content))["model"] == "requested-alias"
        return httpx.Response(200, content=b'data: {"type":"message_start","message":{"model":"served-model"}}\n\n',
                              headers={"content-type": "text/event-stream", "x-request-id": "same-gateway-id"})

    client = AsyncMock(send=AsyncMock(side_effect=reply))
    monkeypatch.setattr(anthropic_proxy, "_inference_client", lambda: client)

    def observed():
        with read_transaction(db_uri=db_uri) as session:
            return claude_proxy_usage.observed_models(
                session=session, db_uri=db_uri, session_id=session_id, request_ids={"same-gateway-id"},
            )["same-gateway-id"]

    async with _client(create_app()) as main:
        minted = await main.post(f"{route}/tokens", headers=MAIN, json={"sessionId": session_id, "taskId": session_id})
        token = minted.json()["token"]
        headers = {"Authorization": f"Bearer {token}"}
        assert (await main.post(f"{route}/v1/messages", headers=headers)).status_code == 200
        # The standalone task can have the very same task and request IDs.
        assert anthropic_proxy.served_model(task_id=session_id, request_id="same-gateway-id") == "served-model"
        hashes = {**_hashes(session_id), "inference": _hash(token)}
        assert (await main.put(registration, headers=MAIN, json=hashes)).status_code == 204
        assert (await main.post(f"{route}/v1/messages/count_tokens", headers=headers)).status_code == 200
        assert observed() == (None, None, "not_proxied")

        body = json.dumps({"model": "requested-alias", "messages": [{"content": "fixture content"}]}).encode()
        for encoding, wire_body in (("identity", body), ("gzip", gzip.compress(body))):
            response = await main.post(f"{route}/v1/messages", headers={**headers, "Content-Encoding": encoding},
                                    content=wire_body)
            assert response.status_code == 200
            assert response.headers["request-id"] == response.headers["x-request-id"] == "same-gateway-id"
            assert observed() == ("served-model", "requested-alias", None)
        with read_transaction(db_uri=db_uri) as session:
            mark = session.get(FactoryMindshubRead, session_id)
            assert (mark.claude_proxy_account, mark.claude_proxy_org) == ("owner", "team")
            assert mark.claude_proxy_origin == coding_anthropic.caller_inference_origin().rstrip("/")
            assert mark.claude_proxy_key_digest == hashlib.sha256(b"mdb_fixture").hexdigest()

        # A restarted proxy has lost its reply map; an unrelated store's identical IDs cannot fill it.
        monkeypatch.setattr(anthropic_proxy, "_models", anthropic_proxy.OrderedDict())
        anthropic_proxy._remember(session_id, "same-gateway-id", "elsewhere", store="unrelated-store")
        assert observed() == (None, None, "served_unknown")
        for identity, origin, key in [
            (("another", "team"), mark.claude_proxy_origin, "mdb_fixture"),
            (("owner", "elsewhere"), mark.claude_proxy_origin, "mdb_fixture"),
            (("owner", "team"), "https://another.example", "mdb_fixture"),
            (("owner", "team"), mark.claude_proxy_origin, "mdb_changed"),
        ]:
            assert not claude_proxy_usage.record_proxy_reach(
                db_uri=db_uri, session_id=session_id, identity=identity, origin=origin,
                key_digest=hashlib.sha256(key.encode()).hexdigest(), launch_seq=launch_seq,
            )

        # Only a new registered launch can move this session to its replacement saved key.
        new_seq = _launch(db_uri, session=session_id)
        access = anthropic_access.desktop_access
        monkeypatch.setattr(runtime_credential, "_minds_credential", "mdb_replacement")
        access.handoff(account_id="owner", active_org="team", key_changed=True)
        assert (await main.post(f"{route}/v1/messages", headers=headers)).status_code == 401
        minted = await main.post(f"{route}/tokens", headers=MAIN, json={"sessionId": session_id, "taskId": session_id})
        new_token = minted.json()["token"]
        new_hashes = {**_hashes("relaunched"), "inference": _hash(new_token)}
        assert (await main.put(registration, headers={**MAIN, "X-Cowork-Launch-Seq": str(new_seq)},
                               json=new_hashes)).status_code == 204
        assert (await main.post(f"{route}/v1/messages", headers={"Authorization": f"Bearer {new_token}"})).status_code == 200
        with read_transaction(db_uri=db_uri) as session:
            current = session.get(FactoryMindshubRead, session_id)
            assert current.claude_usage_id != session_id
            assert client.send.await_args.args[0].headers["langfuse-session-id"] == current.claude_usage_id
            assert current.claude_proxy_launch_seq == new_seq
            assert current.claude_proxy_key_digest == hashlib.sha256(b"mdb_replacement").hexdigest()
            assert current.mark_seq > mark.mark_seq
        assert not claude_proxy_usage.record_proxy_reach(
            db_uri=db_uri, session_id=session_id, identity=("owner", "team"), origin=mark.claude_proxy_origin,
            key_digest=mark.claude_proxy_key_digest, launch_seq=launch_seq,
        )


@pytest.mark.parametrize("change", ["saved-key", "identity"])
async def test_payer_changing_during_model_lookup_never_forwards_with_the_preceding_gateway_id(db_uri, monkeypatch, change):
    route = "/api/v1/coding/anthropic"
    session_id = str(uuid4())
    _launch(db_uri, session=session_id)
    upstream = AsyncMock(return_value=JSONResponse({"ok": True}))
    monkeypatch.setattr(coding_anthropic, "forward_anthropic", upstream)
    access = anthropic_access.desktop_access
    def change_payer(body, encoding):
        if change == "saved-key":
            monkeypatch.setattr(runtime_credential, "_minds_credential", "mdb_different")
        else:
            monkeypatch.setattr(access, "identity", ("other", "team"))
        return "requested"
    monkeypatch.setattr(coding_anthropic, "request_model", change_payer)
    async with _client(create_app()) as main:
        minted = await main.post(f"{route}/tokens", headers=MAIN, json={"sessionId": session_id, "taskId": session_id})
        token = minted.json()["token"]
        registration = f"/api/v1/factory/sessions/{session_id}/tokens"
        assert (await main.put(registration, headers=MAIN,
                               json={**_hashes(session_id), "inference": _hash(token)})).status_code == 204
        response = await main.post(f"{route}/v1/messages", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 401
        upstream.assert_not_awaited()


async def test_inference_registration_needs_proof_and_a_billing_key(db_uri, monkeypatch):
    async with _client(create_app()) as main:
        mixed = _hashes(inference=True)
        refused = await main.put(REGISTRATION, json=mixed, headers=BEARER)
        assert refused.status_code == 403
        assert refused.json()["detail"] == "window_proof_required"
        assert refused.headers["X-Cowork-Reason"] == "window_proof_required"
        assert not caps._records
        assert (await main.put(REGISTRATION, json=_hashes(), headers=BEARER)).status_code == 204
        monkeypatch.setattr(runtime_credential, "_minds_credential", None)
        assert (await main.put(REGISTRATION, json=mixed, headers=MAIN)).status_code == 403
        assert caps.lookup(token=f"{SESSION}-inference", db_uri=db_uri) is None


@pytest.mark.parametrize("change", ["sign-out", "account", "organization", "saved-key"])
@pytest.mark.parametrize("restart", [False, True], ids=["initial-process", "after-restore"])
async def test_minted_and_restored_hashes_authorize_only_their_session_and_store(db_uri, monkeypatch, change, restart):
    route = "/api/v1/coding/anthropic"
    session_id = str(uuid4())
    _launch(db_uri, session=session_id)
    registration = f"/api/v1/factory/sessions/{session_id}/tokens"
    upstream = AsyncMock(return_value=JSONResponse({"ok": True}))
    monkeypatch.setattr(coding_anthropic, "forward_anthropic", upstream)
    monkeypatch.setattr(runtime_endpoint, "revoke_all_inference_keys", lambda *_: None)
    monkeypatch.setattr(runtime_endpoint, "_send_due_build_turns", lambda: None)
    for field in ("_organization_id", "_inference_key"):
        monkeypatch.setattr(runtime_credential, field, None)
    async with _client(create_app()) as main:
        minted = await main.post(f"{route}/tokens", headers=MAIN, json={"sessionId": session_id, "taskId": session_id})
        assert minted.status_code == 201
        token = minted.json()["token"]
        hashes = {**_hashes(session_id), "inference": _hash(token)}
        headers = {"Authorization": f"Bearer {token}"}
        for restored in ([False, True] if restart else [False]):
            if restored:
                caps._records.clear()
                caps._hosted_launches.clear()
                caps._known_anthropic_sessions.clear()
                assert (await main.get(f"{route}/tokens/{session_id}", headers=BEARER)).json()["unknown"]
            assert (await main.put(registration, headers=MAIN, json=hashes)).status_code == 204
            assert caps.anthropic_tab(token=token, db_uri="another-store") is None
            assert (await main.get(f"{route}/tokens/{session_id}", headers=BEARER)).json() == {
                "unknown": False, "revoked": False,
            }
            for path in ("v1/messages", "v1/messages/count_tokens"):
                assert (await main.post(f"{route}/{path}", headers=headers)).status_code == 200
                assert upstream.await_args.kwargs["task_id"] == session_id
            assert (await main.get("/api/v1/coding/inference/models", headers=headers)).status_code == 401
        engine = caps.mint(purpose="inference", session_id="engine")
        identity = {"value": "mdb_fixture", "accountId": "owner", "activeOrganizationId": "team"}
        changed = {
            "sign-out": {"value": "", "accountId": None, "activeOrganizationId": None},
            "account": {**identity, "accountId": "second-owner"},
            "organization": {**identity, "activeOrganizationId": "second-team"},
            "saved-key": {**identity, "value": "mdb_replacement"},
        }[change]
        for body in (changed, identity):
            result = await main.put("/api/v1/runtime-credential/minds", headers=MAIN, json=body)
            assert result.status_code == 200
            assert (await main.post(f"{route}/v1/messages", headers=headers)).status_code == 401
        assert (await main.get(f"{route}/tokens/{session_id}", headers=BEARER)).json() == {
            "unknown": False, "revoked": True,
        }
        assert (await main.post(f"{route}/v1/messages", headers=headers)).status_code == 401
        assert (await main.put(registration, headers=MAIN, json=hashes)).status_code == 403
        assert (await main.delete(f"{route}/tokens/{session_id}", headers=MAIN)).status_code == 204
        assert (await main.put(registration, headers=MAIN, json=hashes)).status_code == 403
        assert caps.lookup(token=token, db_uri=db_uri) is None
        assert caps.lookup(token=f"{session_id}-mcp", db_uri=db_uri).purpose == "mcp"
        assert caps.verify(token=engine, purpose="inference") is not None


async def test_a_relaunch_cannot_rebind_an_expired_inference_hash(db_uri, monkeypatch):
    clock = SimpleNamespace(monotonic=lambda: 5.0)
    monkeypatch.setattr(caps, "time", clock)
    async with _client(create_app()) as main:
        hashes = _hashes(inference=True)
        assert (await main.put(REGISTRATION, json=hashes, headers=MAIN)).status_code == 204
        assert (await main.delete(REGISTRATION, headers=BEARER)).status_code == 204
        clock.monotonic = lambda: 16.0
        seq = _launch(db_uri)
        headers = {**MAIN, "X-Cowork-Launch-Seq": str(seq)}
        assert (await main.put(REGISTRATION, json=hashes, headers=headers)).status_code == 403
        assert caps.lookup(token=f"{SESSION}-inference", db_uri=db_uri) is None


async def test_legacy_close_before_restart_registration_still_retires_the_factory_session(db_uri):
    session_id = str(uuid4())
    _launch(db_uri, session=session_id)
    async with _client(create_app()) as main:
        assert (await main.delete(f"/api/v1/coding/anthropic/tokens/{session_id}", headers=MAIN)).status_code == 204
        result = await main.put(f"/api/v1/factory/sessions/{session_id}/tokens",
                                json=_hashes(session_id, inference=True), headers=MAIN)
        assert result.status_code == 403


async def test_conditional_close_arriving_before_a_restart_registration_retires_its_digest(db_uri):
    session_id = str(uuid4())
    _launch(db_uri, session=session_id)
    hashes = {**_hashes(session_id), "inference": _hash("closed")}
    registration = f"/api/v1/factory/sessions/{session_id}/tokens"
    async with _client(create_app()) as main:
        close = await main.delete(f"/api/v1/coding/anthropic/tokens/{session_id}", headers={
            **MAIN, "If-Match": f'"{hashes["inference"]}"',
        })
        assert close.status_code == 412
        assert (await main.put(registration, headers=MAIN, json=hashes)).status_code == 403
        current = {**hashes, "inference": _hash("still-running")}
        assert (await main.put(registration, headers=MAIN, json=current)).status_code == 204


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
