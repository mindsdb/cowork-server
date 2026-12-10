"""Desktop gate, credential handoffs, and per-tab inference through the actual routes."""

import asyncio
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import pytest
from fastapi.responses import Response
from fastapi.testclient import TestClient
from starlette.requests import Request

from cowork import app_secret, capability_tokens
from cowork.api.v1.endpoints import coding_anthropic
from cowork.api.v1.endpoints import runtime_credential as credential_endpoint
from cowork.coding import anthropic_grant, anthropic_proxy
from cowork.coding.inference_proxy import MAX_INFERENCE_BODY_BYTES
from cowork.common.settings import runtime_credential
from cowork.common.settings.app_settings import get_app_settings
from cowork.services.mindshub_client import MindsHubAnswer, MindsHubReply
from tests._launch_handoff import PROOF, TOKEN

BASE = "/api/v1/coding/anthropic"
HANDOFF = "/api/v1/runtime-credential/minds"
MAIN = {"Authorization": f"Bearer {TOKEN}", app_secret.WINDOW_PROOF_HEADER: PROOF}
OWNER, OTHER = str(uuid4()), str(uuid4())


def auth_reply(enabled=True, *, reason=None, organization="staff"):
    return MindsHubReply(MindsHubAnswer.OK, {"claude_code": {
        "enabled": enabled, "disabled_reason": reason, "organization_id": organization,
    }})


@pytest.fixture
def remote(monkeypatch):
    reply = AsyncMock(return_value=auth_reply())
    monkeypatch.setattr(anthropic_grant, "get_mindshub_reply", reply)
    monkeypatch.setattr(anthropic_grant, "desktop_grant", anthropic_grant.ClaudeGrant())
    monkeypatch.setattr(capability_tokens, "_records", {})
    monkeypatch.setattr(runtime_credential, "_minds_credential", None)
    return reply


@pytest.fixture
def desktop(handoff_held, tmp_path, monkeypatch, remote):
    from cowork.server import create_app

    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    get_app_settings.cache_clear()
    client = TestClient(create_app(), base_url="http://127.0.0.1:26866", client=("127.0.0.1", 4555))
    try:
        yield client
    finally:
        client.close()
        get_app_settings.cache_clear()


def handoff_body(value="test-credential", org="staff", account="rostered"):
    return {"value": value, "activeOrganizationId": org, "accountId": account}


def handoff(client, **body):
    response = client.put(HANDOFF, headers=MAIN, json=handoff_body(**body))
    assert response.status_code == 200
    # Each TestClient request runs on an event loop of its own, which can end
    # before the handoff's background read runs. Read here, as the monitor would.
    asyncio.run(anthropic_grant.desktop_grant.check())


def mint(client, session_id=OWNER, headers=None):
    return client.post(f"{BASE}/tokens", headers=MAIN if headers is None else headers,
                       json={"sessionId": session_id, "taskId": "saved-task"})


@pytest.fixture
async def desktop_async(handoff_held, tmp_path, monkeypatch, remote):
    """The app on the test's own event loop, so a handoff's background read runs beside the requests."""
    from cowork.server import create_app

    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    get_app_settings.cache_clear()
    transport = httpx.ASGITransport(app=create_app(), client=("127.0.0.1", 4555))
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:26866") as client:
            yield client
    finally:
        get_app_settings.cache_clear()


async def handoff_async(client, **body):
    response = await client.put(HANDOFF, headers=MAIN, json=handoff_body(**body))
    assert response.status_code == 200


async def until(condition):
    async with asyncio.timeout(3):
        while not condition():
            await asyncio.sleep(0)


async def test_handoff_keeps_the_claude_grant_identity_separate_from_the_billing_pin(desktop_async, monkeypatch):
    refresh = Mock()
    monkeypatch.setattr(credential_endpoint, "refresh_inference_key", refresh)
    monkeypatch.setattr(runtime_credential, "_organization_id", None)
    monkeypatch.setattr(runtime_credential, "_inference_key", None)
    grant = anthropic_grant.desktop_grant
    cleared_at_revoke = []

    def revoke(token):
        cleared_at_revoke.append((token, grant.state, runtime_credential.get_organization()))

    monkeypatch.setattr(credential_endpoint, "revoke_all_inference_keys", revoke)
    response = await desktop_async.put(
        HANDOFF, headers=MAIN, json={**handoff_body(), "organization_id": "mounted"}
    )

    assert response.status_code == 200
    assert runtime_credential.get_organization() == "mounted"
    refresh.assert_called_once_with("test-credential", "mounted")
    await until(lambda: grant.state == "allowed")

    response = await desktop_async.put(
        HANDOFF, headers=MAIN, json={"value": "", "revoke_token": "live-sign-out-token"}
    )

    assert response.status_code == 200
    assert cleared_at_revoke == [("live-sign-out-token", "hidden", None)]


def agent_headers(token):
    return {"Authorization": f"Bearer {token}"}


def test_gateway_request_ids_survive_request_logging_middleware(desktop, monkeypatch):
    upstream = httpx.Response(429, content=b'{"type":"error"}', headers={
        "request-id": "vendor-id", "x-request-id": "gateway-id", "x-should-retry": "false",
    })
    sender = AsyncMock(return_value=upstream)
    client = AsyncMock(send=sender)
    monkeypatch.setattr(anthropic_proxy, "_inference_client", lambda: client)
    handoff(desktop)
    headers = agent_headers(mint(desktop).json()["token"])
    headers["x-request-id"] = "desktop-id"
    response = desktop.post(f"{BASE}/v1/messages", headers=headers, json={"model": "fixture"})
    assert response.status_code == 429
    assert response.content == upstream.content
    assert response.headers["request-id"] == "vendor-id"
    assert response.headers["x-request-id"] == "gateway-id"
    assert response.headers["x-should-retry"] == "false"
    sender.assert_awaited_once()


def test_refresh_sign_out_and_one_hour_of_the_same_tab(desktop, remote, monkeypatch):
    now = 0
    monkeypatch.setattr(anthropic_grant, "monotonic", lambda: now)
    asked_with = []

    async def forward(*, request, path, body, credential, task_id):
        assert path in {"v1/messages", "v1/messages/count_tokens"}
        assert task_id == "saved-task"
        asked_with.append(credential)
        return Response(status_code=200)

    monkeypatch.setattr(coding_anthropic, "forward_anthropic", forward)
    handoff(desktop, value="access-0")
    response = mint(desktop)
    assert response.status_code == 201
    agent = agent_headers(response.json()["token"])
    for minute in range(0, 71, 5):
        now = minute * 60
        current = f"access-{minute // 10}"
        if minute and minute % 10 == 0:
            handoff(desktop, value=current)
        assert desktop.post(f"{BASE}/v1/messages", headers=agent).status_code == 200
        assert asked_with[-1] == current
        assert remote.call_args.args == ("/entitlements/me/", current)
    assert desktop.post(f"{BASE}/v1/messages/count_tokens", headers=agent).status_code == 200
    handoff(desktop, value="", org=None, account=None)
    assert desktop.post(f"{BASE}/v1/messages", headers=agent).status_code == 403
    assert desktop.get(f"{BASE}/grant", headers=MAIN, params={"session_id": OWNER}).json() == {
        "state": "hidden", "revoked": True, "unknown": False,
    }
    assert len(asked_with) == 16


def test_audience_owner_and_immediate_close(desktop, monkeypatch):
    handoff(desktop)
    token = mint(desktop).json()["token"]
    other = mint(desktop, OTHER).json()["token"]
    codex = capability_tokens.mint(purpose="inference", session_id=OWNER)
    refused = desktop.post(f"{BASE}/v1/messages", headers=agent_headers(codex))
    assert refused.status_code == 401
    assert refused.json()["error"]["type"] == "authentication_error"
    assert capability_tokens.verify(token=token, purpose="inference") is None
    assert desktop.get("/api/v1/coding/inference/models", headers=agent_headers(token)).status_code == 401
    assert desktop.get(f"{BASE}/grant", headers=agent_headers(token)).status_code == 401
    assert desktop.post(f"{BASE}/v1/messages/extra", headers=agent_headers(token)).status_code == 401
    assert desktop.delete(f"{BASE}/tokens/{OWNER}", headers=MAIN).status_code == 204
    assert desktop.post(f"{BASE}/v1/messages", headers=agent_headers(token)).status_code == 401
    assert capability_tokens.verify(token=codex, purpose="inference") is not None
    monkeypatch.setattr(coding_anthropic, "forward_anthropic", AsyncMock(return_value=Response(status_code=200)))
    assert desktop.post(f"{BASE}/v1/messages", headers=agent_headers(other)).status_code == 200
    assert desktop.delete(f"{BASE}/tokens/{OWNER}", headers=MAIN).status_code == 204


@pytest.mark.parametrize(("read", "org", "expected"), [
    (auth_reply(False, reason="not_permitted"), "staff", "hidden"),
    (auth_reply(False, organization="personal"), "personal", "wrong_org"),
    (auth_reply(False, organization=None), "staff", "wrong_org"),
    (auth_reply(True, organization="staff"), "personal", "wrong_org"),
    (auth_reply(False, organization="personal"), "staff", "wrong_key_org"),
    (MindsHubReply(MindsHubAnswer.OK, {"claude_code": None}), "staff", "hidden"),
    (auth_reply("true"), "staff", "hidden"),
    (auth_reply(), None, "hidden"),
])
def test_grant_and_mint_refusals(desktop, remote, read, org, expected):
    remote.return_value = read
    handoff(desktop, org=org)
    assert desktop.get(f"{BASE}/grant", headers=MAIN).json() == {"state": expected}
    assert mint(desktop).status_code == 403


def test_transient_read_keeps_running_tab_and_definite_no_revokes_it(desktop, remote, monkeypatch):
    handoff(desktop)
    token = mint(desktop).json()["token"]
    agent = agent_headers(token)
    remote.return_value = MindsHubReply(MindsHubAnswer.THROTTLED)
    assert mint(desktop, OTHER).status_code == 403
    assert desktop.get(f"{BASE}/grant", headers=MAIN, params={"session_id": OWNER}).json() == {
        "state": "retrying", "revoked": False, "unknown": False,
    }
    monkeypatch.setattr(coding_anthropic, "forward_anthropic", AsyncMock(return_value=Response(status_code=200)))
    assert desktop.post(f"{BASE}/v1/messages", headers=agent).status_code == 200
    remote.return_value = auth_reply(False, reason="not_permitted")
    assert mint(desktop, OTHER).status_code == 403
    assert desktop.post(f"{BASE}/v1/messages", headers=agent).status_code == 403
    remote.return_value = auth_reply()
    assert mint(desktop, OTHER).status_code == 201
    assert desktop.get(f"{BASE}/grant", headers=MAIN, params={"session_id": OWNER}).json() == {
        "state": "allowed", "revoked": True, "unknown": False,
    }
    assert desktop.post(f"{BASE}/v1/messages", headers=agent).status_code == 401


@pytest.mark.parametrize(("account", "org", "value", "status"), [
    ("another-account", "staff", "new-credential", 401), ("rostered", "another-org", "new-credential", 403),
    ("rostered", "staff", "mdb_test_replacement", 401),
])
def test_changed_authority_retires_previously_minted_token(desktop, account, org, value, status):
    handoff(desktop)
    token = mint(desktop).json()["token"]
    handoff(desktop, account=account, org=org, value=value)
    assert desktop.post(f"{BASE}/v1/messages", headers=agent_headers(token)).status_code == status


def test_desktop_main_alone_can_issue_and_close(desktop):
    handoff(desktop)
    bearer_only = agent_headers(TOKEN)
    assert mint(desktop, headers=bearer_only).status_code == 403
    assert desktop.delete(f"{BASE}/tokens/{OWNER}", headers=bearer_only).status_code == 403
    assert mint(desktop, headers={}).status_code == 401
    assert desktop.delete(f"{BASE}/tokens/{OWNER}", headers={}).status_code == 401


def test_a_server_launched_without_desktop_main_cannot_offer_a_grant(nothing_held, remote):
    from cowork.server import create_app

    client = TestClient(create_app(), base_url="http://127.0.0.1:26866", client=("127.0.0.1", 4555))
    handoff(client)
    assert client.get(f"{BASE}/grant", headers=MAIN).json() == {"state": "hidden"}
    assert mint(client).status_code == 403
    remote.assert_not_called()


def test_legacy_handoff_without_identity_retires_a_live_tab(desktop, remote):
    handoff(desktop)
    token = mint(desktop).json()["token"]
    remote.reset_mock()
    assert desktop.put(HANDOFF, headers=MAIN, json={"value": "legacy"}).status_code == 200
    assert desktop.post(f"{BASE}/v1/messages", headers=agent_headers(token)).status_code == 403
    remote.assert_not_called()


def test_proxy_refuses_an_oversize_body_without_dispatch(desktop, monkeypatch):
    handoff(desktop)
    agent = agent_headers(mint(desktop).json()["token"])
    upstream = AsyncMock(return_value=Response(status_code=200))
    monkeypatch.setattr(coding_anthropic, "forward_anthropic", upstream)
    # Codex's 16 MiB cap does not apply; a Messages request may reach 32 MiB.
    over_codex_cap = desktop.post(f"{BASE}/v1/messages", headers={
        **agent, "Content-Length": str(MAX_INFERENCE_BODY_BYTES + 1),
    })
    assert over_codex_cap.status_code == 200
    upstream.assert_awaited_once()
    upstream.reset_mock()
    response = desktop.post(f"{BASE}/v1/messages", headers={
        **agent, "Content-Length": str(coding_anthropic.MAX_MESSAGES_BODY_BYTES + 1),
    })
    assert response.status_code == 413
    assert response.json()["error"]["type"] == "request_too_large"
    upstream.assert_not_called()


@pytest.mark.parametrize(("event", "status"), [("refresh", 200), ("signout", 403), ("close", 401)])
async def test_decision_is_current_when_the_last_body_chunk_arrives(remote, handoff_held, monkeypatch, event, status):
    grant = anthropic_grant.desktop_grant
    runtime_credential.set_minds_credential("first")
    grant.handoff(account_id="rostered", active_org="staff")
    token = await grant.mint(session_id=OWNER, task_id="saved-task")
    assert token
    started, finish = asyncio.Event(), asyncio.Event()

    async def receive():
        started.set()
        await finish.wait()
        return {"type": "http.request", "body": b"{}"}

    request = Request({"type": "http", "headers": [(b"authorization", f"Bearer {token}".encode())]}, receive)
    upstream = AsyncMock(return_value=Response(status_code=200))
    monkeypatch.setattr(coding_anthropic, "forward_anthropic", upstream)
    pending = asyncio.create_task(coding_anthropic.messages(request))
    await asyncio.wait_for(started.wait(), timeout=3)
    if event == "refresh":
        runtime_credential.set_minds_credential("second")
        grant.handoff(account_id="rostered", active_org="staff")
    elif event == "signout":
        runtime_credential.clear_minds_credential()
        grant.handoff(account_id=None, active_org=None)
    else:
        grant.close(OWNER)
    finish.set()
    assert (await pending).status_code == status
    if event == "refresh":
        assert upstream.call_args.kwargs["credential"] == "second"
    else:
        upstream.assert_not_called()


async def test_monitor_rechecks_at_five_minutes_then_retries_a_failed_read(remote, monkeypatch):
    grant = anthropic_grant.desktop_grant
    now = 0
    monkeypatch.setattr(anthropic_grant, "monotonic", lambda: now)
    runtime_credential.set_minds_credential("current")
    grant.handoff(account_id="rostered", active_org="staff")
    await grant._pending_read
    assert grant._next_check == 300
    now = 300
    polled = asyncio.Event()

    async def unavailable(*_args):
        polled.set()
        return MindsHubReply(MindsHubAnswer.UNREACHABLE)

    remote.side_effect = unavailable
    monitor = asyncio.create_task(grant.monitor())
    try:
        await asyncio.wait_for(polled.wait(), timeout=3)
        assert grant.state == "retrying"
        assert grant._next_check == now + anthropic_grant.RETRY_INTERVAL
        remote.side_effect = None
        remote.return_value = auth_reply(False, reason="not_permitted")
        now = grant._next_check
        assert grant._wake is not None
        grant._wake.set()
        async with asyncio.timeout(3):
            while grant.state == "retrying":
                await asyncio.sleep(0)
        assert grant.state == "hidden"
    finally:
        monitor.cancel()
        with pytest.raises(asyncio.CancelledError):
            await monitor


async def test_stale_read_after_sign_out_cannot_grant_and_close_cancels_pending_mint(remote):
    grant = anthropic_grant.desktop_grant
    runtime_credential.set_minds_credential("test-credential")
    grant.handoff(account_id="rostered", active_org="staff")
    await grant._pending_read
    started, finish = asyncio.Event(), asyncio.Event()

    async def slow_reply(*_args):
        started.set()
        await finish.wait()
        return auth_reply()

    remote.side_effect = slow_reply
    mint_task = asyncio.create_task(grant.mint(session_id=OWNER, task_id="saved-task"))
    await started.wait()
    grant.close(OWNER)
    finish.set()
    assert await mint_task is None
    started.clear()
    finish.clear()
    read = asyncio.create_task(grant.check())
    await started.wait()
    runtime_credential.clear_minds_credential()
    grant.handoff(account_id=None, active_org=None)
    finish.set()
    assert not await read
    assert grant.state == "hidden"


def grant_for(client, session_id=OWNER):
    return client.get(f"{BASE}/grant", headers=MAIN, params={"session_id": session_id}).json()


def test_a_retried_mint_replaces_the_tabs_earlier_token(desktop, monkeypatch):
    handoff(desktop)
    first = mint(desktop).json()["token"]
    second = mint(desktop).json()["token"]
    monkeypatch.setattr(coding_anthropic, "forward_anthropic", AsyncMock(return_value=Response(status_code=200)))
    replaced = desktop.post(f"{BASE}/v1/messages", headers=agent_headers(first))
    assert replaced.status_code == 401
    assert replaced.json()["error"]["type"] == "authentication_error"
    assert desktop.post(f"{BASE}/v1/messages", headers=agent_headers(second)).status_code == 200


def test_refusals_use_anthropics_error_envelope(desktop, remote):
    handoff(desktop)
    agent = agent_headers(mint(desktop).json()["token"])
    remote.return_value = auth_reply(False, reason="not_permitted")
    refused_mint = mint(desktop, OTHER)
    refused_turn = desktop.post(f"{BASE}/v1/messages", headers=agent)
    for refused in (refused_mint, refused_turn):
        assert refused.status_code == 403
        body = refused.json()
        assert body == {
            "type": "error", "error": {"type": "permission_error", "message": body["error"]["message"]},
            "request_id": refused.headers["request-id"],
        }
        assert body["error"]["message"]


@pytest.mark.parametrize("answer", [
    auth_reply(False, reason="not_permitted"),
    auth_reply(True, organization="personal"),
    auth_reply(False, organization="personal"),
], ids=["hidden", "wrong_org", "wrong_key_org"])
def test_a_definite_no_revokes_every_tab_and_spares_a_codex_token(desktop, remote, monkeypatch, answer):
    handoff(desktop)
    tabs = [agent_headers(mint(desktop, session).json()["token"]) for session in (OWNER, OTHER)]
    codex = capability_tokens.mint(purpose="inference", session_id=OWNER)
    monkeypatch.setattr(coding_anthropic, "forward_anthropic", AsyncMock(return_value=Response(status_code=200)))
    remote.return_value = answer
    assert not asyncio.run(anthropic_grant.desktop_grant.check())
    assert [desktop.post(f"{BASE}/v1/messages", headers=tab).status_code for tab in tabs] == [403, 403]
    remote.return_value = auth_reply()
    assert asyncio.run(anthropic_grant.desktop_grant.check())
    assert [desktop.post(f"{BASE}/v1/messages", headers=tab).status_code for tab in tabs] == [401, 401]
    assert grant_for(desktop) == grant_for(desktop, OTHER) == {"state": "allowed", "revoked": True, "unknown": False}
    assert capability_tokens.verify(token=codex, purpose="inference") is not None


def test_a_refresh_while_auth_is_unreachable_keeps_a_running_tab(desktop, remote, monkeypatch):
    asked_with = []

    async def forward(*, request, path, body, credential, task_id):
        asked_with.append(credential)
        return Response(status_code=200)

    monkeypatch.setattr(coding_anthropic, "forward_anthropic", forward)
    handoff(desktop, value="access-0")
    agent = agent_headers(mint(desktop).json()["token"])
    remote.return_value = MindsHubReply(MindsHubAnswer.UNREACHABLE)
    handoff(desktop, value="access-1")
    assert remote.call_args.args == ("/entitlements/me/", "access-1")
    assert grant_for(desktop) == {"state": "retrying", "revoked": False, "unknown": False}
    assert desktop.post(f"{BASE}/v1/messages", headers=agent).status_code == 200
    assert asked_with == ["access-1"]
    assert mint(desktop, OTHER).status_code == 403


def test_the_grant_read_tells_a_restarted_sidecar_from_a_retired_tab(desktop, remote, monkeypatch):
    handoff(desktop)
    assert mint(desktop).status_code == 201
    assert grant_for(desktop) == {"state": "allowed", "revoked": False, "unknown": False}
    handoff(desktop, account="another-account")
    assert grant_for(desktop) == {"state": "allowed", "revoked": True, "unknown": False}
    # A restarted sidecar starts with an empty store, and desktop main pushes the credential again.
    monkeypatch.setattr(anthropic_grant, "desktop_grant", anthropic_grant.ClaudeGrant())
    monkeypatch.setattr(capability_tokens, "_records", {})
    handoff(desktop)
    assert grant_for(desktop) == {"state": "allowed", "revoked": True, "unknown": True}
    assert desktop.get(f"{BASE}/grant", headers=MAIN).json() == {"state": "allowed"}


async def test_a_same_identity_refresh_during_a_mint_read_still_mints(desktop_async, remote, monkeypatch):
    grant = anthropic_grant.desktop_grant
    await handoff_async(desktop_async, value="access-0")
    await grant._pending_read
    started, finish = asyncio.Event(), asyncio.Event()
    asked = []

    async def reply(_path, credential):
        asked.append(credential)
        if credential == "access-0":
            started.set()
            await finish.wait()
        return auth_reply()

    remote.side_effect = reply
    minting = asyncio.create_task(desktop_async.post(f"{BASE}/tokens", headers=MAIN, json={
        "sessionId": OWNER, "taskId": "saved-task",
    }))
    await asyncio.wait_for(started.wait(), timeout=3)
    # Desktop main pushes a refreshed access token about every ten minutes.
    await asyncio.wait_for(handoff_async(desktop_async, value="access-1"), timeout=3)
    finish.set()
    response = await minting
    assert response.status_code == 201
    assert asked[0] == "access-0" and asked[-1] == "access-1"
    forward = AsyncMock(return_value=Response(status_code=200))
    monkeypatch.setattr(coding_anthropic, "forward_anthropic", forward)
    turn = await desktop_async.post(f"{BASE}/v1/messages", headers=agent_headers(response.json()["token"]))
    assert turn.status_code == 200
    assert forward.call_args.kwargs["credential"] == "access-1"


async def test_a_slow_same_identity_refresh_keeps_the_grant_allowed(desktop_async, remote):
    grant = anthropic_grant.desktop_grant
    await handoff_async(desktop_async, value="access-0")
    await grant._pending_read
    started, finish = asyncio.Event(), asyncio.Event()

    async def slow(*_args):
        started.set()
        await finish.wait()
        return auth_reply()

    remote.side_effect = slow
    # The push returns while auth has not answered.
    await asyncio.wait_for(handoff_async(desktop_async, value="access-1"), timeout=3)
    await asyncio.wait_for(started.wait(), timeout=3)
    assert (await desktop_async.get(f"{BASE}/grant", headers=MAIN)).json() == {"state": "allowed"}
    finish.set()
    await grant._pending_read
    assert remote.call_args.args == ("/entitlements/me/", "access-1")
    assert (await desktop_async.get(f"{BASE}/grant", headers=MAIN)).json() == {"state": "allowed"}


async def test_a_handoff_wakes_the_running_monitor_for_a_single_read(remote):
    grant = anthropic_grant.desktop_grant
    monitor = asyncio.create_task(grant.monitor())
    try:
        await until(lambda: grant._wake is not None)
        runtime_credential.set_minds_credential("current")
        grant.handoff(account_id="rostered", active_org="staff")
        assert grant._pending_read is None
        await until(lambda: grant.state == "allowed")
        for _ in range(20):
            await asyncio.sleep(0)
        assert remote.await_count == 1
    finally:
        monitor.cancel()
        with pytest.raises(asyncio.CancelledError):
            await monitor


async def test_failed_reads_back_off_to_five_minutes_until_a_definite_answer(remote, monkeypatch):
    grant = anthropic_grant.desktop_grant
    now = 1000.0
    monkeypatch.setattr(anthropic_grant, "monotonic", lambda: now)
    runtime_credential.set_minds_credential("current")
    remote.return_value = MindsHubReply(MindsHubAnswer.THROTTLED)
    grant.handoff(account_id="rostered", active_org="staff")
    await grant._pending_read
    delays = [grant._next_check - now]
    for _ in range(6):
        assert not await grant.check()
        delays.append(grant._next_check - now)
    assert delays == [15, 30, 60, 120, 240, 300, 300]
    remote.return_value = auth_reply()
    assert await grant.check()
    assert grant._next_check - now == anthropic_grant.CHECK_INTERVAL
    remote.return_value = MindsHubReply(MindsHubAnswer.REFUSED, status_code=401)
    assert not await grant.check()
    assert grant._next_check - now == anthropic_grant.RETRY_INTERVAL


def test_an_unexpected_read_error_is_a_failed_read(desktop, remote, caplog):
    handoff(desktop, value="fixture-credential")
    remote.side_effect = RecursionError("maximum recursion depth exceeded")
    assert mint(desktop).status_code == 403
    assert desktop.get(f"{BASE}/grant", headers=MAIN).json() == {"state": "retrying"}
    assert "RecursionError" in caplog.text
    assert "fixture-credential" not in caplog.text


async def test_the_monitor_survives_an_unexpected_error_and_still_stops_on_cancel(remote, monkeypatch):
    grant = anthropic_grant.desktop_grant
    now = 0.0
    monkeypatch.setattr(anthropic_grant, "monotonic", lambda: now)
    calls = []

    async def check():
        calls.append(now)
        if len(calls) == 1:
            raise RuntimeError("unexpected")
        return await anthropic_grant.ClaudeGrant.check(grant)

    monkeypatch.setattr(grant, "check", check)
    monitor = asyncio.create_task(grant.monitor())
    try:
        await until(lambda: grant._wake is not None)
        runtime_credential.set_minds_credential("current")
        grant.handoff(account_id="rostered", active_org="staff")
        await until(lambda: grant._next_check == anthropic_grant.RETRY_INTERVAL)
        assert grant.state == "hidden"
        now = grant._next_check
        grant._wake.set()
        await until(lambda: grant.state == "allowed")
        assert calls == [0.0, anthropic_grant.RETRY_INTERVAL]
    finally:
        monitor.cancel()
        with pytest.raises(asyncio.CancelledError):
            await monitor
