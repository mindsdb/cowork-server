"""The desktop Claude token bills its signed-in organization through the local Messages routes."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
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
from cowork.coding import anthropic_access, anthropic_proxy
from cowork.coding.inference_proxy import MAX_INFERENCE_BODY_BYTES
from cowork.common.settings import runtime_credential
from cowork.common.settings.app_settings import get_app_settings
from tests._launch_handoff import PROOF, TOKEN

BASE = "/api/v1/coding/anthropic"
HANDOFF = "/api/v1/runtime-credential/minds"
MAIN = {"Authorization": f"Bearer {TOKEN}", app_secret.WINDOW_PROOF_HEADER: PROOF}
OWNER, OTHER = str(uuid4()), str(uuid4())


def turn_key(value, org="team", *, minutes=60):
    return runtime_credential.InferenceKey(
        value=value, instance_id="test-instance", organization_id=org,
        expires_at=datetime.now(UTC) + timedelta(minutes=minutes),
    )


@pytest.fixture(autouse=True)
def isolated_access(monkeypatch):
    monkeypatch.setattr(anthropic_access, "desktop_access", anthropic_access.ClaudeAccess())
    monkeypatch.setattr(capability_tokens, "_records", {})
    monkeypatch.setattr(capability_tokens, "_known_anthropic_sessions", set())
    monkeypatch.setattr(capability_tokens, "_pending_anthropic_closes", {})
    for field in ("_minds_credential", "_minds_account_id", "_inference_key", "_organization_id"):
        monkeypatch.setattr(runtime_credential, field, None)
    monkeypatch.setattr(credential_endpoint, "refresh_inference_key", lambda *_: None)
    monkeypatch.setattr(credential_endpoint, "revoke_all_inference_keys", lambda *_: None)


@pytest.fixture
def desktop(handoff_held, tmp_path, monkeypatch):
    from cowork.server import create_app

    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    get_app_settings.cache_clear()
    client = TestClient(create_app(), base_url="http://127.0.0.1:26866", client=("127.0.0.1", 4555))
    try:
        yield client
    finally:
        client.close()
        get_app_settings.cache_clear()


def handoff(client, value="mdb_fixture", *, account="tester", org="team", pin=None):
    response = client.put(HANDOFF, headers=MAIN, json={
        "value": value, "accountId": account, "activeOrganizationId": org, "organizationId": pin,
    })
    assert response.status_code == 200


def mint(client, session_id=OWNER, headers=None):
    return client.post(f"{BASE}/tokens", headers=MAIN if headers is None else headers,
                       json={"sessionId": session_id, "taskId": "saved-task"})


def agent_headers(token):
    return {"Authorization": f"Bearer {token}"}


def token_status(client):
    response = client.get(f"{BASE}/tokens/{OWNER}", headers=MAIN)
    assert response.status_code == 200
    return response.json()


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
    assert desktop.get(f"{BASE}/tokens/{OWNER}", headers=agent_headers(token)).status_code == 401
    assert desktop.post(f"{BASE}/v1/messages/extra", headers=agent_headers(token)).status_code == 401
    assert desktop.delete(f"{BASE}/tokens/{OWNER}", headers=MAIN).status_code == 204
    assert desktop.post(f"{BASE}/v1/messages", headers=agent_headers(token)).status_code == 401
    assert capability_tokens.verify(token=codex, purpose="inference") is not None
    monkeypatch.setattr(coding_anthropic, "forward_anthropic", AsyncMock(return_value=Response(status_code=200)))
    assert desktop.post(f"{BASE}/v1/messages", headers=agent_headers(other)).status_code == 200
    assert desktop.delete(f"{BASE}/tokens/{OWNER}", headers=MAIN).status_code == 204


def test_desktop_main_alone_can_issue_and_close(desktop):
    handoff(desktop)
    bearer_only = agent_headers(TOKEN)
    assert mint(desktop, headers=bearer_only).status_code == 403
    assert desktop.delete(f"{BASE}/tokens/{OWNER}", headers=bearer_only).status_code == 403
    assert mint(desktop, headers={}).status_code == 401
    assert desktop.delete(f"{BASE}/tokens/{OWNER}", headers={}).status_code == 401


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


def test_a_retried_mint_replaces_the_tabs_earlier_token(desktop, monkeypatch):
    handoff(desktop)
    first = mint(desktop).json()["token"]
    second = mint(desktop).json()["token"]
    monkeypatch.setattr(coding_anthropic, "forward_anthropic", AsyncMock(return_value=Response(status_code=200)))
    replaced = desktop.post(f"{BASE}/v1/messages", headers=agent_headers(first))
    assert replaced.status_code == 401
    assert replaced.json()["error"]["type"] == "authentication_error"
    assert desktop.post(f"{BASE}/v1/messages", headers=agent_headers(second)).status_code == 200



@pytest.mark.parametrize("path", ["v1/messages", "v1/messages/count_tokens"])
@pytest.mark.parametrize("saved", [False, True], ids=["pinned-turn-key", "saved-key"])
def test_the_proxy_forwards_the_billing_credential_on_each_request(desktop, monkeypatch, path, saved):
    upstream = httpx.Response(200, json={"model": "fixture"})
    sender = AsyncMock(return_value=upstream)
    monkeypatch.setattr(anthropic_proxy, "_inference_client", lambda: AsyncMock(send=sender))
    if saved:
        handoff(desktop)
        expected = "mdb_fixture"
    else:
        handoff(desktop, "fixture-session", pin="team")
        expected = "turn-key-1"
        runtime_credential.set_inference_key(turn_key(expected))
    headers = agent_headers(mint(desktop).json()["token"])
    assert desktop.post(f"{BASE}/{path}", headers=headers, json={}).status_code == 200
    request = sender.await_args.args[0]
    assert request.headers["authorization"] == f"Bearer {expected}"
    assert request.headers["langfuse-session-id"] == "saved-task"
    if not saved:
        handoff(desktop, "refreshed-session", pin="team")
        runtime_credential.set_inference_key(turn_key("turn-key-2"))
        assert desktop.post(f"{BASE}/{path}", headers=headers, json={}).status_code == 200
        assert sender.await_args.args[0].headers["authorization"] == "Bearer turn-key-2"


@pytest.mark.parametrize(("org", "key"), [
    (None, None), ("team", None), ("team", turn_key("expired", minutes=-1)),
    ("team", turn_key("wrong-org", org="another")), ("another", turn_key("wrong-org", org="another")),
])
def test_missing_or_unpinned_key_refuses_mint_and_request(desktop, monkeypatch, org, key):
    handoff(desktop, "fixture-session", pin="team")
    runtime_credential.set_inference_key(turn_key("first"))
    headers = agent_headers(mint(desktop).json()["token"])
    runtime_credential.set_organization(org)
    runtime_credential.set_inference_key(key)
    upstream = AsyncMock()
    monkeypatch.setattr(coding_anthropic, "forward_anthropic", upstream)
    for refused in (mint(desktop, OTHER), desktop.post(f"{BASE}/v1/messages", headers=headers)):
        assert refused.status_code == 403
        assert refused.json() == {
            "type": "error", "error": {"type": "permission_error", "message": runtime_credential.missing_minds_key_message()},
            "request_id": refused.headers["request-id"],
        }
    upstream.assert_not_awaited()


@pytest.mark.parametrize("change", ["sign-out", "account", "organization", "saved-key"])
def test_returning_to_the_same_sign_in_does_not_revive_a_token(desktop, change):
    assert token_status(desktop) == {"revoked": True, "unknown": True}
    handoff(desktop)
    headers = agent_headers(mint(desktop).json()["token"])
    assert token_status(desktop) == {"revoked": False, "unknown": False}
    if change == "sign-out":
        handoff(desktop, "", account=None, org=None)
        assert mint(desktop).status_code == 403
    elif change == "account":
        handoff(desktop, account="second")
    elif change == "organization":
        handoff(desktop, org="second")
    else:
        handoff(desktop, "mdb_replacement")
    for back in (False, True):
        if back:
            handoff(desktop)
        assert token_status(desktop) == {"revoked": True, "unknown": False}
        assert desktop.post(f"{BASE}/v1/messages", headers=headers).status_code == 401


def test_a_server_launched_without_desktop_main_cannot_mint(nothing_held):
    from cowork.server import create_app

    client = TestClient(create_app(), base_url="http://127.0.0.1:26866", client=("127.0.0.1", 4555))
    try:
        assert mint(client).status_code == 403
    finally:
        client.close()


@pytest.mark.parametrize(("event", "status"), [("refresh", 200), ("signout", 401), ("close", 401)])
async def test_decision_is_current_when_the_last_body_chunk_arrives(handoff_held, monkeypatch, event, status):
    access = anthropic_access.desktop_access
    runtime_credential.set_minds_credential("first")
    runtime_credential.set_organization("staff")
    runtime_credential.set_inference_key(turn_key("first-turn", org="staff"))
    access.handoff(account_id="tester", active_org="staff", key_changed=False)
    token = capability_tokens.mint(session_id=OWNER, purpose="inference", anthropic_tab=access.tab("saved-task"))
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
        runtime_credential.set_inference_key(turn_key("second-turn", org="staff"))
        access.handoff(account_id="tester", active_org="staff", key_changed=False)
    elif event == "signout":
        runtime_credential.clear_minds_credential()
        access.handoff(account_id=None, active_org=None, key_changed=False)
    else:
        capability_tokens.revoke_anthropic_tab(session_id=OWNER)
    finish.set()
    assert (await pending).status_code == status
    if event == "refresh":
        assert upstream.call_args.kwargs["credential"] == "second-turn"
    else:
        upstream.assert_not_called()


def test_closed_standalone_sessions_leave_no_token_history(desktop):
    handoff(desktop)
    for _ in range(3):
        session_id = str(uuid4())
        token = mint(desktop, session_id).json()["token"]
        close = f"{BASE}/tokens/{session_id}?standalone=true"
        assert desktop.delete(close, headers=MAIN).status_code == 204
        assert desktop.delete(close, headers=MAIN).status_code == 204
        assert desktop.post(f"{BASE}/v1/messages", headers=agent_headers(token)).status_code == 401
    assert not capability_tokens._records
    assert not capability_tokens._known_anthropic_sessions
    assert not capability_tokens._pending_anthropic_closes


def test_a_delayed_close_leaves_the_restored_tab_live(desktop):
    handoff(desktop)
    first = mint(desktop).json()["token"]
    second = mint(desktop).json()["token"]

    def close(token):
        digest = capability_tokens.token_digest(token=token).hex()
        return desktop.delete(f"{BASE}/tokens/{OWNER}", headers={**MAIN, "If-Match": f'"{digest}"'})

    assert close(first).status_code == 412
    assert token_status(desktop) == {"unknown": False, "revoked": False}
    assert close(second).status_code == 204
    assert token_status(desktop) == {"unknown": True, "revoked": True}


def _mock_turn_key_service(monkeypatch, post):
    # Use the real handoff and turn-key refresh, substituting only the external calls.
    from cowork.services import inference_key

    monkeypatch.setattr(credential_endpoint, "refresh_inference_key", inference_key.refresh_inference_key)
    monkeypatch.setattr(inference_key, "desktop_workspace_pick", lambda: None)
    monkeypatch.setattr(inference_key, "_post", post)
    monkeypatch.setattr(inference_key, "_installed", {})
    monkeypatch.setattr(inference_key, "_reset_retry_backoff", lambda: None)
    monkeypatch.setattr(inference_key, "_revoke_instance", lambda *_: None)
    monkeypatch.setattr(credential_endpoint, "_send_due_build_turns", lambda: None)


def _turn_key_response(status, payload):
    return httpx.Response(status, json=payload, request=httpx.Request("POST", "https://fixture.invalid/turn-keys/"))


def _new_tabs_refused(client):
    assert mint(client, OTHER).status_code == 403
    registered = client.put(f"/api/v1/factory/sessions/{OTHER}/tokens", headers=MAIN,
                            json={"inference": "0" * 64})
    assert registered.status_code == 403
    assert registered.json()["detail"] == runtime_credential.missing_minds_key_message()


def test_a_second_account_in_the_same_org_requires_its_own_turn_key(desktop, monkeypatch):
    posted = []
    grant_new = False

    def respond(_body, token, _deadline):
        posted.append(token)
        if token == "second-session" and not grant_new:
            return _turn_key_response(403, {"code": "permission_denied"})
        return _turn_key_response(200, {"key": "first-turn" if token.startswith("first") else "second-turn"})

    _mock_turn_key_service(monkeypatch, respond)
    handoff(desktop, "first-session", account="first", pin="team")
    old = agent_headers(mint(desktop).json()["token"])
    handoff(desktop, "first-refreshed", account="first", pin="team")
    assert posted == ["first-session"]
    assert runtime_credential.get_inference_credential() == "first-turn"
    handoff(desktop, "second-session", account="second", pin="team")
    assert posted == ["first-session", "second-session"]
    assert runtime_credential.get_inference_credential() is None
    _new_tabs_refused(desktop)
    assert desktop.post(f"{BASE}/v1/messages", headers=old).status_code == 401
    grant_new = True
    handoff(desktop, "second-session", account="second", pin="team")
    assert runtime_credential.get_inference_credential() == "second-turn"
    assert mint(desktop, OTHER).status_code == 201


def test_an_old_accounts_delayed_mint_cannot_install_after_the_same_org_handoff(desktop, monkeypatch):
    from cowork.services import inference_key

    first_mint = threading.Event()
    release_first = threading.Event()
    second_handoff = threading.Event()

    def respond(_body, token, _deadline):
        if token == "first-session":
            first_mint.set()
            assert release_first.wait(5)
            return _turn_key_response(200, {"key": "late-first-turn"})
        return _turn_key_response(403, {"code": "permission_denied"})

    _mock_turn_key_service(monkeypatch, respond)

    def refresh(token, org):
        if token == "second-session":
            second_handoff.set()
        inference_key.refresh_inference_key(token, org)

    revoked = Mock()
    monkeypatch.setattr(inference_key, "_revoke_instance", revoked)
    monkeypatch.setattr(credential_endpoint, "refresh_inference_key", refresh)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(handoff, desktop, "first-session", account="first", pin="team")
        try:
            assert first_mint.wait(5)
            second = pool.submit(handoff, desktop, "second-session", account="second", pin="team")
            assert second_handoff.wait(5)
            _new_tabs_refused(desktop)
        finally:
            release_first.set()
        first.result(timeout=5)
        second.result(timeout=5)
    revoked.assert_called_once()
    assert revoked.call_args.args[0] == "first-session"
    assert runtime_credential.get_inference_credential() is None
    _new_tabs_refused(desktop)
