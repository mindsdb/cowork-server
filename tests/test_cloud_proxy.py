"""The desktop's pass-through to the person's Cowork Cloud (ENG-4938).

Each test sends a request to ``/api/v1/cloud/...`` and checks what reached the
cloud, through a real ``httpx.AsyncClient`` on a mock transport.
"""

from __future__ import annotations

import base64
import gzip
import json

import httpx
import pytest
from fastapi.testclient import TestClient

import cowork.services.cloud_proxy as cloud_proxy
from cowork.common.settings import runtime_credential
from cowork.server import create_app

client = TestClient(create_app(), client=("127.0.0.1", 40000))
STAGING_ORIGIN = "https://api.staging.mindshub.ai"
STAGING_CLOUD = "https://cowork.staging.mindshub.ai/api/v1"


ORG_ID = "0b6a3c1e-5d2f-4a8b-9c7d-1e2f3a4b5c6d"


def _b64(value: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(value).encode()).rstrip(b"=").decode()


def _jwt(claims: dict | None = None) -> str:
    claims = {"sub": "u", "activate_organization": {"id": ORG_ID}} if claims is None else claims
    return f"{_b64({'alg': 'RS256', 'typ': 'JWT'})}.{_b64(claims)}.sig"


SESSION = _jwt()


async def _streamed(body: bytes):
    yield body


class _Cloud:
    """A mock Cowork Cloud: records each request and answers with a fresh copy
    of ``response``, its body as a stream, as a real transport returns it
    (MockTransport marks a bytes body already read)."""

    def __init__(self):
        self.response = httpx.Response(200, json={"items": []})
        # Bytes sent as they are, for a body the cloud compressed.
        self.raw_body: bytes | None = None
        self.requests: list[httpx.Request] = []
        self.bodies: list[bytes] = []

    async def handler(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(await request.aread())
        self.requests.append(request)
        template = self.response
        headers = {k: v for k, v in template.headers.items() if k.lower() != "content-length"}
        content = template.content if self.raw_body is None else self.raw_body
        return httpx.Response(template.status_code, headers=headers, content=_streamed(content))


@pytest.fixture
def cloud(monkeypatch):
    fake = _Cloud()
    http = httpx.AsyncClient(transport=httpx.MockTransport(fake.handler))
    monkeypatch.setattr(cloud_proxy, "get_proxy_client", lambda: http)
    monkeypatch.setattr(cloud_proxy, "desktop_minds_api_origin", lambda: STAGING_ORIGIN)
    monkeypatch.setattr(runtime_credential, "get_minds_credential", lambda: SESSION)
    return fake


@pytest.mark.parametrize(
    ("origin", "expected"),
    [
        ("https://api.mindshub.ai", "https://cowork.mindshub.ai/api/v1"),
        ("https://api.staging.mindshub.ai", "https://cowork.staging.mindshub.ai/api/v1"),
        ("https://api-pr-42.dev.mindshub.ai", "https://cowork-pr-42.dev.mindshub.ai/api/v1"),
        (None, None),
        ("https://private.example", None),
        ("http://api.staging.mindshub.ai", None),
        ("https://api.staging.mindshub.ai.evil.example", None),
        ("https://auth.staging.mindshub.ai", None),
        ("https://api.staging.mindshub.ai:8443", None),
    ],
)
def test_cloud_base_follows_only_the_launched_mindshub_api_origin(monkeypatch, origin, expected):
    monkeypatch.setattr(cloud_proxy, "desktop_minds_api_origin", lambda: origin)
    assert cloud_proxy.cloud_api_base() == expected


def test_get_forwards_as_the_person_to_the_fixed_cloud(cloud):
    r = client.get("/api/v1/cloud/schedules/?limit=5")

    assert r.status_code == 200
    assert r.json() == {"items": []}
    sent = cloud.requests[-1]
    assert str(sent.url) == f"{STAGING_CLOUD}/schedules/?limit=5"
    assert sent.headers["authorization"] == f"Bearer {SESSION}"
    # The cloud fences a session's requests by the org they expect (426 without one).
    assert sent.headers["x-cowork-expected-organization-id"] == ORG_ID


def test_a_compressed_cloud_answer_reaches_the_app_readable(cloud):
    body = json.dumps({"schedules": [{"id": "s1"}]}).encode()
    cloud.response = httpx.Response(200, headers={"Content-Type": "application/json", "Content-Encoding": "gzip"})
    cloud.raw_body = gzip.compress(body)

    r = client.get("/api/v1/cloud/schedules/")

    assert r.status_code == 200
    assert "content-encoding" not in r.headers
    assert r.json() == {"schedules": [{"id": "s1"}]}


def test_a_token_naming_no_org_sends_no_expected_org(cloud, monkeypatch):
    monkeypatch.setattr(runtime_credential, "get_minds_credential", lambda: _jwt({"sub": "u"}))

    client.get("/api/v1/cloud/schedules/")

    assert "x-cowork-expected-organization-id" not in cloud.requests[-1].headers


def test_the_cloud_reload_instruction_never_reaches_the_window(cloud):
    cloud.response = httpx.Response(200, json={}, headers={"X-Cowork-Organization-Reload": "required"})

    r = client.get("/api/v1/cloud/schedules/")

    assert "x-cowork-organization-reload" not in r.headers


def test_the_cloud_model_picker_is_reachable(cloud):
    r = client.get("/api/v1/cloud/settings/recommended-models?role=planning")

    assert r.status_code == 200
    assert str(cloud.requests[-1].url) == f"{STAGING_CLOUD}/settings/recommended-models?role=planning"


def test_post_body_streams_through(cloud):
    r = client.post("/api/v1/cloud/connectors/datasources/", json={"engine": "postgres"})

    assert r.status_code == 200
    assert cloud.requests[-1].method == "POST"
    assert json.loads(cloud.bodies[-1]) == {"engine": "postgres"}
    assert cloud.requests[-1].headers["content-type"] == "application/json"


def test_only_listed_request_headers_go_upstream(cloud):
    client.get(
        "/api/v1/cloud/artifacts/",
        headers={
            "Accept": "application/json",
            "Cookie": "session=abc",
            "X-MindsHub-Authorization": "Bearer someone-else",
            "X-Cowork-Window-Proof": "proof",
            "X-Cowork-App-Secret": "secret",
        },
    )

    sent = cloud.requests[-1].headers
    assert sent["accept"] == "application/json"
    assert sent["authorization"] == f"Bearer {SESSION}"
    for name in ("cookie", "x-mindshub-authorization", "x-cowork-window-proof", "x-cowork-app-secret"):
        assert name not in sent


def test_cloud_cookies_and_cors_never_come_back(cloud):
    cloud.response = httpx.Response(
        200,
        json={},
        headers={"set-cookie": "cloud=1", "access-control-allow-origin": "https://cowork.staging.mindshub.ai"},
    )

    r = client.get("/api/v1/cloud/projects/")

    assert "set-cookie" not in r.headers
    assert r.headers.get("access-control-allow-origin") != "https://cowork.staging.mindshub.ai"


def test_event_stream_passes_through_unbuffered_with_the_ingress_accept(cloud):
    cloud.response = httpx.Response(
        200, content=b"event: a\ndata: 1\n\n", headers={"content-type": "text/event-stream"}
    )

    with client.stream("GET", "/api/v1/cloud/responses/tail", headers={"Accept": "text/event-stream"}) as r:
        assert r.status_code == 200
        assert "text/event-stream" in r.headers["content-type"]
        assert b"".join(r.iter_raw()) == b"event: a\ndata: 1\n\n"
    # */* so the cloud ingress's auth check negotiates JSON instead of 406.
    assert cloud.requests[-1].headers["accept"] == "text/event-stream, */*"


@pytest.mark.parametrize(
    "path",
    [
        "settings/",
        "settings/providers",
        "settings/recommended-models-extra",
        "publish/",
        "cloud/schedules/",
        "connectors/oauth/start",
        "connectors",
        "schedules/../settings",
        "schedules/%2e%2e/settings",
        "schedules//x",
        "schedules/a%5Cb",
        "https:/evil.example/schedules",
    ],
)
def test_unlisted_and_escaping_paths_never_reach_the_cloud(cloud, path):
    r = client.get(f"/api/v1/cloud/{path}")

    assert r.status_code == 404
    assert cloud.requests == []


@pytest.mark.parametrize("held", [None, "", "mdb_typed_in_key", "not-a-jwt"])
def test_only_a_signed_in_session_is_forwarded(cloud, monkeypatch, held):
    monkeypatch.setattr(runtime_credential, "get_minds_credential", lambda: held)

    r = client.get("/api/v1/cloud/schedules/")

    assert r.status_code == 409
    assert r.json()["detail"]["code"] == "cloud_sign_in_required"
    assert cloud.requests == []


def test_no_cloud_without_a_mindshub_launch(cloud, monkeypatch):
    monkeypatch.setattr(cloud_proxy, "desktop_minds_api_origin", lambda: None)

    r = client.get("/api/v1/cloud/schedules/")

    assert r.status_code == 404
    assert r.json()["detail"]["code"] == "cloud_unavailable"
    assert cloud.requests == []


def test_cloud_origin_is_the_web_app_of_the_launched_api(monkeypatch):
    monkeypatch.setattr(cloud_proxy, "desktop_minds_api_origin", lambda: STAGING_ORIGIN)

    r = client.get("/api/v1/cloud-origin/")

    assert r.status_code == 200
    assert r.json() == {"webOrigin": "https://cowork.staging.mindshub.ai"}


def test_no_cloud_origin_without_a_mindshub_launch(monkeypatch):
    monkeypatch.setattr(cloud_proxy, "desktop_minds_api_origin", lambda: None)

    r = client.get("/api/v1/cloud-origin/")

    assert r.status_code == 404
    assert r.json()["detail"]["code"] == "cloud_unavailable"


def test_cloud_refusing_the_session_is_not_a_local_401(cloud):
    cloud.response = httpx.Response(401, text="<html>401</html>")

    r = client.get("/api/v1/cloud/schedules/")

    assert r.status_code == 409
    assert r.json()["detail"]["code"] == "cloud_sign_in_required"


def test_unreachable_cloud_is_a_502(monkeypatch):
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    http = httpx.AsyncClient(transport=httpx.MockTransport(refuse))
    monkeypatch.setattr(cloud_proxy, "get_proxy_client", lambda: http)
    monkeypatch.setattr(cloud_proxy, "desktop_minds_api_origin", lambda: STAGING_ORIGIN)
    monkeypatch.setattr(runtime_credential, "get_minds_credential", lambda: SESSION)

    assert client.get("/api/v1/cloud/schedules/").status_code == 502


def test_refused_from_off_the_machine(cloud):
    remote = TestClient(create_app(), client=("10.1.2.3", 40000))

    assert remote.get("/api/v1/cloud/schedules/").status_code == 403
    assert cloud.requests == []


def test_refused_in_org_mode(cloud, monkeypatch):
    from cowork.common.settings.app_settings import get_app_settings

    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()
    try:
        r = client.get("/api/v1/cloud/schedules/")
    finally:
        monkeypatch.delenv("COWORK_TENANCY_MODE")
        get_app_settings.cache_clear()

    assert r.status_code in (401, 403, 404)
    assert cloud.requests == []
