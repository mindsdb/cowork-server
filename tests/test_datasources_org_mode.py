"""The datasource management routes are relays and nothing else.

Every case runs with the local credential paths booby-trapped: if a handler
stages a submission, builds a probe or opens a vault, the spy raises and the
test fails. That has to hold on the error paths too, which is where a
fallback would hide.
"""
from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from cowork.server import create_app

BEARER = "Bearer sentinel-caller-credential"
PASSWORD = "s3ntinel-p4ssw0rd-do-not-echo"

MEMBER_HEADERS = {
    "X-User-Id": "11111111-1111-4111-8111-111111111111",
    "X-Organization-Id": "22222222-2222-4222-8222-222222222222",
}
AUTH_HEADERS = {**MEMBER_HEADERS, "Authorization": BEARER}

#: Shaped like auth's DatasourceConnectionResponseSerializer.
CONNECTION = {
    "id": 7,
    "connector_id": "postgres",
    "method": "host-port",
    "name": "prod reporting",
    "status": "pending",
    "credential_version": 1,
    "revision": 6,
    "host_masked": "db***om",
    "port": 5432,
    "database": "appdb",
    "username": "dbuser",
    "tls_mode": "system",
    "validation_error": None,
    "created_at": "2026-09-17T10:00:00Z",
    "updated_at": "2026-09-17T10:00:00Z",
}

NOBODY = {"org_allowed": False, "allowed_team_ids": [], "allowed_user_ids": []}
EVERYONE = {"org_allowed": True, "allowed_team_ids": [], "allowed_user_ids": []}

#: Shaped like auth's DatasourceSharingResponseSerializer.
SHARE_ANSWER = {
    "id": 7,
    "name": "Sales warehouse",
    "description": "",
    "managed_by": "person",
    "revision": 7,
    "org_allowed": True,
    "allowed_team_ids": [],
    "allowed_user_ids": [],
    "access_version": 2,
}

#: Shaped like auth's DatasourceSharedItemSerializer.
SHARED_ITEM = {
    "id": 69,
    "connector_id": "postgres",
    "name": "Sales warehouse",
    "description": "the team's",
    "status": "verified",
    "audience": EVERYONE,
    "editable": False,
}

ABILITY = {"can_share": True, "shares_to_admins": False, "members_can_share": True}


def _session_jwt(subject: str) -> str:
    """A credential shaped like a Keycloak session JWT (cowork.principal.is_session_jwt)."""
    import base64

    def part(value: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(value).encode()).rstrip(b"=").decode()

    return f"{part({'alg': 'RS256', 'typ': 'JWT'})}.{part({'sub': subject})}.c2lnbmF0dXJl"


# The web app names the organization it expects beside a session.
SESSION_HEADERS = {
    **MEMBER_HEADERS,
    "Authorization": f"Bearer {_session_jwt('member')}",
    "X-Cowork-Expected-Organization-Id": MEMBER_HEADERS["X-Organization-Id"],
}

CREATE_BODY = {
    "connector_id": "postgres",
    "method": "host-port",
    "name": "prod reporting",
    "host": "db.example.com",
    "port": 5432,
    "database": "appdb",
    "username": "dbuser",
    "password": PASSWORD,
}


@pytest.fixture(autouse=True)
def _reset_app_settings():
    from cowork.common.settings.app_settings import get_app_settings

    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


@pytest.fixture(autouse=True)
def forbid_local_paths(monkeypatch):
    """Booby-trap every local credential path these routes must never reach."""
    from anton.core.datasources import data_vault
    from cowork.handlers import probe as probe_module
    from cowork.services.connectors import connections as connections_module
    from cowork.services.connectors import persist as persist_module
    from cowork.services.connectors.submissions import store

    def forbidden(name):
        def _raise(*args, **kwargs):
            raise AssertionError(f"a cloud datasource route reached the local path {name}")

        return _raise

    monkeypatch.setattr(store, "stage", forbidden("store.stage"))
    monkeypatch.setattr(persist_module, "vault_for_scope", forbidden("persist.vault_for_scope"))
    monkeypatch.setattr(probe_module, "vault_for_scope", forbidden("probe.vault_for_scope"))
    monkeypatch.setattr(probe_module, "CredentialProbe", forbidden("CredentialProbe"))
    monkeypatch.setattr(data_vault.LocalDataVault, "__init__", forbidden("LocalDataVault"))
    monkeypatch.setattr(connections_module.ConnectionsService, "__init__", forbidden("ConnectionsService"))

    before = set(store._store)
    yield
    assert set(store._store) == before, "a cloud datasource route left something in the staging store"


@pytest.fixture()
def relay(monkeypatch):
    """Record what is relayed and script auth's answer."""
    from cowork.services.connectors.oauth import auth_proxy

    recorded: list[httpx.Request] = []
    scripted: dict = {"status": 200, "body": CONNECTION, "error": None}

    def handle(request: httpx.Request) -> httpx.Response:
        recorded.append(request)
        if scripted["error"]:
            raise scripted["error"]
        if scripted["status"] == 204:
            return httpx.Response(204)
        return httpx.Response(scripted["status"], json=scripted["body"])

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        auth_proxy.httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(handle), **kw),
    )
    return recorded, scripted


ENABLED = '{"manifest_version": 1, "enabled": ["postgres:host-port"]}'


def _org_client(monkeypatch, capabilities: str) -> TestClient:
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    monkeypatch.setenv("AUTH_SERVICE_BASE_URL", "https://auth.example.com")
    monkeypatch.setenv("COWORK_DATASOURCE_CAPABILITIES", capabilities)
    from cowork.common.settings.app_settings import get_app_settings

    get_app_settings.cache_clear()
    return TestClient(create_app())


@pytest.fixture()
def org_client(monkeypatch, adapter_verified_datasources) -> TestClient:
    """A deployment that runs PostgreSQL connections."""
    return _org_client(monkeypatch, ENABLED)


@pytest.fixture()
def default_org_client(monkeypatch, adapter_verified_datasources) -> TestClient:
    """A deployment before anyone enabled a datasource method."""
    return _org_client(monkeypatch, "")


@pytest.fixture()
def local_client(monkeypatch) -> TestClient:
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    from cowork.common.settings.app_settings import get_app_settings

    get_app_settings.cache_clear()
    return TestClient(create_app())


def test_create_forwards_the_callers_bearer_and_the_canonical_payload(org_client, relay):
    recorded, scripted = relay
    scripted["status"] = 201

    res = org_client.post("/api/v1/connectors/datasources/", json=CREATE_BODY, headers=AUTH_HEADERS)

    assert res.status_code == 201
    assert res.json()["id"] == 7
    assert len(recorded) == 1
    sent = recorded[0]
    assert str(sent.url) == "https://auth.example.com/v1/datasources"
    assert sent.headers["authorization"] == BEARER
    body = json.loads(sent.content)
    # Owner and org come from the bearer. Nothing identity-shaped may ride along.
    assert "user_id" not in body and "organization_id" not in body
    assert "user_id" not in str(sent.url) and "organization_id" not in str(sent.url)
    assert body["password"] == PASSWORD
    assert body["tls"] == {"mode": "prefer", "ca_pem": None}


def test_a_dsn_create_relays_structured_fields_and_never_the_dsn(org_client, relay):
    recorded, scripted = relay
    scripted["status"] = 201
    dsn = f"postgres://dbuser:{PASSWORD}@db.example.com:5432/appdb?sslmode=verify-full"

    res = org_client.post(
        "/api/v1/connectors/datasources/",
        json={
            "connector_id": "postgres",
            "method": "host-port",
            "name": "prod reporting",
            "input_mode": "dsn",
            "dsn": dsn,
        },
        headers=AUTH_HEADERS,
    )

    assert res.status_code == 201
    body = json.loads(recorded[0].content)
    assert body["host"] == "db.example.com"
    assert body["database"] == "appdb"
    assert "dsn" not in body
    assert dsn not in recorded[0].content.decode()


def test_an_unknown_driver_option_is_refused_before_anything_is_relayed(org_client, relay):
    recorded, _ = relay

    res = org_client.post(
        "/api/v1/connectors/datasources/",
        json={
            "connector_id": "postgres",
            "method": "host-port",
            "name": "prod reporting",
            "input_mode": "dsn",
            "dsn": f"postgres://dbuser:{PASSWORD}@db.example.com:5432/appdb?options=-c%20x%3D1",
        },
        headers=AUTH_HEADERS,
    )

    assert res.status_code == 400
    assert res.json()["detail"]["code"] == "invalid_connection"
    assert PASSWORD not in res.text
    assert recorded == [], "a rejected connection must not reach auth"


def test_list_unwraps_auths_items_envelope(org_client, relay):
    recorded, scripted = relay
    scripted["body"] = {"items": [CONNECTION]}

    res = org_client.get("/api/v1/connectors/datasources/", headers=AUTH_HEADERS)

    assert res.status_code == 200
    assert isinstance(res.json(), list)
    assert res.json()[0]["id"] == 7
    assert str(recorded[0].url) == "https://auth.example.com/v1/datasources"


def test_detail_edit_delete_and_retry_hit_the_exact_auth_paths(org_client, relay):
    recorded, scripted = relay

    assert org_client.get("/api/v1/connectors/datasources/7", headers=AUTH_HEADERS).status_code == 200

    edit = org_client.patch(
        "/api/v1/connectors/datasources/7",
        json={**CREATE_BODY, "expected_revision": 5},
        headers=AUTH_HEADERS,
    )
    assert edit.status_code == 200
    sent = json.loads(recorded[1].content)
    assert sent["expected_revision"] == 5
    assert "expected_version" not in sent
    assert (edit.json()["revision"], edit.json()["credential_version"]) == (6, 1)

    scripted["status"] = 204
    assert org_client.delete("/api/v1/connectors/datasources/7", headers=AUTH_HEADERS).status_code == 204

    scripted["status"] = 200
    retry = org_client.post("/api/v1/connectors/datasources/7/validation-retry", headers=AUTH_HEADERS)
    assert retry.status_code == 200

    assert [f"{r.method} {r.url.path}" for r in recorded] == [
        "GET /v1/datasources/7",
        "PATCH /v1/datasources/7",
        "DELETE /v1/datasources/7",
        "POST /v1/datasources/7/validation-retry",
    ]


@pytest.mark.parametrize("status_code", [400, 401, 404, 409, 429, 503])
def test_auth_failures_relay_without_a_local_fallback(org_client, relay, status_code):
    recorded, scripted = relay
    scripted["status"] = status_code
    scripted["body"] = {"detail": "auth said no"}

    res = org_client.get("/api/v1/connectors/datasources/7", headers=AUTH_HEADERS)

    assert res.status_code == status_code
    assert len(recorded) == 1


def test_a_coded_conflict_keeps_its_code_and_a_codeless_one_does_not_invent_one(org_client, relay):
    _, scripted = relay
    scripted["status"] = 409
    scripted["body"] = {"detail": "Connection was modified.", "code": "stale_version"}

    coded = org_client.patch(
        "/api/v1/connectors/datasources/7",
        json={**CREATE_BODY, "expected_revision": 3},
        headers=AUTH_HEADERS,
    )
    assert coded.status_code == 409
    assert coded.json()["detail"]["code"] == "stale_version"

    # A duplicate-name conflict is also 409 but carries no code.
    scripted["body"] = {"detail": "A connection with this name already exists."}
    codeless = org_client.patch(
        "/api/v1/connectors/datasources/7",
        json={**CREATE_BODY, "expected_revision": 3},
        headers=AUTH_HEADERS,
    )
    assert codeless.status_code == 409
    assert codeless.json()["detail"] == "A connection with this name already exists."


def test_the_disabled_feature_503_reaches_the_caller_intact(org_client, relay):
    _, scripted = relay
    scripted["status"] = 503
    scripted["body"] = {"detail": "Datasource connections are not enabled."}

    res = org_client.post("/api/v1/connectors/datasources/", json=CREATE_BODY, headers=AUTH_HEADERS)

    assert res.status_code == 503
    assert res.json()["detail"] == "Datasource connections are not enabled."


def test_an_unreachable_auth_answers_502_and_touches_nothing_local(org_client, relay):
    _, scripted = relay
    scripted["error"] = httpx.ConnectError("auth is down")

    res = org_client.post("/api/v1/connectors/datasources/", json=CREATE_BODY, headers=AUTH_HEADERS)

    assert res.status_code == 502
    assert PASSWORD not in res.text


def test_a_request_without_a_bearer_forwards_no_authorization_header(org_client, relay):
    recorded, scripted = relay
    scripted["status"] = 401
    scripted["body"] = {"detail": "Authentication credentials were not provided."}

    res = org_client.get("/api/v1/connectors/datasources/", headers=MEMBER_HEADERS)

    assert res.status_code == 401
    assert "authorization" not in recorded[0].headers


def test_an_org_request_without_identity_headers_never_reaches_auth(org_client, relay):
    recorded, _ = relay

    res = org_client.get("/api/v1/connectors/datasources/")

    assert res.status_code == 401
    assert recorded == []


@pytest.mark.parametrize(
    "method,path,body",
    [
        ("post", "/api/v1/connectors/datasources/", CREATE_BODY),
        ("get", "/api/v1/connectors/datasources/", None),
        ("get", "/api/v1/connectors/datasources/7", None),
        ("patch", "/api/v1/connectors/datasources/7", {**CREATE_BODY, "expected_revision": 1}),
        ("delete", "/api/v1/connectors/datasources/7", None),
        ("post", "/api/v1/connectors/datasources/7/validation-retry", None),
        ("get", "/api/v1/connectors/datasources/shared", None),
        ("put", "/api/v1/connectors/datasources/7/sharing", NOBODY),
        ("get", "/api/v1/connectors/datasources/org-sharing", None),
        ("put", "/api/v1/connectors/datasources/org-sharing", {"members_can_share_connections": False}),
    ],
)
def test_every_route_is_absent_in_local_mode(local_client, relay, method, path, body):
    recorded, _ = relay

    res = local_client.request(method.upper(), path, json=body)

    assert res.status_code == 404
    assert recorded == [], "a desktop caller must not reach auth"


@pytest.mark.parametrize(
    "method,path,body",
    [
        ("post", "/api/v1/connectors/datasources/", {}),
        ("post", "/api/v1/connectors/datasources/", {"nope": 1}),
        ("patch", "/api/v1/connectors/datasources/7", {}),
    ],
)
def test_a_malformed_body_is_still_absent_in_local_mode(local_client, relay, method, path, body):
    """The org refusal has to beat body validation, not follow it.

    FastAPI validates the body before the handler runs, so an org check made
    inside the handler answers 422 here instead and names the schema's fields
    to a desktop caller the surface is supposed to be absent for.
    """
    recorded, _ = relay

    res = local_client.request(method.upper(), path, json=body)

    assert res.status_code == 404
    assert "connector_id" not in res.text, "a 422 here would advertise the schema"
    assert recorded == [], "a desktop caller must not reach auth"


@pytest.mark.parametrize(
    "method,path,body",
    [
        ("post", "/api/v1/connectors/datasources/", CREATE_BODY),
        ("get", "/api/v1/connectors/datasources/", None),
        ("get", "/api/v1/connectors/datasources/7", None),
        ("patch", "/api/v1/connectors/datasources/7", {**CREATE_BODY, "expected_revision": 1}),
        ("delete", "/api/v1/connectors/datasources/7", None),
        ("post", "/api/v1/connectors/datasources/7/validation-retry", None),
        ("get", "/api/v1/connectors/datasources/shared", None),
        ("put", "/api/v1/connectors/datasources/7/sharing", NOBODY),
    ],
)
def test_every_route_relays_the_callers_credential_and_no_substitute_identity(
    org_client, relay, method, path, body
):
    """Owner and org are auth's to derive from the bearer.

    Pinned on every route, not just create: a per-route regression that added
    a user_id parameter or dropped the caller's header would otherwise pass.
    """
    recorded, scripted = relay
    scripted["status"] = 201 if method == "post" and path.endswith("datasources/") else 200
    if method == "delete":
        scripted["status"] = 204
    if (path.endswith("datasources/") or path.endswith("/shared")) and method == "get":
        scripted["body"] = {"items": [CONNECTION]}
    if path.endswith("/sharing"):
        scripted["body"] = SHARE_ANSWER

    res = org_client.request(method.upper(), path, json=body, headers=AUTH_HEADERS)

    assert res.status_code == scripted["status"], "the route must relay cleanly, not 500 on its own response"
    assert len(recorded) == 1
    sent = recorded[0]
    assert sent.headers["authorization"] == BEARER
    # The gateway's identity headers are cowork-server's, not auth's. Auth
    # derives owner and org from the bearer, so forwarding these would hand it
    # a second, unverified opinion about who is calling.
    assert "x-user-id" not in sent.headers
    assert "x-organization-id" not in sent.headers
    for identity in ("user_id", "organization_id", "org_id"):
        assert identity not in str(sent.url)
    if path.endswith("/sharing"):
        # The audience's own allowed_user_ids holds the text; the keys are exactly the audience.
        assert set(json.loads(sent.content)) == set(NOBODY)
    else:
        for identity in ("user_id", "organization_id", "org_id"):
            assert identity not in sent.content.decode()


def test_capture_is_refused_when_the_deployment_has_not_enabled_the_method(default_org_client, relay):
    """The capability response says unavailable, so the capture route must agree."""
    recorded, _ = relay

    res = default_org_client.post("/api/v1/connectors/datasources/", json=CREATE_BODY, headers=AUTH_HEADERS)

    assert res.status_code == 409
    assert res.json()["detail"]["code"] == "unsupported_capability"
    assert PASSWORD not in res.text
    assert recorded == [], "a method this deployment does not run must not reach auth"


def test_an_edit_is_refused_on_a_method_the_deployment_does_not_run(default_org_client, relay):
    recorded, _ = relay

    res = default_org_client.patch(
        "/api/v1/connectors/datasources/7",
        json={**CREATE_BODY, "expected_revision": 1},
        headers=AUTH_HEADERS,
    )

    assert res.status_code == 409
    assert res.json()["detail"]["code"] == "unsupported_capability"
    assert recorded == []


@pytest.mark.parametrize(
    "method,path",
    [
        ("get", "/api/v1/connectors/datasources/"),
        ("get", "/api/v1/connectors/datasources/7"),
        ("delete", "/api/v1/connectors/datasources/7"),
    ],
)
def test_switching_a_method_off_never_traps_a_connection_already_captured(
    default_org_client, relay, method, path
):
    """Reading and deleting stay open, or a disabled method would strand its rows."""
    recorded, scripted = relay
    scripted["status"] = 204 if method == "delete" else 200
    if path.endswith("datasources/"):
        scripted["body"] = {"items": [CONNECTION]}

    res = default_org_client.request(method.upper(), path, headers=AUTH_HEADERS)

    assert res.status_code == scripted["status"]
    assert len(recorded) == 1


#: What cowork's buildDatasourcePayload sends for a managed service's cloud
#: form: the spec's own id and method, structured fields, no TLS choice.
SERVICE_UI_BODY = {
    "connector_id": "managed_pg",
    "method": "direct",
    "name": "rds reporting",
    "input_mode": "structured",
    "host": "db.example.com",
    "port": None,
    "database": "appdb",
    "username": "dbuser",
    "password": PASSWORD,
}

_CANONICAL_KEYS = {"connector_id", "method", "name", "host", "port", "database", "schema", "username", "password", "tls"}


def test_a_managed_service_is_created_in_auth_as_its_engine(managed_postgres_service, org_client, relay):
    recorded, scripted = relay
    scripted["status"] = 201

    res = org_client.post("/api/v1/connectors/datasources/", json=SERVICE_UI_BODY, headers=AUTH_HEADERS)

    assert res.status_code == 201
    body = json.loads(recorded[0].content)
    assert (body["connector_id"], body["method"]) == ("postgres", "host-port")
    assert set(body) <= _CANONICAL_KEYS
    assert body["port"] == 5432


def test_a_managed_service_is_edited_in_auth_as_its_engine(managed_postgres_service, org_client, relay):
    recorded, _ = relay

    res = org_client.patch(
        "/api/v1/connectors/datasources/7",
        json={**SERVICE_UI_BODY, "expected_revision": 5},
        headers=AUTH_HEADERS,
    )

    assert res.status_code == 200
    body = json.loads(recorded[0].content)
    assert (body["connector_id"], body["method"]) == ("postgres", "host-port")
    assert body["expected_revision"] == 5


def test_a_managed_service_stays_off_while_its_engine_is(managed_postgres_service, default_org_client, relay):
    recorded, _ = relay

    res = default_org_client.post("/api/v1/connectors/datasources/", json=SERVICE_UI_BODY, headers=AUTH_HEADERS)

    assert res.status_code == 409
    assert res.json()["detail"]["code"] == "unsupported_capability"
    assert recorded == []


def test_the_real_rds_spec_is_created_in_auth_as_postgres(org_client, relay):
    recorded, scripted = relay
    scripted["status"] = 201
    body = {**SERVICE_UI_BODY, "connector_id": "aws_rds_postgres", "method": "connection-string"}

    res = org_client.post("/api/v1/connectors/datasources/", json=body, headers=AUTH_HEADERS)

    assert res.status_code == 201
    sent = json.loads(recorded[0].content)
    assert (sent["connector_id"], sent["method"]) == ("postgres", "host-port")


# Sharing.


def test_the_list_stays_an_array_today_s_app_reads(org_client, relay):
    """Today's app keeps every field it reads; the sharing fields ride along."""
    recorded, scripted = relay
    managed = {
        **CONNECTION,
        "description": "ours",
        "managed_by": "person",
        "audience": EVERYONE,
        "editable": True,
        "max_concurrent": 2,
        "max_per_minute": 60,
    }
    scripted["body"] = {"items": [managed], "shared_with_you": [SHARED_ITEM], "sharing": ABILITY}

    res = org_client.get("/api/v1/connectors/datasources/", headers=AUTH_HEADERS)

    assert res.status_code == 200
    body = res.json()
    assert isinstance(body, list) and len(body) == 1
    assert {key: body[0][key] for key in CONNECTION} == CONNECTION
    assert (body[0]["audience"], body[0]["editable"], body[0]["max_per_minute"]) == (EVERYONE, True, 60)


def test_the_shared_route_lists_what_others_share_and_whether_the_caller_may_share(org_client, relay):
    recorded, scripted = relay
    leaky = {**SHARED_ITEM, "host_masked": "db***om", "username": "dbuser", "max_concurrent": 2}
    scripted["body"] = {"items": [CONNECTION], "shared_with_you": [leaky], "sharing": ABILITY}

    res = org_client.get("/api/v1/connectors/datasources/shared", headers=AUTH_HEADERS)

    assert res.status_code == 200
    assert res.json() == {"shared_with_you": [SHARED_ITEM], "sharing": ABILITY}
    assert [f"{r.method} {r.url.path}" for r in recorded] == ["GET /v1/datasources"]


@pytest.mark.parametrize(
    "answer",
    [{"items": [CONNECTION]}, {"items": [CONNECTION], "shared_with_you": [SHARED_ITEM]}],
    ids=["sharing-off", "roles-unreadable"],
)
def test_the_shared_route_reads_an_answer_without_sharing(org_client, relay, answer):
    """Sharing off: nothing shared and no Share button. Roles unreadable: no button."""
    _, scripted = relay
    scripted["body"] = answer

    res = org_client.get("/api/v1/connectors/datasources/shared", headers=AUTH_HEADERS)

    assert res.status_code == 200
    assert res.json()["sharing"] is None
    assert len(res.json()["shared_with_you"]) == len(answer.get("shared_with_you", []))


def test_a_share_relays_the_whole_audience_with_canonical_ids(org_client, relay):
    recorded, scripted = relay
    scripted["body"] = SHARE_ANSWER
    team = "AAAAAAAA-AAAA-4AAA-8AAA-AAAAAAAAAAAA"
    person = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"

    res = org_client.put(
        "/api/v1/connectors/datasources/7/sharing",
        json={
            "org_allowed": False,
            "allowed_team_ids": [team, team.lower()],
            "allowed_user_ids": [person],
            "name": "Sales warehouse",
        },
        headers=AUTH_HEADERS,
    )

    assert res.status_code == 200
    assert res.json()["managed_by"] == "person"
    assert "access_version" not in res.json()
    assert f"{recorded[0].method} {recorded[0].url.path}" == "PUT /v1/datasources/7/sharing"
    assert json.loads(recorded[0].content) == {
        "org_allowed": False,
        "allowed_team_ids": [team.lower()],
        "allowed_user_ids": [person],
        "name": "Sales warehouse",
    }


@pytest.mark.parametrize(
    "body",
    [
        {"org_allowed": True},
        {"org_allowed": True, "allowed_team_ids": []},
        {**NOBODY, "host": "db.example.com"},
    ],
    ids=["teams-and-people-missing", "people-missing", "unknown-field"],
)
def test_a_partial_audience_is_refused_before_auth(org_client, relay, body):
    recorded, _ = relay

    res = org_client.put("/api/v1/connectors/datasources/7/sharing", json=body, headers=AUTH_HEADERS)

    assert res.status_code == 422
    assert recorded == []


def test_an_id_that_is_not_a_uuid_is_refused_before_auth(org_client, relay):
    recorded, _ = relay

    res = org_client.put(
        "/api/v1/connectors/datasources/7/sharing",
        json={**NOBODY, "allowed_user_ids": ["not-a-uuid"]},
        headers=AUTH_HEADERS,
    )

    assert res.status_code == 400
    assert recorded == []


def test_sharing_off_answers_the_share_route_with_auths_404(org_client, relay):
    _, scripted = relay
    scripted["status"], scripted["body"] = 404, {"detail": "Not found."}

    res = org_client.put("/api/v1/connectors/datasources/7/sharing", json=NOBODY, headers=AUTH_HEADERS)

    assert res.status_code == 404


def test_the_org_switch_is_read_and_set_at_auths_exact_path(org_client, relay):
    recorded, scripted = relay
    org = MEMBER_HEADERS["X-Organization-Id"]
    scripted["body"] = {"members_can_share_connections": True, "member_shared_connections": 3}

    read = org_client.get("/api/v1/connectors/datasources/org-sharing", headers=SESSION_HEADERS)
    scripted["body"] = {"members_can_share_connections": False}
    write = org_client.put(
        "/api/v1/connectors/datasources/org-sharing",
        json={"members_can_share_connections": False},
        headers=SESSION_HEADERS,
    )

    assert read.json() == {"members_can_share_connections": True, "member_shared_connections": 3}
    assert write.json() == {"members_can_share_connections": False, "member_shared_connections": None}
    path = f"/v1/organizations/{org}/connection-sharing/"
    assert [f"{r.method} {r.url.path}" for r in recorded] == [f"GET {path}", f"PUT {path}"]
    assert json.loads(recorded[1].content) == {"members_can_share_connections": False}


@pytest.mark.parametrize("method", ["get", "put"])
def test_the_org_switch_takes_a_web_sign_in_only(org_client, relay, method):
    recorded, _ = relay

    res = org_client.request(
        method.upper(),
        "/api/v1/connectors/datasources/org-sharing",
        json={"members_can_share_connections": True} if method == "put" else None,
        headers={**MEMBER_HEADERS, "Authorization": "Bearer mdb_an_api_key"},
    )

    assert res.status_code == 403
    assert recorded == []


@pytest.mark.parametrize(("auth_status", "expected"), [(401, 403), (403, 403), (404, 404)])
def test_the_org_switch_never_answers_a_sign_out(org_client, relay, auth_status, expected):
    """auth's 401 is answered as 403, which the app never reads as its own sign-out; 404 means no switch."""
    _, scripted = relay
    scripted["status"], scripted["body"] = auth_status, {"detail": "no"}

    res = org_client.get("/api/v1/connectors/datasources/org-sharing", headers=SESSION_HEADERS)

    assert res.status_code == expected


def test_create_sends_the_budget_only_when_given(org_client, relay):
    recorded, scripted = relay
    scripted["status"] = 201

    org_client.post("/api/v1/connectors/datasources/", json=CREATE_BODY, headers=AUTH_HEADERS)
    org_client.post(
        "/api/v1/connectors/datasources/",
        json={**CREATE_BODY, "max_concurrent": 3, "max_per_minute": 600},
        headers=AUTH_HEADERS,
    )

    first, second = (json.loads(r.content) for r in recorded if r.method == "POST" and r.url.path == "/v1/datasources")
    assert not {"max_concurrent", "max_per_minute"} & set(first)
    assert (second["max_concurrent"], second["max_per_minute"]) == (3, 600)


@pytest.mark.parametrize("budget", [{"max_concurrent": 0}, {"max_per_minute": 601}])
def test_a_budget_out_of_range_is_refused_before_auth(org_client, relay, budget):
    recorded, _ = relay

    res = org_client.post("/api/v1/connectors/datasources/", json={**CREATE_BODY, **budget}, headers=AUTH_HEADERS)

    assert res.status_code == 422
    assert recorded == []
