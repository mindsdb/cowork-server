"""POST /v1/connectors/connections/tool-context: the MCP tools a chat's
connections would send with a message, and their estimated sizes.

Every test goes through the real route and anton's real helper; only the MCP
server is an in-process stub, opened through anton's own McpSession.
"""
from __future__ import annotations

import asyncio
import json
import sys

import httpx
import pytest
from anton.cloud_turn.contract import _parse_custom_mcp_block
from anton.cloud_turn.custom_mcp import build_custom_mcp_tools
from anton.core.datasources.data_vault import LocalDataVault
from anton.core.mcp import wiring
from anton.core.mcp.client import McpSession
from anton.core.mcp.tool_context import describe_mcp_tool_context_async
from anton.core.tools.registry import ToolRegistry
from fastapi import FastAPI
from fastapi.testclient import TestClient
from mcp.server.mcpserver import MCPServer

import cowork.server as cowork_server
from cowork import app_secret
from cowork.api.v1.router import api_router
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE, TenantScope, get_tenant_scope
from cowork.principal import Principal, get_principal, personal_partition_id
from cowork.schemas.connectors import MAX_TOOL_CONTEXT_DISABLED, TOOL_CONTEXT_DESCRIPTION_CHARS
from cowork.services.connectors import app_held
from cowork.services.connectors.oauth import auth_proxy
from cowork.services.connectors.persist import own_vault_for_scope, own_vault_root, vault_for_scope

ROUTE = "/api/v1/connectors/connections/tool-context"
SECRET = "ab" * 32
HEADERS = {app_secret.HEADER: SECRET}
LONG_DESCRIPTION = "Find records. " + "x" * 2500
FULL_LENGTH_DESCRIPTION = "Fetch one record. " + "y" * (TOOL_CONTEXT_DESCRIPTION_CHARS - len("Fetch one record. "))


@pytest.fixture
def server(monkeypatch):
    """Every MCP session anton opens goes to one in-process stub server."""
    stub = MCPServer(name="stub")

    @stub.tool()
    def search(query: str) -> str:
        """Find café records matching a query."""
        return query

    @stub.tool()
    def add(a: int, b: int) -> str:
        """Add two numbers."""
        return str(a + b)

    monkeypatch.setattr(wiring, "McpSession", lambda **kwargs: McpSession(server=stub))
    return stub


@pytest.fixture
def desktop(sharepoint_stores, monkeypatch):
    """A desktop server holding the app's secret, with a fresh vault."""
    monkeypatch.setattr(app_secret, "_secret", SECRET)
    app_held._custom.clear()
    app_held._entries.clear()
    yield
    app_held._custom.clear()
    app_held._entries.clear()


def _client(app: FastAPI | None = None) -> TestClient:
    if app is None:
        app = FastAPI()
        app.include_router(api_router)
    return TestClient(app, base_url="http://127.0.0.1:26866", client=("127.0.0.1", 54321))


def _save_mcp(vault, name: str, engine: str = "hubspot") -> None:
    vault.save(engine, name, {"_method": "mcp", "_access_mode": "write", "access_token": "test-token"})


def _save_desktop_mcp(name: str, engine: str = "hubspot") -> None:
    """Save an MCP connection and hold its token and mode, as the desktop app pushes them."""
    _save_mcp(own_vault_for_scope(LOCAL_SCOPE), name, engine)
    app_held.hold(own_vault_root(LOCAL_SCOPE), engine, name, {"access_token": "test-token", "access_mode": "write"})


def _turn_wire(scope: TenantScope, hidden: frozenset[tuple[str, str]], stub: MCPServer) -> list[dict]:
    """The tool definitions a turn for ``scope`` registers, as sent to the model.

    The stub's listing is replayed through the turn's discovery: the
    in-process server cannot be closed from another task, which the turn's
    gather-then-close does (the same replay as anton's own tool-context test).
    """

    class TurnSession:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def list_tools(self):
            return listing

    async def discover() -> list[dict]:
        nonlocal listing
        async with McpSession(server=stub) as session:
            listing = await session.list_tools()
        open_stub = wiring.McpSession
        wiring.McpSession = TurnSession
        try:
            vault = app_held.scoped_turn_vault(scope, hidden)
            defs, sessions = await wiring.discover_mcp_tools_async(vault, vault.list_connections())
            await wiring.close_mcp_sessions(sessions)
        finally:
            wiring.McpSession = open_stub
        registry = ToolRegistry()
        for tool in defs:
            registry.register_tool(tool)
        return registry.dump()

    listing = None
    return asyncio.run(discover())


def _estimate(definition: dict) -> int:
    return len(json.dumps(definition, ensure_ascii=False)) // 3 + 1


def _off(engine: str, name: str) -> dict:
    return {"engine": engine, "name": name}


def test_lists_the_tools_a_turn_registers_with_their_sizes(desktop, server):
    _save_desktop_mcp("team")
    own_vault_for_scope(LOCAL_SCOPE).save("postgres", "sales", {"host": "db.example"})

    response = _client().post(ROUTE, json={"disabled_connections": []}, headers=HEADERS)

    assert response.status_code == 200
    wire = _turn_wire(LOCAL_SCOPE, frozenset(), server)
    assert response.json() == {
        "connections": [{
            "engine": "hubspot", "name": "team", "error": None,
            "tools": [
                {"name": d["name"], "description": d["description"], "est_tokens": _estimate(d)} for d in wire
            ],
            "est_tokens": sum(_estimate(d) for d in wire),
        }]
    }
    assert {d["name"] for d in wire} == {"hubspot__search", "hubspot__add"}
    assert "test-token" not in response.text


def test_a_turned_off_connection_is_left_out_and_names_follow_the_ones_left_on(desktop, server):
    for name in ("team", "personal"):
        _save_desktop_mcp(name)

    both = _client().post(ROUTE, json={"disabled_connections": []}, headers=HEADERS).json()
    one = _client().post(ROUTE, json={"disabled_connections": [_off("hubspot", "personal")]}, headers=HEADERS)

    assert {t["name"] for c in both["connections"] for t in c["tools"]} == {
        f"hubspot__{name}__{tool}" for name in ("team", "personal") for tool in ("search", "add")
    }
    assert one.status_code == 200
    assert [(c["engine"], c["name"]) for c in one.json()["connections"]] == [("hubspot", "team")]
    assert [t["name"] for t in one.json()["connections"][0]["tools"]] == [
        d["name"] for d in _turn_wire(LOCAL_SCOPE, frozenset({("hubspot", "personal")}), server)
    ]
    assert {t["name"] for t in one.json()["connections"][0]["tools"]} == {"hubspot__search", "hubspot__add"}


def test_accepts_the_most_turned_off_connections_it_allows(desktop, server):
    for name in ("team", "personal"):
        _save_desktop_mcp(name)
    turned_off = [_off("hubspot", "personal")] + [_off("postgres", f"db-{i}") for i in range(MAX_TOOL_CONTEXT_DISABLED - 1)]
    assert len(turned_off) == 200

    response = _client().post(ROUTE, json={"disabled_connections": turned_off}, headers=HEADERS)

    assert response.status_code == 200
    wire = _turn_wire(LOCAL_SCOPE, frozenset((d["engine"], d["name"]) for d in turned_off), server)
    assert response.json()["connections"] == [{
        "engine": "hubspot", "name": "team", "error": None,
        "tools": [{"name": d["name"], "description": d["description"], "est_tokens": _estimate(d)} for d in wire],
        "est_tokens": sum(_estimate(d) for d in wire),
    }]


@pytest.mark.parametrize("how", ["fields_not_an_object", "read_fails"])
def test_an_unreadable_record_reads_unavailable_while_its_peer_lists(desktop, server, caplog, monkeypatch, how):
    """A record the vault lists but cannot read reaches the helper, which reports
    it alone as unavailable; the route still answers and its peer lists."""
    planted = "sk-live-PLANTED-789"
    _save_desktop_mcp("team")
    _save_desktop_mcp("broken", engine="slack")
    if how == "fields_not_an_object":
        record = own_vault_for_scope(LOCAL_SCOPE)._path_for("slack", "broken")
        record.write_text(json.dumps({"engine": "slack", "name": "broken", "fields": ["mcp", planted]}))
    else:
        read_record = LocalDataVault.read_record

        def failing(self, engine, name):
            if (engine, name) == ("slack", "broken"):
                raise RuntimeError(f"decrypt failed token={planted}")
            return read_record(self, engine, name)

        monkeypatch.setattr(LocalDataVault, "read_record", failing)

    response = _client().post(ROUTE, json={"disabled_connections": []}, headers=HEADERS)

    assert response.status_code == 200
    rows = {(c["engine"], c["name"]): c for c in response.json()["connections"]}
    assert rows[("slack", "broken")] == {
        "engine": "slack", "name": "broken", "tools": [], "est_tokens": 0, "error": "unavailable",
    }
    assert rows[("hubspot", "team")]["error"] is None
    assert {t["name"] for t in rows[("hubspot", "team")]["tools"]} == {"hubspot__search", "hubspot__add"}
    assert planted not in response.text
    assert planted not in caplog.text


def test_refuses_one_turned_off_connection_more_than_it_allows(desktop, monkeypatch):
    calls = []
    monkeypatch.setattr(app_held, "scoped_turn_vault", lambda *a: calls.append(a))
    turned_off = [_off("postgres", f"db-{i}") for i in range(MAX_TOOL_CONTEXT_DISABLED + 1)]
    assert len(turned_off) == 201

    response = _client().post(ROUTE, json={"disabled_connections": turned_off}, headers=HEADERS)

    assert response.status_code == 422
    assert calls == []


def test_refused_without_the_app_secret_while_the_server_holds_one(desktop, server, monkeypatch):
    _save_desktop_mcp("team")
    opened = []
    open_stub = wiring.McpSession
    monkeypatch.setattr(wiring, "McpSession", lambda **kwargs: opened.append(kwargs) or open_stub(**kwargs))

    response = _client().post(ROUTE, json={"disabled_connections": []}, headers={app_secret.HEADER: "cd" * 32})

    assert response.status_code == 403
    assert response.json() == {"detail": "app_secret_required"}
    assert opened == []


def test_a_description_is_cut_for_display_and_measured_in_full(desktop, server):
    @server.tool(description=LONG_DESCRIPTION)
    def lookup(key: str) -> str:
        return key

    @server.tool(description=FULL_LENGTH_DESCRIPTION)
    def fetch(key: str) -> str:
        return key

    _save_desktop_mcp("team")

    response = _client().post(ROUTE, json={}, headers=HEADERS)

    tools = {t["name"]: t for t in response.json()["connections"][0]["tools"]}
    wire = {d["name"]: d for d in _turn_wire(LOCAL_SCOPE, frozenset(), server)}
    assert wire["hubspot__lookup"]["description"] == LONG_DESCRIPTION
    assert tools["hubspot__lookup"]["description"] == LONG_DESCRIPTION[:TOOL_CONTEXT_DESCRIPTION_CHARS] + "…"
    assert tools["hubspot__fetch"]["description"] == FULL_LENGTH_DESCRIPTION
    assert tools["hubspot__lookup"]["est_tokens"] == _estimate(wire["hubspot__lookup"])


def test_an_anton_without_the_helper_answers_an_empty_list(desktop, server, monkeypatch):
    _save_desktop_mcp("team")
    monkeypatch.setitem(sys.modules, "anton.core.mcp.tool_context", None)

    response = _client().post(ROUTE, json={"disabled_connections": []}, headers=HEADERS)

    assert (response.status_code, response.json()) == (200, {"connections": []})


@pytest.fixture
def org_mode(monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    monkeypatch.setattr(app_secret, "_secret", None)
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


def _org_app(*, signed_in: bool) -> FastAPI:
    scope = TenantScope(org_mode=True, org_id="org-a", user_id="member-a")
    app = FastAPI()
    app.include_router(api_router)
    app.dependency_overrides[get_tenant_scope] = lambda: scope
    if signed_in:
        app.dependency_overrides[get_principal] = lambda: Principal(user_id=scope.user_id, org_id=scope.org_id)
    return app


class _Auth:
    """The auth service, faked at HTTP: a member's connections, tokens and custom servers."""

    def __init__(self) -> None:
        self.connections: list[dict] = []
        self.tokens: dict[tuple[str, str], httpx.Response | Exception] = {}
        self.custom = httpx.Response(200, json={"items": []})
        self.catalogue_status = 200
        self.requests: list[httpx.Request] = []

    def add(self, engine: str, name: str, *, access_mode: str = "write", method: str = "mcp", status: str = "active",
            token: httpx.Response | Exception | None = None) -> None:
        """One connection in the catalogue, and what the token route answers for it."""
        self.connections.append({
            "engine": engine, "name": name, "method": method, "access_mode": access_mode, "status": status,
        })
        self.tokens[(engine, name)] = token or httpx.Response(200, json={
            "access_token": f"{ORG_TOKEN}-{name}", "token_type": "Bearer", "scope": "", "expires_at": "",
            "account_email": "", "_method": method, "_access_mode": access_mode,
        })

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == "/v1/oauth/catalogue":
            return httpx.Response(self.catalogue_status, json={
                "items": [{"id": c["engine"], "connections": [c]} for c in self.connections],
            })
        if path == "/v1/custom-mcp/connections":
            return self.custom
        engine = path.removeprefix("/v1/oauth/").removesuffix("/token")
        answer = self.tokens[(engine, json.loads(request.content)["name"])]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def paths(self, suffix: str) -> list[str]:
        return [r.url.path for r in self.requests if r.url.path.endswith(suffix)]


ORG_TOKEN = "org-secret-token"
MEMBER = {"Authorization": "Bearer member-credential"}


@pytest.fixture
def auth(org_mode, monkeypatch):
    monkeypatch.setenv("AUTH_SERVICE_BASE_URL", "http://auth.test")
    fake = _Auth()
    real = httpx.AsyncClient
    monkeypatch.setattr(
        auth_proxy.httpx, "AsyncClient", lambda **kwargs: real(transport=httpx.MockTransport(fake.handle), **kwargs)
    )
    return fake


def _ask_org(disabled: list[dict] | None = None):
    return _client(_org_app(signed_in=True)).post(
        ROUTE, json={"disabled_connections": disabled or []}, headers=MEMBER,
    )


def _rows(response) -> dict[tuple[str, str], dict]:
    assert response.status_code == 200, response.text
    return {(c["engine"], c["name"]): c for c in response.json()["connections"]}


def _tool_names(row: dict) -> set[str]:
    return {tool["name"] for tool in row["tools"]}


def test_org_mode_lists_a_members_app_as_the_desktop_does_with_the_members_own_token(
    auth, server, monkeypatch, caplog,
):
    auth.add("hubspot", "team")
    opened = []
    monkeypatch.setattr(
        wiring, "McpSession", lambda **kwargs: opened.append(kwargs) or McpSession(server=server)
    )
    monkeypatch.setattr(app_held, "scoped_turn_vault", lambda *args: pytest.fail("org mode has no local vault"))

    with caplog.at_level("DEBUG"):
        response = _ask_org()

    row = _rows(response)[("hubspot", "team")]
    assert _tool_names(row) == {"hubspot__search", "hubspot__add"}
    assert row["error"] is None
    assert row["est_tokens"] == sum(tool["est_tokens"] for tool in row["tools"]) > 0
    assert opened == [{"url": "https://mcp.hubspot.com", "access_token": f"{ORG_TOKEN}-team"}]
    assert {r.headers["authorization"] for r in auth.requests} == {MEMBER["Authorization"]}
    assert ORG_TOKEN not in response.text
    assert ORG_TOKEN not in caplog.text


def test_org_mode_sizes_match_the_desktops_for_the_same_connection(auth, server, sharepoint_stores):
    auth.add("hubspot", "team")
    listed = _rows(_ask_org())[("hubspot", "team")]

    vault = LocalDataVault(sharepoint_stores / "same")
    _save_mcp(vault, "team")
    expected = asyncio.run(describe_mcp_tool_context_async(vault, vault.list_connections()))

    assert listed == expected[0]


def test_org_mode_asks_no_token_for_what_a_turn_leaves_out(auth, server):
    auth.add("hubspot", "off")
    auth.add("notion", "revoked", status="needs_reconnect")
    auth.add("slack", "rest", method="browser_oauth_builtin")
    auth.add("gmail", "mail", method=None)
    auth.add("hubspot", "on")

    rows = _rows(_ask_org([_off("hubspot", "off")]))

    assert set(rows) == {("hubspot", "on")}
    assert _tool_names(rows[("hubspot", "on")]) == {"hubspot__search", "hubspot__add"}
    assert auth.paths("/token") == ["/v1/oauth/hubspot/token"]


def test_org_mode_lists_only_the_tools_the_access_mode_allows(auth, server):
    auth.add("hubspot", "team", access_mode="none")

    row = _rows(_ask_org())[("hubspot", "team")]

    assert (row["tools"], row["est_tokens"], row["error"]) == ([], 0, None)


@pytest.mark.parametrize("refusal", [
    httpx.Response(403, json={"detail": "needs reconnect", "code": "needs_reconnect"}),
    httpx.Response(503, json={"detail": "refreshing"}),
    httpx.ReadTimeout("slow"),
    httpx.Response(200, json={"_method": "mcp", "_access_mode": "write"}),
], ids=["needs_reconnect", "refreshing", "timeout", "no_token"])
def test_org_mode_an_app_with_no_token_reads_unavailable_and_its_peer_keeps_its_names(auth, server, refusal):
    auth.add("hubspot", "broken", token=refusal)
    auth.add("hubspot", "team")

    rows = _rows(_ask_org())

    assert rows[("hubspot", "broken")] == {
        "engine": "hubspot", "name": "broken", "tools": [], "est_tokens": 0, "error": "unavailable",
    }
    assert _tool_names(rows[("hubspot", "team")]) == {"hubspot__search", "hubspot__add"}


def test_org_mode_passes_on_auths_refusal_of_the_list(auth, server):
    auth.catalogue_status = 401

    assert _ask_org().status_code == 401


def _definition(name: str, description: str | int | None = "Reads things.") -> str:
    """One definition as auth stores it: compact JSON with sorted keys."""
    schema = {"type": "object", "properties": {"q": {"type": "string"}}}
    return json.dumps(
        {"name": name, "description": description, "input_schema": schema},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    )


def _custom_item(number: int, definitions: list[str] | None) -> dict:
    """One server as auth's member list answers it; ``None`` is an auth without the parameter."""
    item = {
        "id": number, "name": f"cm-{number:032x}", "label": "My server", "server_url": "https://mcp.example/***",
        "status": "active", "tools_revision": 1, "tools_on": len(definitions or []),
    }
    return item if definitions is None else {**item, "definitions": definitions}


@pytest.fixture
def custom(auth, monkeypatch):
    monkeypatch.setenv("COWORK_TURN_CUSTOM_MCP_ENABLED", "true")
    return auth


def test_org_mode_lists_a_custom_server_as_a_cloud_turn_registers_it(custom, server):
    texts = [_definition("read", "Café."), _definition("find", "x" * (TOOL_CONTEXT_DESCRIPTION_CHARS + 1))]
    custom.custom = httpx.Response(200, json={"items": [_custom_item(1, texts), _custom_item(2, [])]})
    name = _custom_item(1, [])["name"]
    block = _parse_custom_mcp_block({
        "protocol_version": 1,
        "connections": [
            {"connection_id": 1, "name": name, "label": "My server", "credential_version": 4, "tools": texts},
        ],
    }, "conversation")
    registry = ToolRegistry()
    for tool in build_custom_mcp_tools(
        block, gateway_base_url="https://gateway.test/v1", turn_key="key", correlation_id="turn",
    ):
        registry.register_tool(tool)
    turn = registry.dump()

    rows = _rows(_ask_org())

    row = rows[("custom_mcp", name)]
    assert [(t["name"], t["est_tokens"]) for t in row["tools"]] == [(d["name"], _estimate(d)) for d in turn]
    assert len(turn) == 2
    assert row["est_tokens"] == sum(_estimate(d) for d in turn)
    assert {t["description"] for t in row["tools"]} == {"Café.", "x" * TOOL_CONTEXT_DESCRIPTION_CHARS + "…"}
    empty = rows[("custom_mcp", _custom_item(2, [])["name"])]
    assert (empty["tools"], empty["est_tokens"], empty["error"]) == ([], 0, None)


@pytest.mark.parametrize("count", [1, 25])
def test_org_mode_reads_every_custom_server_in_one_call(custom, server, count):
    items = [_custom_item(number, [_definition("read")]) for number in range(1, count + 1)]
    custom.custom = httpx.Response(200, json={"items": items})

    rows = _rows(_ask_org([_off("custom_mcp", items[0]["name"])]))

    assert set(rows) == {("custom_mcp", item["name"]) for item in items[1:]}
    asked = [r for r in custom.requests if "custom-mcp" in r.url.path]
    assert [str(r.url) for r in asked] == ["http://auth.test/v1/custom-mcp/connections?definitions=true"]
    assert asked[0].headers["authorization"] == MEMBER["Authorization"]


@pytest.mark.parametrize("answer", [
    httpx.Response(404, json={"error": "not_found", "detail": "Not found."}),
    httpx.Response(429, json={"detail": "Request was throttled."}),
    httpx.Response(200, json={"items": [_custom_item(1, None)]}),
    httpx.Response(200, json={"items": [_custom_item(1, ["{"])]}),
    httpx.Response(200, json={"items": [_custom_item(1, ["[]"])]}),
    httpx.Response(200, json={"items": [_custom_item(1, [_definition("read", None)])]}),
    httpx.Response(200, json={"items": [_custom_item(1, [_definition("read", 5)])]}),
    httpx.Response(200, json={"items": [_custom_item(1, ['{"name":"a","description":"\\ud800","input_schema":{}}'])]}),
    httpx.Response(200, json={"items": [{**_custom_item(1, [_definition("read")]), "name": "not-an-id"}]}),
    httpx.Response(200, json={}),
], ids=[
    "switched_off", "rate_limited", "older_auth", "not_json", "not_a_definition", "no_description",
    "number_description", "not_utf8", "not_a_connection_id", "no_list",
])
def test_org_mode_a_failed_custom_listing_leaves_the_apps_sized(custom, server, answer):
    custom.add("hubspot", "team")
    custom.custom = answer

    rows = _rows(_ask_org())

    assert set(rows) == {("hubspot", "team")}
    assert _tool_names(rows[("hubspot", "team")]) == {"hubspot__search", "hubspot__add"}


def test_org_mode_an_anton_without_the_custom_builder_leaves_the_apps_sized(custom, server, monkeypatch):
    custom.add("hubspot", "team")
    custom.custom = httpx.Response(200, json={"items": [_custom_item(1, [_definition("read")])]})
    monkeypatch.setitem(sys.modules, "anton.cloud_turn.custom_mcp", None)

    assert set(_rows(_ask_org())) == {("hubspot", "team")}


def test_org_mode_asks_for_no_custom_server_while_the_setting_is_off(auth, server):
    auth.custom = httpx.Response(200, json={"items": [_custom_item(1, [_definition("read")])]})

    assert _rows(_ask_org()) == {}
    assert auth.paths("/custom-mcp/connections") == []


def test_org_mode_refuses_a_caller_who_is_not_signed_in(org_mode, server):
    response = _client(_org_app(signed_in=False)).post(ROUTE, json={"disabled_connections": []})

    assert response.status_code in (401, 403)


TOKEN = "tool-context-test-token"
DEPLOYMENT = "5f0c7d2e-8b1a-4c3e-9d4f-2a6b8c0e1f3a"
SUB_A = "11111111-1111-4111-8111-111111111111"
SUB_B = "22222222-2222-4222-8222-222222222222"


def _person(sub: str) -> TenantScope:
    from cowork.db.personal_resources import ALL_PERSONAL_RESOURCES

    return TenantScope(
        personal=True, org_id=personal_partition_id(DEPLOYMENT, sub), user_id=sub,
        personal_resources=ALL_PERSONAL_RESOURCES,
    )


def test_self_hosted_each_person_sees_only_their_own_connections(personal_deployment, monkeypatch, tmp_path, server):
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("COWORK_VAULT_DIR", str(tmp_path / "base-vault"))
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.setattr(app_secret, "_secret", None)
    get_app_settings.cache_clear()
    alice, bob = _person(SUB_A), _person(SUB_B)
    _save_mcp(vault_for_scope(alice), "alice-crm")
    _save_mcp(vault_for_scope(bob), "bob-crm")
    client = TestClient(cowork_server.create_app())

    def ask(sub: str):
        headers = {"Authorization": f"Bearer {TOKEN}", "X-User-Id": sub, "X-Organization-Id": DEPLOYMENT}
        return client.post(ROUTE, json={"disabled_connections": []}, headers=headers)

    try:
        as_alice, as_bob = ask(SUB_A), ask(SUB_B)
    finally:
        get_app_settings.cache_clear()

    assert as_alice.status_code == as_bob.status_code == 200
    assert [c["name"] for c in as_alice.json()["connections"]] == ["alice-crm"]
    assert [c["name"] for c in as_bob.json()["connections"]] == ["bob-crm"]
    assert {t["name"] for t in as_alice.json()["connections"][0]["tools"]} == {"hubspot__search", "hubspot__add"}
