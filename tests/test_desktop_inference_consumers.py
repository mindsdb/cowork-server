"""Exercise the desktop's inference callers with a launch and synthetic settings rows."""

from collections import OrderedDict
from unittest.mock import AsyncMock

import httpx
import pytest
from starlette.requests import Request

from _fakes import FakeRequest
from cowork import capability_tokens
from cowork.api.v1.endpoints import coding, settings as settings_api
from cowork.coding import inference_proxy
from cowork.coding.engines.registry import engine_registry
from cowork.coding.service import CodingService
from cowork.common.settings import runtime_credential
from cowork.db.scoped import LOCAL_SCOPE
from cowork.db.session import get_open_session
from cowork.handlers import addon_route, jev_route
from cowork.handlers.responses import ResponsesHandler
from cowork.models.setting import Setting
from cowork.services import mindshub_zdr, providers, quick_edit
from cowork.services.settings import SettingService


ACCOUNT = "synthetic-account-credential"


@pytest.fixture
def desktop(monkeypatch, private_inference_launch):
    """Exercise SettingService's real overlay without touching stored settings."""
    # These tests construct clients offline. Keep a developer's proxy settings
    # (including optional SOCKS transports) out of the provider fixtures.
    for name in ("http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    rows = [
        Setting(key="minds_url", value="https://previous.example.test/v1"),
        Setting(key="planning_provider", value="minds_cloud"),
        Setting(key="coding_provider", value="minds_cloud"),
        Setting(key="router_provider", value="minds_cloud"),
        Setting(key="jev_decisions_enabled", value="true"),
    ]
    monkeypatch.setattr(SettingService, "_fetch_all_rows", lambda self: rows)
    monkeypatch.setattr(runtime_credential, "_minds_credential", ACCOUNT)
    return private_inference_launch


def test_anton_builds_every_turn_provider_at_the_launch_origin(desktop):
    llm = providers.build_llm_client()
    for provider in (llm.planning_provider, llm.coding_provider, llm.router_provider):
        connection = provider.export_connection_info()
        assert connection.base_url == f"{desktop}/v1"
        assert connection.api_key == ACCOUNT


async def test_quick_edit_editor_and_decisions_use_the_launch_origin(desktop, monkeypatch):
    from anton.config.settings import AntonSettings

    monkeypatch.setitem(AntonSettings.model_config, "env_file", None)
    monkeypatch.setenv("ANTON_DECISIONS_MODEL", "jev")
    user, decisions = await quick_edit.decisions_for_scope(quick_edit.anton_quick_edit(), LOCAL_SCOPE)
    backend = await quick_edit.resolve_backend(LOCAL_SCOPE, user, decisions)
    editor = backend.llm.planning_provider.export_connection_info()
    assert (editor.base_url, editor.api_key) == (f"{desktop}/v1", ACCOUNT)
    assert (backend.route_base_url, backend.route_api_key) == (f"{desktop}/v1", ACCOUNT)


async def test_turn_and_addon_decisions_use_the_launch_origin(desktop, monkeypatch):
    decide = AsyncMock(return_value=jev_route.JevRoute(direct=True, p_direct=1.0))
    monkeypatch.setattr(jev_route, "decide", decide)
    ask = ResponsesHandler()._jev_gate(None)
    assert callable(ask)
    await ask([{"role": "user", "content": "hello"}])

    addon_target, _model = addon_route._jev_target(LOCAL_SCOPE)
    for target in (decide.await_args.kwargs["target"], addon_target):
        assert (target.url, target.api_key) == (f"{desktop}/v1/decisions", ACCOUNT)


def test_coding_model_discovery_requests_the_launch_origin(desktop, monkeypatch):
    requests = []

    def reply(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"data": [{"id": "model-a"}]})

    # Discovery uses only the engine registry. Leave workspace setup and the
    # service's maintenance thread out of this request.
    service = object.__new__(CodingService)
    service.registry = engine_registry
    monkeypatch.setattr(coding, "_service", lambda: service)
    client = httpx.Client(transport=httpx.MockTransport(reply))
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client)
    with get_open_session() as session:
        assert coding.models(session, LOCAL_SCOPE, engine_id="codex") == {"items": ["model-a"]}

    request, = requests
    assert str(request.url) == f"{desktop}/v1/models"
    assert request.headers["authorization"] == f"Bearer {ACCOUNT}"


async def test_codex_inference_builds_the_authenticated_launch_request(desktop, monkeypatch):
    requests = []

    def reply(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=b"ok")

    async def receive():
        return {"type": "http.request", "body": b"{}", "more_body": False}

    token = capability_tokens.mint(purpose="inference", session_id="desktop-origin-test")
    try:
        request = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/inference/responses",
                "query_string": b"",
                "headers": [(b"authorization", f"Bearer {token}".encode())],
            },
            receive=receive,
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            monkeypatch.setattr(inference_proxy, "_inference_client", lambda: client)
            with get_open_session() as session:
                response = await coding.inference_proxy("responses", request, session, LOCAL_SCOPE)
            assert response.status_code == 200
            assert b"".join([chunk async for chunk in response.body_iterator]) == b"ok"
    finally:
        capability_tokens.revoke(token=token)

    sent, = requests
    assert str(sent.url) == f"{desktop}/v1/responses"
    assert sent.headers["authorization"] == f"Bearer {ACCOUNT}"


async def test_recommended_models_reads_both_catalogs_from_the_launch_origin(desktop, monkeypatch):
    requests = []

    def reply(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"data": [{"id": "model-a"}]})

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kwargs: client(transport=httpx.MockTransport(reply), **kwargs)
    )
    monkeypatch.setattr(providers, "_minds_models_cache", OrderedDict())
    monkeypatch.setattr(settings_api, "persist_catalog_maps", lambda *args, **kwargs: None)
    # The ZDR read goes to auth's entitlements, not the catalogs this test checks.
    monkeypatch.setattr(mindshub_zdr, "zdr_state_for", AsyncMock(return_value=mindshub_zdr.ZdrState.OFF))

    result = await settings_api.recommended_models(FakeRequest(), LOCAL_SCOPE, refresh=True)

    assert result["recommendedModels"]["minds-cloud"] == ["model-a"]
    assert sorted(str(request.url) for request in requests) == [
        f"{desktop}/v1/models/",
        f"{desktop}/v1/models/?kind=audio",
        f"{desktop}/v1/models/?kind=image",
        f"{desktop}/v1/models/?kind=router",
        f"{desktop}/v1/models/?kind=video",
    ]
    assert all(request.headers["authorization"] == f"Bearer {ACCOUNT}" for request in requests)
