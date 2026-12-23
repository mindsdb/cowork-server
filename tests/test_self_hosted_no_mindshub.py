"""A self-hosted server forwards no MindsHub credential: the hub routes never
reach MindsHub there, even when the client sends X-MindsHub-Authorization.
A desktop server with the same header still forwards it."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from fastapi import HTTPException

import cowork.services.voice as voice
from cowork.api.v1.endpoints import comparisons as comparisons_ep
from cowork.api.v1.endpoints import mindshub_org_icons as org_icons_ep
from cowork.api.v1.endpoints import mindshub_usage as usage_ep
from cowork.api.v1.endpoints import mindshub_workspaces as workspaces_ep
from cowork.api.v1.endpoints import org_branding as branding_ep
from cowork.api.v1.endpoints import voice as voice_ep
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE
from cowork.services import browser
from cowork.services import comparison_usage
from cowork.services import mindshub_org_icons, mindshub_teams, mindshub_usage, mindshub_workspaces, org_branding
from cowork.services.mindshub_client import MindsHubAnswer, MindsHubReply
from cowork.services.mindshub_zdr import ZdrState
from _self_hosted import enable_self_hosted


def _session_jwt(subject: str) -> str:
    def part(value: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(value).encode()).rstrip(b"=").decode()

    return f"{part({'alg': 'RS256', 'typ': 'JWT'})}.{part({'sub': subject})}.c2lnbmF0dXJl"


HUB = _session_jwt("hub-user")


def _request() -> SimpleNamespace:
    return SimpleNamespace(
        headers={"X-MindsHub-Authorization": f"Bearer {HUB}"},
        state=SimpleNamespace(),
    )


@pytest.fixture(params=[True, False], ids=["self-hosted", "desktop"])
def self_hosted(request, monkeypatch):
    monkeypatch.delenv("COWORK_DEPLOYMENT_KIND", raising=False)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    if request.param:
        enable_self_hosted(monkeypatch)
    get_app_settings.cache_clear()
    yield request.param
    get_app_settings.cache_clear()


@pytest.fixture(autouse=True)
def _clean_caches():
    def clear():
        mindshub_usage.reset_cache_for_tests()
        mindshub_workspaces.reset_caches_for_tests()
        voice._status_cache.clear()
        org_branding._branding_cache.clear()
        mindshub_org_icons._cache.clear()

    clear()
    yield
    clear()


def _expect(sent: list[str], self_hosted: bool) -> None:
    if self_hosted:
        assert sent == []
    else:
        assert sent and set(sent) == {HUB}


def test_hub_usage(self_hosted, monkeypatch):
    sent: list[str] = []

    async def fake(path: str, bearer_token: str):
        sent.append(bearer_token)
        return None

    monkeypatch.setattr(mindshub_usage, "get_mindshub_json", fake)
    asyncio.run(usage_ep.get_mindshub_usage(_request(), LOCAL_SCOPE))
    _expect(sent, self_hosted)


def test_hub_workspaces(self_hosted, monkeypatch):
    sent: list[str] = []

    async def fake(path: str, bearer_token: str):
        sent.append(bearer_token)
        return None

    monkeypatch.setattr(mindshub_workspaces, "get_mindshub_json", fake)
    asyncio.run(workspaces_ep.get_mindshub_workspaces(_request(), LOCAL_SCOPE))
    _expect(sent, self_hosted)


def test_voice_status(self_hosted, monkeypatch):
    sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers["Authorization"].removeprefix("Bearer "))
        return httpx.Response(404)

    async def zdr_read(*, bearer_token, org_id, user_id):
        # The real read reaches MindsHub only with a bearer; OFF lets the status check run.
        if bearer_token:
            sent.append(bearer_token)
        return ZdrState.OFF

    monkeypatch.setattr(voice, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(voice_ep, "zdr_state", zdr_read)
    asyncio.run(voice_ep.voice_status(_request(), LOCAL_SCOPE))
    _expect(sent, self_hosted)


def test_comparison_usage(self_hosted, monkeypatch):
    sent: list[str] = []

    async def fake_gateway(conversation_id, bearer_token, *args, **kwargs):
        sent.append(bearer_token)
        return None, None

    async def fake_run_db(fn, *, scope):
        return [("a", "conv-a", [], None)] if fn.func is comparisons_ep._usage_sides else None

    monkeypatch.setattr(comparison_usage, "_gateway_usage", fake_gateway)
    monkeypatch.setattr(comparisons_ep, "run_db", fake_run_db)
    asyncio.run(comparisons_ep.get_comparison_usage(uuid4(), _request(), LOCAL_SCOPE))
    _expect(sent, self_hosted)


def test_org_branding(self_hosted, monkeypatch):
    sent: list[str] = []

    async def fake(path, bearer):
        sent.append(bearer)
        return MindsHubReply(MindsHubAnswer.UNREACHABLE)

    monkeypatch.setattr(org_branding, "get_mindshub_reply", fake)
    with contextlib.suppress(HTTPException):
        asyncio.run(branding_ep.get_org_branding(_request(), LOCAL_SCOPE))
    _expect(sent, self_hosted)


def test_org_icons(self_hosted, monkeypatch):
    sent: list[str] = []

    async def fake(path, bearer):
        sent.append(bearer)
        return MindsHubReply(MindsHubAnswer.UNREACHABLE)

    monkeypatch.setattr(mindshub_org_icons, "get_mindshub_reply", fake)
    asyncio.run(org_icons_ep.get_org_icons(_request(), LOCAL_SCOPE))
    _expect(sent, self_hosted)


def test_desktop_organization_off(self_hosted, monkeypatch):
    sent: list[str] = []

    async def fake(*, bearer_token, org_id, user_id):
        sent.append(bearer_token)
        return SimpleNamespace(reachable=False, browser=None, signed_out=False)

    monkeypatch.setattr(browser, "get_minds_credential", lambda: HUB)
    monkeypatch.setattr(mindshub_teams, "fetch_mindshub_permissions", fake)
    asyncio.run(browser.desktop_organization_off())
    _expect(sent, self_hosted)
