"""MindsHub's smart router (`auto`, `kind: "router"`) in Cowork's model catalog.

MindsHub lists routers only under ``?kind=router``. Cowork offers an enabled one
to the planning role and the composer, and never to the coding or summarization
roles, nor to any default or fallback.
"""
from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from pydantic import SecretStr
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

from cowork.api.v1.endpoints import settings as ep
from cowork.common.settings import user_settings as us
from cowork.common.settings.app_settings import MINDS_FREE_MODEL
from cowork.common.settings.user_settings import Provider, UserSettings
from cowork.db.scoped import LOCAL_SCOPE
from cowork.services import mindshub_zdr, providers
from cowork.services.settings import SettingService
from _fakes import FakeRequest, units_on_engine

AIR = MINDS_FREE_MODEL
AUTO = "auto"
AUTO_ROW = {"id": AUTO, "kind": "router", "provider": "mindshub", "label": "Auto", "enabled": True}


def _fetch(monkeypatch, by_query) -> tuple[providers.MindsModelListing, list[str]]:
    """A MindsHub fetch; ``by_query`` maps a query to (status, rows) or an exception to raise."""
    asked: list[str] = []

    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, **kw):
            query = url.partition("/models/")[2]
            asked.append(query)
            answer = by_query.get(query, (200, []))
            if isinstance(answer, BaseException):
                raise answer
            status, rows = answer
            return type("R", (), {"status_code": status, "json": staticmethod(lambda: {"data": rows})})()

    monkeypatch.setattr(providers.httpx, "AsyncClient", _Client)
    providers._minds_models_cache.clear()
    listing = asyncio.run(providers.fetch_minds_models("https://api.mindshub.ai", "mdb_test", mindshub=True))
    return listing, asked


@pytest.fixture(autouse=True)
def empty_listing_cache():
    providers._minds_models_cache.clear()
    yield
    providers._minds_models_cache.clear()


# ── The listing ───────────────────────────────────────────────────────


def test_routers_are_asked_for_by_kind_and_listed_after_the_chat_models(monkeypatch):
    listing, asked = _fetch(monkeypatch, {
        "": (200, [{"id": AIR, "kind": "chat", "enabled": True}]),
        "?kind=router": (200, [
            {**AUTO_ROW, "reasoning_efforts": ["low"], "default_for": ["planning"], "covered_by_tier": "free"},
            {"id": "stray", "kind": "chat"},
        ]),
    })

    assert sorted(asked) == ["", "?kind=image", "?kind=router"]
    assert listing.ids == [AIR, AUTO]
    assert listing.enabled == {AIR: True, AUTO: True}
    assert listing.router_models == (AUTO,)
    assert listing.labels == {AUTO: "Auto"}
    assert listing.providers == {AUTO: "mindshub"}
    assert listing.covered_by_tier == {AUTO: "free"}
    # A router takes no effort and is never a role's default.
    assert AUTO not in listing.efforts
    assert listing.role_defaults == {}


@pytest.mark.parametrize("row", [
    {**AUTO_ROW, "enabled": False, "disabled_reason": "model_restricted"},
    {k: v for k, v in AUTO_ROW.items() if k != "enabled"},
])
def test_a_router_the_caller_cannot_use_is_never_listed(monkeypatch, row):
    listing, _ = _fetch(monkeypatch, {"": (200, [{"id": AIR, "enabled": True}]), "?kind=router": (200, [row])})

    assert listing.ids == [AIR]
    assert listing.router_models == ()
    assert listing.disabled_reasons == {}


@pytest.mark.parametrize("failure", [(503, []), (200, "not rows"), RuntimeError("boom")])
def test_a_failed_router_request_lists_no_routers_but_keeps_the_listing(monkeypatch, failure):
    listing, _ = _fetch(monkeypatch, {"": (200, [{"id": AIR, "enabled": True}]), "?kind=router": failure})

    assert listing.ids == [AIR]
    assert listing.router_models == ()


def test_a_listing_with_only_a_router_is_a_failure(monkeypatch):
    listing, _ = _fetch(monkeypatch, {"": (200, []), "?kind=router": (200, [AUTO_ROW])})

    assert listing.ids is None


def test_a_custom_endpoint_is_never_asked_for_routers(monkeypatch):
    asked = []

    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, **kw):
            asked.append(url)
            return type("R", (), {"status_code": 200, "json": staticmethod(lambda: {"data": [{"id": "llama"}]})})()

    monkeypatch.setattr(providers.httpx, "AsyncClient", _Client)
    listing = asyncio.run(providers.fetch_minds_models("https://byo.example/v1", "sk"))

    assert asked == ["https://byo.example/v1/models/"]
    assert listing.router_models == ()


# ── Write-time validation ────────────────────────────────────────────


def _listing_with_router():
    return providers.MindsModelListing(
        [AIR, AUTO], {}, {AIR: True, AUTO: True}, {}, {}, {}, {}, {}, {}, {}, (AUTO,)
    )


@pytest.mark.parametrize("key, rejected", [
    ("planning_model", False), ("coding_model", True), ("router_model", True),
])
def test_a_router_is_rejected_for_every_role_but_planning(monkeypatch, key, rejected):
    monkeypatch.setattr(providers, "fetch_minds_models", AsyncMock(return_value=_listing_with_router()))
    settings = UserSettings.model_validate(dict(
        minds_api_key="sk-test", minds_url="https://api.mindshub.ai",
        planning_provider=Provider.MINDS_CLOUD, coding_provider=Provider.MINDS_CLOUD,
        router_provider=Provider.MINDS_CLOUD,
    ))

    reason = asyncio.run(providers.model_value_rejection(settings, key, AUTO))

    assert (reason is not None) is rejected
    if rejected:
        assert "picks a model per request" in reason


# ── Resolution ───────────────────────────────────────────────────────


def _minds(**kw) -> UserSettings:
    return UserSettings(
        planning_provider=Provider.MINDS_CLOUD,
        coding_provider=Provider.MINDS_CLOUD,
        router_provider=Provider.MINDS_CLOUD,
        minds_api_key=SecretStr("mdb_test"),
        minds_router_models=json.dumps([AUTO]),
        **kw,
    )


@pytest.fixture(params=["local", "org"])
def tenancy(request, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", request.param)
    us.get_app_settings.cache_clear()
    yield request.param
    us.get_app_settings.cache_clear()


def test_a_router_ranked_first_never_starts_a_role(tenancy):
    # The declared defaults are locked, so every role walks the map, which ranks the router first.
    s = _minds(
        minds_model_enabled=json.dumps({AUTO: True, "sonnet": True, AIR: False}),
        minds_role_defaults=json.dumps({"planning": "opus", "coding": "opus", "router": "opus"}),
    )

    for model in (s.planning_model, s.coding_model, s.router_model, s.resolved_gate_model):
        assert model != AUTO


def test_a_planning_pin_on_the_router_is_kept():
    s = _minds(planning_model=AUTO, minds_model_enabled=json.dumps({AIR: True, AUTO: True}))

    assert s.resolved_planning_model == AUTO


def test_a_locked_planning_pin_never_falls_back_to_the_router():
    s = _minds(planning_model="opus", minds_model_enabled=json.dumps({AUTO: True, "opus": False, AIR: True}))

    assert s.resolved_planning_model == AIR


@pytest.mark.parametrize("role", ["coding", "router"])
def test_a_stored_router_pin_on_another_role_falls_back(role):
    s = _minds(**{f"{role}_model": AUTO}, minds_model_enabled=json.dumps({AUTO: True, AIR: True}))

    assert getattr(s, f"resolved_{role}_model") == AIR


def test_the_zdr_coding_fallback_skips_the_router(monkeypatch):
    from cowork.turnqueue import producer

    s = UserSettings(
        planning_provider=Provider.MINDS_CLOUD,
        coding_provider=Provider.ANTHROPIC,
        minds_api_key=SecretStr("mdb_test"),
        anthropic_api_key=SecretStr("sk-ant-test"),
        minds_router_models=json.dumps([AUTO]),
        minds_model_enabled=json.dumps({AUTO: True, AIR: True, "sonnet": True}),
        minds_model_zdr_blocked=json.dumps([AIR]),
    )

    assert producer.turn_coding_model(s) == "sonnet"


def test_a_web_turn_sends_no_effort_for_the_router():
    from cowork.turnqueue import producer

    s = _minds(planning_model=AUTO, planning_reasoning_effort="high")

    assert producer._turn_effort(AUTO, "high", s, org_id="org", user_id="u") is None
    assert producer._turn_effort(AIR, "high", s, org_id=None, user_id=None) == "high"


# ── The picker ───────────────────────────────────────────────────────


@pytest.fixture()
def session(monkeypatch):
    import cowork.models.setting  # noqa: F401

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    units_on_engine(monkeypatch, engine)
    monkeypatch.setattr(mindshub_zdr, "zdr_state_for", AsyncMock(return_value=mindshub_zdr.ZdrState.OFF))
    with Session(engine) as s:
        service = SettingService(s, LOCAL_SCOPE)
        for key, value in {
            "minds_api_key": "mdb_desktop", "minds_url": "https://api.mindshub.ai",
            "planning_provider": "minds_cloud", "coding_provider": "minds_cloud",
        }.items():
            service.upsert_setting(key, value)
        yield s


def _picker(monkeypatch, by_query) -> dict:
    _fetch(monkeypatch, by_query)
    providers._minds_models_cache.clear()
    return asyncio.run(ep.recommended_models(FakeRequest(), LOCAL_SCOPE))


def test_the_picker_names_the_routers_and_a_failed_listing_keeps_them(session, monkeypatch):
    live = _picker(monkeypatch, {
        "": (200, [{"id": AIR, "enabled": True, "default_for": ["planning", "coding", "router"]}]),
        "?kind=router": (200, [AUTO_ROW]),
    })

    assert live["recommendedModels"]["minds-cloud"] == [AIR, AUTO]
    assert live["routerModels"] == [AUTO]
    assert live["modelEnabled"][AUTO] is True
    assert live["modelLabels"][AUTO] == "Auto"
    assert AUTO not in live["modelEfforts"]
    assert AUTO not in live["recommendedPair"]["minds-cloud"]
    stored = SettingService(session, LOCAL_SCOPE).load()
    assert json.loads(stored.minds_router_models) == [AUTO]
    assert json.loads(stored.minds_model_enabled) == {AIR: True, AUTO: True}

    failed = _picker(monkeypatch, {"": (503, [])})

    assert failed["mindsCatalog"] == "stored"
    assert failed["routerModels"] == [AUTO]


def test_a_listing_without_routers_clears_the_stored_ones(session, monkeypatch):
    _picker(monkeypatch, {"": (200, [{"id": AIR, "enabled": True}]), "?kind=router": (200, [AUTO_ROW])})

    payload = _picker(monkeypatch, {"": (200, [{"id": AIR, "enabled": True}])})

    assert payload["routerModels"] == []
    assert json.loads(SettingService(session, LOCAL_SCOPE).load().minds_router_models) == []
