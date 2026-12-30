"""The decisions model comes from the provider and the choice drives every decision (ENG-5770).

MindsHub lists its decisions models on ``/v1/models`` as ``kind: "decision"``
rows (Jev today, Liquid's d1 models once the catalog publishes them). They never
reach a chat role, but they are the decision-model picker's list
(``decisionModels`` on /settings/recommended-models), and the one chosen in
Settings (``decision_model``) is what every decision asks while MindsHub lists
it (``jev_route.decision_model_for``). Jev (``jev_route_model``) is only the
default: nothing chosen, or a choice MindsHub no longer lists.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import SecretStr
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

from cowork.common.settings.app_settings import MINDS_FREE_MODEL
from cowork.common.settings.user_settings import Provider, UserSettings
from cowork.db.scoped import LOCAL_SCOPE
from cowork.handlers import jev_route
from cowork.services.providers import MindsModelListing
from _fakes import FakeRequest, units_on_engine

DECISIONS = {"jev-1.13.0": True, "jev": True, "d1.3": False}


# ── the listing ────────────────────────────────────────────────────────────


def _fetch(monkeypatch, rows):
    from cowork.services import providers

    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, **kw):
            data = rows if not url.partition("/models/")[2] else []
            return type("R", (), {"status_code": 200, "json": staticmethod(lambda: {"data": data})})()

    monkeypatch.setattr(providers.httpx, "AsyncClient", _Client)
    providers._minds_models_cache.clear()
    return asyncio.run(providers.fetch_minds_models("https://api.mindshub.ai", "mdb_test", mindshub=True))


def test_decision_rows_are_listed_apart_and_never_as_chat_models(monkeypatch):
    listing = _fetch(monkeypatch, [
        {"id": "sonnet", "kind": "chat"},
        {"id": "jev-1.13.0", "kind": "decision", "enabled": True, "label": "Jev 1.13.0"},
        {"id": "jev", "kind": "decision", "label": "Jev"},
        {"id": "d1.3", "kind": "decision", "enabled": False},
        {"id": "embed-small", "kind": "embedding"},
    ])

    assert listing.ids == ["sonnet"]
    assert dict(listing.decision_models) == DECISIONS
    assert list(listing.decision_models) == ["jev-1.13.0", "jev", "d1.3"]
    assert listing.labels["jev-1.13.0"] == "Jev 1.13.0"


def test_a_listing_without_decision_rows_has_none():
    assert dict(MindsModelListing(["sonnet"], {}, {}, {}, {}, {}, {}, {}, {}, {}).decision_models) == {}


# ── the resolver ───────────────────────────────────────────────────────────


def _minds(**kw) -> UserSettings:
    return UserSettings(planning_provider=Provider.MINDS_CLOUD, minds_api_key="k", **kw)


@pytest.mark.parametrize(("chosen", "listed", "expected"), [
    ("", DECISIONS, "jev"),  # nothing chosen: the default
    ("jev-1.13.0", DECISIONS, "jev-1.13.0"),  # chosen and listed
    ("d1.3-ultra", DECISIONS, "jev"),  # no longer listed
    ("d1.3", DECISIONS, "jev"),  # listed but locked for the caller
    ("jev-1.13.0", {}, "jev"),  # no listing stored yet: the default
])
def test_the_chosen_decisions_model_while_mindshub_lists_it(chosen, listed, expected):
    settings = _minds(decision_model=chosen, minds_decision_model_enabled=json.dumps(listed))
    assert jev_route.decision_model_for(settings) == expected


def test_the_organizations_own_model_takes_its_name_as_typed():
    settings = _minds(
        decision_model="my-model", decision_model_url="https://own.example/decide",
        decision_model_api_key=SecretStr("own-key"), minds_decision_model_enabled=json.dumps(DECISIONS),
    )
    assert jev_route.decision_model_for(settings) == "my-model"


# ── every decision asks it ─────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_chat_route_gate_asks_the_chosen_model(monkeypatch):
    import cowork.handlers.responses as responses
    from cowork.handlers.responses import ResponsesHandler

    settings = SimpleNamespace(
        resolved_planning_provider=Provider.MINDS_CLOUD, resolved_router_provider=Provider.MINDS_CLOUD,
        jev_decisions_enabled=True, minds_url="https://api.mindshub.ai", resolved_planning_model="opus",
        decision_model_url="", decision_model_api_key=None, decision_model="jev-1.13.0",
        _minds_decision_enabled_map=lambda: DECISIONS,
        resolved_web_search_provider=responses.WebSearchProvider.MINDSHUB, web_search_api_key=None,
        web_search_base_url="",
    )
    monkeypatch.setattr(responses, "get_user_settings", lambda *_a, **_k: settings)
    monkeypatch.setattr(responses, "inference_api_key_str", lambda *_a, **_k: "stored")
    seen = {}

    async def fake_decide(**kwargs):
        seen.update(kwargs)
        return jev_route.JevRoute(direct=True, p_direct=0.9)

    monkeypatch.setattr(jev_route, "decide", fake_decide)
    ask = ResponsesHandler()._jev_gate(None)
    await ask([{"role": "user", "content": "hi"}])

    assert seen["model"] == "jev-1.13.0"


@pytest.mark.parametrize(("chosen", "expected"), [("jev-1.13.0", "jev-1.13.0"), ("gone", "jev")])
def test_the_addon_route_asks_the_chosen_model(monkeypatch, chosen, expected):
    from cowork.common.settings import user_settings
    from cowork.handlers import addon_route

    settings = _minds(decision_model=chosen, minds_decision_model_enabled=json.dumps(DECISIONS))
    monkeypatch.setattr(user_settings, "get_user_settings", lambda *_a, **_k: settings)
    monkeypatch.setattr(user_settings, "inference_api_key_str", lambda *_a, **_k: "stored")

    _target, model = addon_route._jev_target(LOCAL_SCOPE)

    assert model == expected


def test_decisions_to_ask_answers_the_chosen_model_on_mindshub():
    """/decide and the voice call's intent, route and steps all ask quick_edit.decisions_to_ask."""
    from cowork.services import quick_edit
    from cowork.services.quick_edit import AntonQuickEdit

    anton = AntonQuickEdit(
        route_request=None, run_quick_edit=None, checkers=None, workspace_cls=None,
        decisions_available=lambda s: True,
        decisions_config=lambda s: ("https://api.mindshub.ai/v1", s.minds_api_key, "jev"),
    )
    chosen = _minds(decision_model="jev-1.13.0", minds_decision_model_enabled=json.dumps(DECISIONS))
    assert quick_edit.decisions_for(anton, chosen).model == "jev-1.13.0"
    unlisted = _minds(decision_model="d1.3-ultra", minds_decision_model_enabled=json.dumps(DECISIONS))
    assert quick_edit.decisions_for(anton, unlisted).model == "jev"


# ── the picker endpoint ────────────────────────────────────────────────────


@pytest.fixture()
def session(monkeypatch):
    import cowork.models.setting  # noqa: F401

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    units_on_engine(monkeypatch, engine)
    with Session(engine) as s:
        yield s


@pytest.fixture(autouse=True)
def zdr_off(monkeypatch):
    from cowork.services.mindshub_zdr import ZdrState

    async def _off(**_kwargs):
        return ZdrState.OFF

    monkeypatch.setattr("cowork.services.mindshub_zdr.zdr_state_for", _off)


def _picker(session, monkeypatch, listing, **stored) -> dict:
    from cowork.api.v1.endpoints import settings as ep
    from cowork.services.settings import SettingService

    async def fake_fetch(base_url, api_key, force_refresh=False, tenant_key=None, **_kw):
        return listing

    monkeypatch.setattr(ep, "fetch_minds_models", fake_fetch)
    service = SettingService(session, LOCAL_SCOPE)
    service.upsert_setting("minds_api_key", "mdb_desktop")
    for key, value in stored.items():
        service.upsert_setting(key, value)
    return asyncio.run(ep.recommended_models(FakeRequest(), LOCAL_SCOPE))


def _listing(decision_models) -> MindsModelListing:
    return MindsModelListing(
        [MINDS_FREE_MODEL, "sonnet"], {}, {MINDS_FREE_MODEL: True, "sonnet": True}, {"jev-1.13.0": "Jev 1.13.0"},
        {}, {}, {}, {}, {}, {}, decision_models=decision_models,
    )


def test_the_picker_lists_the_providers_decisions_models(session, monkeypatch):
    payload = _picker(session, monkeypatch, _listing(DECISIONS), decision_model="jev-1.13.0")

    assert payload["decisionModels"] == ["jev-1.13.0", "jev", "d1.3"]
    assert payload["decisionModelDefault"] == "jev"
    assert payload["modelEnabled"]["d1.3"] is False
    assert payload["modelLabels"]["jev-1.13.0"] == "Jev 1.13.0"
    assert payload["routing"]["decisionModel"] == "jev-1.13.0"
    # Never offered to a chat role.
    assert "jev" not in payload["recommendedModels"]["minds-cloud"]

    from cowork.services.settings import SettingService

    stored = json.loads(SettingService(session, LOCAL_SCOPE).load().minds_decision_model_enabled)
    assert stored == DECISIONS


def test_a_choice_the_provider_stopped_listing_falls_back_to_jev(session, monkeypatch):
    payload = _picker(session, monkeypatch, _listing({"jev": True}), decision_model="d1.3-ultra")

    assert payload["decisionModels"] == ["jev"]
    assert payload["routing"]["decisionModel"] == "jev"


def test_no_decisions_models_no_picker_list(session, monkeypatch):
    payload = _picker(session, monkeypatch, _listing({}))

    assert payload["decisionModels"] == []
    assert "decisionModelDefault" not in payload
