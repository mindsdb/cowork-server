"""MindsHub's smart router (`auto`, `kind: "router"`) in Cowork's model catalog.

MindsHub lists routers only under ``?kind=router``. Cowork offers an enabled one
to every chat role and the composer, and never to any default or fallback.
"""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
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
    providers._router_display.clear()
    yield
    providers._minds_models_cache.clear()
    providers._router_display.clear()


# ── The listing ───────────────────────────────────────────────────────


def test_routers_are_asked_for_by_kind_and_listed_after_the_chat_models(monkeypatch):
    listing, asked = _fetch(monkeypatch, {
        "": (200, [{"id": AIR, "kind": "chat", "enabled": True}]),
        "?kind=router": (200, [
            {**AUTO_ROW, "reasoning_efforts": ["low"], "default_for": ["planning"], "covered_by_tier": "free"},
            {"id": "stray", "kind": "chat"},
        ]),
    })

    assert sorted(asked) == ["", "?kind=audio", "?kind=image", "?kind=router", "?kind=video"]
    assert listing.ids == [AIR, AUTO]
    assert listing.enabled == {AIR: True, AUTO: True}
    assert listing.router_models == (AUTO,)
    assert listing.labels == {AUTO: "Auto"}
    assert listing.providers == {AUTO: "mindshub"}
    assert listing.covered_by_tier == {AUTO: "free"}
    # A router takes no effort and is never a role's default.
    assert AUTO not in listing.efforts
    assert listing.role_defaults == {}


def test_a_locked_router_is_parsed_like_any_locked_row(monkeypatch):
    row = {**AUTO_ROW, "enabled": False, "disabled_reason": "model_restricted"}
    listing, _ = _fetch(monkeypatch, {"": (200, [{"id": AIR, "enabled": True}]), "?kind=router": (200, [row])})

    assert listing.ids == [AIR, AUTO]
    assert listing.enabled == {AIR: True, AUTO: False}
    assert listing.router_models == (AUTO,)
    assert listing.disabled_reasons == {AUTO: "model_restricted"}
    assert listing.routers_known is True


@pytest.mark.parametrize("failure", [(503, []), (200, "not rows"), RuntimeError("boom")])
def test_a_failed_router_request_leaves_routers_unknown_but_keeps_the_listing(monkeypatch, caplog, failure):
    with caplog.at_level("WARNING", logger=providers.logger.name):
        listing, _ = _fetch(monkeypatch, {"": (200, [{"id": AIR, "enabled": True}]), "?kind=router": failure})

    assert listing.ids == [AIR]
    assert listing.router_models == ()
    assert listing.routers_known is False
    logged = [r for r in caplog.records if getattr(r, "event", None) in ("model_listing_fetch_failed", "router_listing_fetch_failed")]
    assert [(r.levelname, r.event) for r in logged] == [("WARNING", "router_listing_fetch_failed")]


def test_a_failed_listing_logs_only_its_own_failure_even_when_routers_fail_too(monkeypatch, caplog):
    with caplog.at_level("WARNING", logger=providers.logger.name):
        listing, _ = _fetch(monkeypatch, {"": (503, []), "?kind=router": (503, [])})

    assert listing.ids is None
    events = [getattr(r, "event", None) for r in caplog.records]
    assert events == ["model_listing_fetch_failed"]


def _slow_router_client(
    monkeypatch, cancelled: list, *, chat_waits: bool = False, chat_status: int = 200,
    chat_delay: float = 0.0, router_delay: float = 60.0,
):
    """A MindsHub whose router fetch answers after ``router_delay``; ``chat_waits`` makes the chat fetch hang too."""
    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, **kw):
            query = url.partition("/models/")[2]
            if query == "?kind=router" or chat_waits:
                try:
                    await asyncio.sleep(router_delay if query == "?kind=router" else 60)
                except asyncio.CancelledError:
                    cancelled.append(query)
                    raise
            elif query == "" and chat_delay:
                await asyncio.sleep(chat_delay)
            rows = {"": [{"id": AIR, "enabled": True}], "?kind=router": [AUTO_ROW]}.get(query, [])
            status = chat_status if query == "" else 200
            return type("R", (), {"status_code": status, "json": staticmethod(lambda: {"data": rows})})()

    monkeypatch.setattr(providers.httpx, "AsyncClient", _Client)


def _run_listing() -> providers.MindsModelListing:
    async def run():
        listing = await asyncio.wait_for(
            providers.fetch_minds_models("https://api.mindshub.ai", "mdb_test", mindshub=True), 2
        )
        await asyncio.sleep(0)
        return listing

    return asyncio.run(run())


def test_a_slow_router_fetch_barely_delays_the_listing(monkeypatch, caplog):
    cancelled: list = []
    _slow_router_client(monkeypatch, cancelled)
    # Model an instant chat response. A busy worker can otherwise inflate the
    # grace period by the time it took to schedule the fake requests.
    # Only the provider sees this clock. asyncio still enforces real deadlines.
    monkeypatch.setattr(providers, "time", SimpleNamespace(monotonic=lambda: 0.0))
    monkeypatch.setattr(providers, "_ROUTER_MODELS_GRACE_S", 0.05)

    with caplog.at_level("WARNING", logger=providers.logger.name):
        listing = _run_listing()

    assert listing.ids == [AIR]
    assert listing.routers_known is False
    assert cancelled == ["?kind=router"]
    (logged,) = [r for r in caplog.records if getattr(r, "event", None) == "router_listing_fetch_failed"]
    assert (logged.reason, logged.error_type) == ("timeout", "TimeoutError")


def test_the_grace_scales_with_how_long_the_chat_fetch_took(monkeypatch):
    # Router answers 0.2s after chat; a fixed 0.05s grace would miss it, the scaled one
    # (as long again as chat took) catches it with 0.2s to spare.
    _slow_router_client(monkeypatch, [], chat_delay=0.4, router_delay=0.6)
    monkeypatch.setattr(providers, "_ROUTER_MODELS_GRACE_S", 0.05)

    listing = _run_listing()

    assert listing.router_models == (AUTO,)
    assert listing.routers_known is True


def test_a_failed_listing_does_not_wait_for_the_router_fetch(monkeypatch, caplog):
    cancelled: list = []
    _slow_router_client(monkeypatch, cancelled, chat_status=503)
    monkeypatch.setattr(providers, "_ROUTER_MODELS_GRACE_S", 1.5)

    started = time.monotonic()
    with caplog.at_level("WARNING", logger=providers.logger.name):
        listing = _run_listing()

    assert time.monotonic() - started < 1.0
    assert listing.ids is None
    assert cancelled == ["?kind=router"]
    assert [getattr(r, "event", None) for r in caplog.records] == ["model_listing_fetch_failed"]


def test_a_cancelled_listing_cancels_the_router_fetch(monkeypatch):
    cancelled: list = []
    _slow_router_client(monkeypatch, cancelled, chat_waits=True)

    async def run():
        task = asyncio.ensure_future(
            providers.fetch_minds_models("https://api.mindshub.ai", "mdb_test", mindshub=True)
        )
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)

    asyncio.run(run())

    assert "?kind=router" in cancelled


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


@pytest.mark.parametrize("value", [AUTO, f"latest:{AUTO}"])
@pytest.mark.parametrize("key", ["planning_model", "coding_model", "router_model"])
def test_a_router_is_accepted_for_every_chat_role(monkeypatch, key, value):
    monkeypatch.setattr(providers, "fetch_minds_models", AsyncMock(return_value=_listing_with_router()))
    settings = UserSettings.model_validate(dict(
        minds_api_key="sk-test", minds_url="https://api.mindshub.ai",
        planning_provider=Provider.MINDS_CLOUD, coding_provider=Provider.MINDS_CLOUD,
        router_provider=Provider.MINDS_CLOUD,
    ))

    assert asyncio.run(providers.model_value_rejection(settings, key, value)) is None


@pytest.mark.parametrize("key", ["planning_model", "coding_model", "router_model"])
def test_a_stored_router_is_accepted_when_the_listing_fails(monkeypatch, key):
    monkeypatch.setattr(providers, "fetch_minds_models", AsyncMock(return_value=providers._empty_listing()))
    settings = UserSettings.model_validate(dict(
        minds_api_key="sk-test", minds_url="https://api.mindshub.ai",
        planning_provider=Provider.MINDS_CLOUD, coding_provider=Provider.MINDS_CLOUD,
        router_provider=Provider.MINDS_CLOUD, minds_router_models=json.dumps([AUTO]),
    ))

    assert asyncio.run(providers.model_value_rejection(settings, key, AUTO)) is None


@pytest.mark.parametrize("key", ["planning_model", "coding_model", "router_model"])
@pytest.mark.parametrize("stored_enabled, allowed", [(True, True), (False, False)])
def test_a_carried_router_can_be_picked_while_its_fetch_fails(monkeypatch, stored_enabled, allowed, key):
    # The picker offers the stored router, so saving it must not be refused as unknown.
    listing = providers.MindsModelListing(
        [AIR], {}, {AIR: True}, {}, {}, {}, {}, {}, {}, {}, ()
    )._replace(routers_known=False)
    monkeypatch.setattr(providers, "fetch_minds_models", AsyncMock(return_value=listing))
    settings = UserSettings.model_validate(dict(
        minds_api_key="sk-test", minds_url="https://api.mindshub.ai",
        planning_provider=Provider.MINDS_CLOUD, coding_provider=Provider.MINDS_CLOUD,
        router_provider=Provider.MINDS_CLOUD, minds_router_models=json.dumps([AUTO]),
        minds_model_enabled=json.dumps({AIR: True, AUTO: stored_enabled}),
    ))

    reason = asyncio.run(providers.model_value_rejection(settings, key, AUTO))

    assert (reason is None) is allowed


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


@pytest.mark.parametrize("role", ["planning", "coding", "router"])
def test_a_pin_on_the_router_is_kept(role):
    s = _minds(**{f"{role}_model": AUTO}, minds_model_enabled=json.dumps({AIR: True, AUTO: True}))

    assert getattr(s, f"resolved_{role}_model") == AUTO


@pytest.mark.parametrize("role", ["planning", "coding", "router"])
def test_a_locked_pin_never_falls_back_to_the_router(role):
    s = _minds(**{f"{role}_model": "opus"}, minds_model_enabled=json.dumps({AUTO: True, "opus": False, AIR: True}))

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


def test_a_zdr_web_turn_keeps_a_coding_pin_on_the_router():
    from cowork.turnqueue import producer

    s = _minds(
        coding_model=AUTO,
        minds_model_enabled=json.dumps({AUTO: True, AIR: True, "sonnet": True}),
        minds_model_zdr_blocked=json.dumps([AIR]),
    )

    assert producer.turn_coding_model(s) == AUTO


def test_a_web_turn_sends_no_effort_for_the_router():
    from cowork.turnqueue import producer

    s = _minds(planning_model=AUTO, planning_reasoning_effort="high")

    assert producer._turn_effort(AUTO, "high", s, org_id="org", user_id="u") is None
    assert producer._turn_effort(AIR, "high", s, org_id=None, user_id=None) == "high"


def test_a_web_turn_sends_no_effort_for_a_router_only_the_cached_listing_names(monkeypatch):
    from cowork.turnqueue import producer

    monkeypatch.setattr(providers, "cached_org_model_catalog", lambda **kw: _listing_with_router())
    s = _minds(planning_model=AUTO)
    s.minds_router_models = "[]"

    assert producer._turn_effort(AUTO, "high", s, org_id="org", user_id="u") is None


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


def test_a_retired_router_leaves_the_picker_and_the_router_list(session, monkeypatch):
    _picker(monkeypatch, {"": (200, [{"id": AIR, "enabled": True}]), "?kind=router": (200, [AUTO_ROW])})

    payload = _picker(monkeypatch, {"": (200, [{"id": AIR, "enabled": True}]), "?kind=router": (200, [])})

    assert payload["routerModels"] == []
    stored = SettingService(session, LOCAL_SCOPE).load()
    assert json.loads(stored.minds_model_enabled) == {AIR: True}
    # A router fetch that answered replaces the list.
    assert json.loads(stored.minds_router_models) == []


def test_a_router_id_listed_as_a_chat_model_leaves_the_router_list(session, monkeypatch):
    _picker(monkeypatch, {"": (200, [{"id": AIR, "enabled": True}]), "?kind=router": (200, [AUTO_ROW])})

    # The router fetch fails, but the chat listing now names `auto` as a chat model.
    _picker(monkeypatch, {
        "": (200, [{"id": AIR, "enabled": True}, {"id": AUTO, "kind": "chat", "enabled": True}]),
        "?kind=router": (503, []),
    })

    stored = SettingService(session, LOCAL_SCOPE).load()
    assert json.loads(stored.minds_router_models) == []
    assert json.loads(stored.minds_model_enabled) == {AIR: True, AUTO: True}


def test_a_carried_router_keeps_the_value_stored_at_write_time(session, monkeypatch):
    from cowork.db.units import run_db
    from cowork.services.model_list_refresh import persist_catalog_maps

    _picker(monkeypatch, {"": (200, [{"id": AIR, "enabled": True}]), "?kind=router": (200, [AUTO_ROW])})
    service = SettingService(session, LOCAL_SCOPE)
    service.upsert_setting("minds_model_enabled", json.dumps({AIR: False, AUTO: False}))
    stale = service.load()
    # A newer write lands between the refresh's read and its write.
    service.upsert_setting("minds_model_enabled", json.dumps({AIR: True, AUTO: True}))
    session.commit()
    listing = providers.MindsModelListing(
        [AIR], {}, {AIR: True}, {}, {}, {}, {}, {}, {}, {}, routers_known=False,
    )

    asyncio.run(run_db(
        lambda unit: persist_catalog_maps(unit, prior=stale, listing=listing, write_availability=True),
        scope=LOCAL_SCOPE,
    ))

    session.expire_all()
    stored = SettingService(session, LOCAL_SCOPE).load()
    assert json.loads(stored.minds_model_enabled) == {AIR: True, AUTO: True}
    assert json.loads(stored.minds_router_models) == [AUTO]


@pytest.mark.parametrize("failure", [(503, []), RuntimeError("boom")])
def test_a_failed_router_fetch_keeps_the_stored_routers(session, monkeypatch, failure):
    _picker(monkeypatch, {"": (200, [{"id": AIR, "enabled": True}]), "?kind=router": (200, [AUTO_ROW])})

    payload = _picker(monkeypatch, {"": (200, [{"id": AIR, "enabled": True}]), "?kind=router": failure})

    assert payload["recommendedModels"]["minds-cloud"] == [AIR, AUTO]
    assert payload["routerModels"] == [AUTO]
    assert payload["modelEnabled"][AUTO] is True
    # Shown as the last router fetch named it.
    assert (payload["modelLabels"][AUTO], payload["modelProviders"][AUTO]) == ("Auto", "mindshub")
    stored = SettingService(session, LOCAL_SCOPE).load()
    assert json.loads(stored.minds_model_enabled) == {AIR: True, AUTO: True}
    assert json.loads(stored.minds_router_models) == [AUTO]


def test_a_desktop_warm_with_a_failed_router_fetch_keeps_the_stored_routers(session, monkeypatch):
    _picker(monkeypatch, {"": (200, [{"id": AIR, "enabled": True}]), "?kind=router": (200, [AUTO_ROW])})
    _fetch(monkeypatch, {"": (200, [{"id": AIR, "enabled": True}]), "?kind=router": (503, [])})
    providers._minds_models_cache.clear()

    asyncio.run(providers.warm_enabled_model_map(session, LOCAL_SCOPE))

    stored = SettingService(session, LOCAL_SCOPE).load()
    assert json.loads(stored.minds_model_enabled) == {AIR: True, AUTO: True}
    assert json.loads(stored.minds_router_models) == [AUTO]


def test_a_disabled_router_is_hidden_from_the_picker(session, monkeypatch):
    locked = {**AUTO_ROW, "enabled": False, "disabled_reason": "wallet_empty"}
    payload = _picker(monkeypatch, {"": (200, [{"id": AIR, "enabled": True}]), "?kind=router": (200, [locked])})

    assert payload["recommendedModels"]["minds-cloud"] == [AIR]
    assert payload["routerModels"] == []
    assert AUTO not in payload["modelEnabled"]
    assert AUTO not in payload["modelDisabledReasons"]
    # Stored like any locked model, and as a router.
    stored = SettingService(session, LOCAL_SCOPE).load()
    assert json.loads(stored.minds_model_enabled) == {AIR: True, AUTO: False}
    assert json.loads(stored.minds_router_models) == [AUTO]

    failed = _picker(monkeypatch, {"": (503, [])})

    assert failed["recommendedModels"]["minds-cloud"] == [AIR]
    assert failed["routerModels"] == []


# ── Org members with different model rules ───────────────────────────

ORG = "org-router"
MEMBER_A = "u-restricted"
MEMBER_B = "u-allowed"


def _org_listing(*, restricted: bool, routers_known: bool = True) -> providers.MindsModelListing:
    enabled = {AIR: True, AUTO: not restricted} if routers_known else {AIR: True}
    reasons = {AUTO: "model_restricted"} if restricted and routers_known else {}
    ids = [AIR, AUTO] if routers_known else [AIR]
    return providers.MindsModelListing(
        ids, {}, enabled, {}, {}, {}, {}, reasons, {}, {},
        (AUTO,) if routers_known else (), routers_known=routers_known,
    )


@pytest.fixture()
def org(session, monkeypatch):
    """Org tenancy; ``state`` says who is restricted and whether the router fetch fails."""
    from cowork.db.scoped import TenantScope

    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    us.get_app_settings.cache_clear()
    state = {"restricted": {MEMBER_A}, "routers_known": True}

    async def fake_org_catalog(*, org_id, user_id, bearer_token, refresh=False):
        return _org_listing(restricted=user_id in state["restricted"], routers_known=state["routers_known"])

    monkeypatch.setattr(ep, "fetch_org_model_catalog", fake_org_catalog)

    def scope(user_id):
        return TenantScope(org_mode=True, org_id=ORG, user_id=user_id)

    def open_picker(user_id):
        request = FakeRequest({"Authorization": f"Bearer jwt-{user_id}"})
        return asyncio.run(ep.recommended_models(request, scope(user_id)))

    def load(user_id):
        return SettingService(session, scope(user_id)).load()

    state.update(scope=scope, open_picker=open_picker, load=load)
    yield state
    us.get_app_settings.cache_clear()


def test_a_restricted_member_does_not_remove_the_router_for_others(org, session):
    org["open_picker"](MEMBER_B)
    SettingService(session, org["scope"](MEMBER_B)).upsert_setting("planning_model", AUTO)
    SettingService(session, org["scope"](MEMBER_A)).upsert_setting("planning_model", AUTO)

    payload = org["open_picker"](MEMBER_A)

    # Hidden from the member it is restricted for.
    assert payload["recommendedModels"]["minds-cloud"] == [AIR]
    assert payload["routerModels"] == []
    assert AUTO not in payload["modelEnabled"]
    # The org rows still offer it to everyone else.
    b = org["load"](MEMBER_B)
    assert json.loads(b.minds_model_enabled) == {AIR: True, AUTO: True}
    assert json.loads(b.minds_router_models) == [AUTO]
    assert b.resolved_planning_model == AUTO
    a = org["load"](MEMBER_A)
    assert json.loads(a.minds_model_restricted) == [AUTO]
    assert a.resolved_planning_model == AIR
    assert org["open_picker"](MEMBER_B)["routerModels"] == [AUTO]


def test_an_org_router_fetch_failure_keeps_the_router_and_the_restriction(org, session):
    org["open_picker"](MEMBER_B)
    org["open_picker"](MEMBER_A)
    SettingService(session, org["scope"](MEMBER_B)).upsert_setting("planning_model", AUTO)
    org["routers_known"] = False

    b_payload = org["open_picker"](MEMBER_B)
    a_payload = org["open_picker"](MEMBER_A)

    assert b_payload["routerModels"] == [AUTO]
    assert a_payload["routerModels"] == []
    b = org["load"](MEMBER_B)
    assert json.loads(b.minds_model_enabled) == {AIR: True, AUTO: True}
    assert json.loads(b.minds_router_models) == [AUTO]
    assert b.resolved_planning_model == AUTO
    assert json.loads(org["load"](MEMBER_A).minds_model_restricted) == [AUTO]


# ── Quick edit ───────────────────────────────────────────────────────


@pytest.mark.parametrize("model, coding", [(AUTO, AUTO), ("sonnet", "sonnet"), (None, AIR)])
def test_a_hosted_quick_edit_applies_the_pick_to_the_coding_role(monkeypatch, model, coding):
    from cowork.db.scoped import TenantScope
    from cowork.services import quick_edit
    from cowork.turnqueue import producer

    async def mint(**kw):
        return {"api_key": "mk", "base_url": "https://api.mindshub.ai/v1", "coding_model": AIR}

    monkeypatch.setattr(producer, "mint_llm_block", mint)
    settings = _minds(planning_model=AIR)
    scope = TenantScope(org_mode=True, org_id="org", user_id="u")

    backend = asyncio.run(quick_edit._minted_backend(
        scope, settings, None, quick_edit.NO_DECISIONS, model=model,
    ))

    assert (backend.llm.planning_model, backend.llm.coding_model) == (model or AIR, coding)


def test_a_hosted_quick_edit_sends_no_effort_to_a_router_coding_model(monkeypatch):
    # A saved coding pin on the router reaches the block; only the planning role keeps the effort.
    from cowork.db.scoped import TenantScope
    from cowork.services import quick_edit
    from cowork.turnqueue import producer

    async def mint(**kw):
        return {"api_key": "mk", "base_url": "https://api.mindshub.ai/v1", "coding_model": AUTO}

    monkeypatch.setattr(producer, "mint_llm_block", mint)
    settings = _minds(planning_model=AIR)
    scope = TenantScope(org_mode=True, org_id="org", user_id="u")

    backend = asyncio.run(quick_edit._minted_backend(
        scope, settings, None, quick_edit.NO_DECISIONS, reasoning_effort="high",
    ))

    assert (backend.llm.planning_model, backend.llm.coding_model) == (AIR, AUTO)
    assert backend.llm.planning_provider._reasoning_effort == "high"
    assert backend.llm.coding_provider._reasoning_effort is None


# ── Code never runs on a router ──────────────────────────────────────


def test_refuse_router_model_names_only_routers():
    from cowork.coding.project_models import refuse_router_model

    with pytest.raises(ValueError, match="Code can't run on it"):
        refuse_router_model(AUTO, frozenset({AUTO}))
    refuse_router_model("gpt", frozenset({AUTO}))
    refuse_router_model(AUTO, frozenset())
    refuse_router_model(None, frozenset({AUTO}))
    with pytest.raises(ValueError, match="Code can't run on it"):
        refuse_router_model(f"latest:{AUTO}", frozenset({AUTO}))


def test_a_router_only_the_cached_listing_names_is_refused_for_code(session, monkeypatch):
    from fastapi import HTTPException

    # Nothing stored yet: the cached listing alone marks `auto` as a router.
    monkeypatch.setattr(providers, "cached_minds_models", lambda *a, **k: _listing_with_router())
    with pytest.raises(HTTPException):
        asyncio.run(ep._reject_router_for_code(LOCAL_SCOPE, {"coding_agent_model": AUTO}))


@pytest.fixture()
def code_session(session):
    SettingService(session, LOCAL_SCOPE).upsert_setting("minds_router_models", json.dumps([AUTO]))
    providers._minds_models_cache.clear()
    return session


@pytest.mark.parametrize("value, refused", [(AUTO, True), ("gpt", False), ("", False)])
def test_a_router_is_refused_as_the_code_model_setting(code_session, value, refused):
    from fastapi import HTTPException

    write = ep._reject_router_for_code(LOCAL_SCOPE, {"coding_agent_model": value})
    if refused:
        with pytest.raises(HTTPException) as caught:
            asyncio.run(write)
        assert caught.value.status_code == 400
    else:
        asyncio.run(write)


def test_the_code_endpoints_refuse_a_router_model(code_session, tmp_path):
    from fastapi import HTTPException

    from cowork.api.v1.endpoints import coding
    from cowork.coding.contracts import SessionUpdateRequest
    from cowork.coding.project_models import (
        ProjectCreateRequest,
        ProjectFolder,
        ProjectUpdateRequest,
    )

    folders = [ProjectFolder(id="repo", name="Repo", path=str(tmp_path))]

    calls = (
        lambda: coding.create_code_project(ProjectCreateRequest(name="P", folders=folders, default_model=AUTO), code_session, LOCAL_SCOPE),
        lambda: coding.update_code_project("p", ProjectUpdateRequest(default_model=AUTO), code_session, LOCAL_SCOPE),
        lambda: coding.update_session("s", SessionUpdateRequest(model=AUTO), code_session, LOCAL_SCOPE),
    )
    for call in calls:
        with pytest.raises(HTTPException) as caught:
            call()
        assert caught.value.status_code == 400
        assert "Code can't run on it" in caught.value.detail
