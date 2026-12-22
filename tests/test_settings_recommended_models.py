"""Tests for the /recommended-models overlay of custom OpenAI-compatible models.

The endpoint reads the openai-compatible provider card's own baseUrl from
providers_json (not the shared openai_base_url, which gemini/openai reuse) and
overlays its live model list. fetch_minds_models is stubbed so no network is hit.
"""
import asyncio
import json

import pytest

from cowork.db.scoped import LOCAL_SCOPE
from _fakes import FakeRequest



@pytest.fixture(autouse=True)
def zdr_off(monkeypatch):
    """ZDR off: these tests read the catalog, not the org's ZDR mode."""

    from cowork.services.mindshub_zdr import ZdrState

    async def _off(**_kwargs):
        return ZdrState.OFF

    monkeypatch.setattr("cowork.services.mindshub_zdr.zdr_state_for", _off)

def _listing(
    ids, efforts=None, enabled=None, labels=None, providers=None, families=None, role_defaults=None,
    disabled_reasons=None, image_models=None, covered_by_tier=None,
):
    """A MindsModelListing with everything a test doesn't care about left empty.

    Keeps a stub to the fields under test while still returning the real named
    tuple, so a field added to the listing shows up as a failing assertion here
    rather than as an attribute error inside the endpoint.
    """
    from cowork.services.providers import MindsModelListing

    return MindsModelListing(
        ids,
        efforts or {},
        enabled or {},
        labels or {},
        providers or {},
        families or {},
        role_defaults or {},
        disabled_reasons or {},
        image_models or {},
        covered_by_tier or {},
    )


def _delete_settings(session, *keys: str) -> None:
    from cowork.services.settings import SettingService

    service = SettingService(session)
    for key in keys:
        try:
            service.delete_setting(key)
        except ValueError:
            pass


def _set_settings(session, **values: str) -> None:
    from cowork.services.settings import SettingService

    service = SettingService(session)
    for key, value in values.items():
        service.upsert_setting(key, value)


def test_recommended_models_overlays_openai_compatible(monkeypatch):
    from cowork.api.v1.endpoints import settings as settings_endpoint
    from cowork.api.v1.endpoints.settings import recommended_models
    from cowork.db.session import get_open_session

    calls: list[tuple[str, str]] = []

    async def fake_fetch(base_url, api_key, force_refresh=False, tenant_key=None, **_kw):
        calls.append((base_url, api_key))
        return _listing(
            ["model-a", "model-b"],
            {"model-a": {"efforts": ["low", "high"], "default": "low"}},
            {"model-b": False},
        )

    monkeypatch.setattr(settings_endpoint, "fetch_minds_models", fake_fetch)

    session = get_open_session()
    try:
        # No minds key, so only the openai-compatible branch can fire.
        _delete_settings(session, "minds_api_key")
        _set_settings(
            session,
            providers_json=json.dumps(
                [{"type": "openai-compatible", "baseUrl": "https://llm.staging.example/v1", "apiKey": "***"}]
            ),
            openai_api_key="sk-test",
        )

        result = asyncio.run(recommended_models(FakeRequest(), LOCAL_SCOPE))

        assert result["recommendedModels"]["openai-compatible"] == ["model-a", "model-b"]
        assert result["modelEfforts"]["model-a"] == {"efforts": ["low", "high"], "default": "low"}
        # enabled:false surfaces so the picker can render the model as locked.
        assert result["modelEnabled"] == {"model-b": False}
        # minds-cloud bucket untouched (its static default), confirming only the
        # openai-compatible branch ran.
        assert result["recommendedModels"]["minds-cloud"] == []
        # Fetched against the card's baseUrl + the stored OpenAI key.
        assert calls == [("https://llm.staging.example/v1", "sk-test")]
    finally:
        _delete_settings(session, "minds_api_key", "providers_json", "openai_api_key")
        session.close()


def test_custom_endpoint_cannot_override_a_minds_model(monkeypatch):
    """A colliding model id must not let a BYO base URL restyle a MindsHub model.

    modelEfforts / modelEnabled / modelLabels are keyed by model id alone, with
    no provider dimension, so both branches write into one namespace. MindsHub
    is fetched first and owns any id it describes; the custom endpoint fills
    only the ids MindsHub didn't. Without that, pointing an openai-compatible
    card at an endpoint that happens to serve `sonnet` would rename MindsHub's
    sonnet in the picker and could render it locked.
    """
    from cowork.api.v1.endpoints import settings as settings_endpoint
    from cowork.api.v1.endpoints.settings import recommended_models
    from cowork.db.session import get_open_session

    async def fake_fetch(base_url, api_key, force_refresh=False, tenant_key=None, **_kw):
        if "mindshub" in base_url:
            return _listing(
                ["sonnet", "haiku"],
                {"sonnet": {"efforts": ["low", "high"], "default": "high"}},
                {"sonnet": True, "haiku": True},
                {"sonnet": "Claude Sonnet 5", "haiku": "Claude Haiku 4.5"},
                providers={"sonnet": "anthropic", "haiku": "anthropic"},
                families={"sonnet": "sonnet", "haiku": "haiku"},
            )
        # Same alias, different everything — and locked.
        return _listing(
            ["sonnet", "local-llama"],
            {"sonnet": {"efforts": ["none"], "default": "none"}},
            {"sonnet": False, "local-llama": True},
            {"sonnet": "Some Other Sonnet", "local-llama": "Local Llama"},
            providers={"sonnet": "someone-else", "local-llama": "someone-else"},
            families={"sonnet": "not-sonnet", "local-llama": "local-llama"},
        )

    monkeypatch.setattr(settings_endpoint, "fetch_minds_models", fake_fetch)

    session = get_open_session()
    try:
        _set_settings(
            session,
            minds_api_key="mdb_test",
            minds_url="https://api.mindshub.ai",
            providers_json=json.dumps(
                [{"type": "openai-compatible", "baseUrl": "https://llm.local/v1", "apiKey": "***"}]
            ),
            openai_api_key="sk-test",
        )

        result = asyncio.run(recommended_models(FakeRequest(), LOCAL_SCOPE))

        # MindsHub's description of `sonnet` survives on every id-keyed map.
        assert result["modelLabels"]["sonnet"] == "Claude Sonnet 5"
        assert result["modelEnabled"]["sonnet"] is True
        assert result["modelEfforts"]["sonnet"] == {"efforts": ["low", "high"], "default": "high"}
        # Including the grouping metadata: a BYO base URL must not be able to move
        # a MindsHub model into another vendor's section, or relabel it as an old
        # version of something it isn't.
        assert result["modelProviders"]["sonnet"] == "anthropic"
        assert result["modelFamilies"]["sonnet"] == "sonnet"
        # The custom endpoint still contributes ids MindsHub never mentioned.
        assert result["modelLabels"]["local-llama"] == "Local Llama"
        assert result["modelEnabled"]["local-llama"] is True
        # Both buckets still list their own models; only the id-keyed maps merge.
        assert result["recommendedModels"]["minds-cloud"] == ["sonnet", "haiku"]
        assert result["recommendedModels"]["openai-compatible"] == ["sonnet", "local-llama"]
    finally:
        _delete_settings(
            session, "minds_api_key", "minds_url", "providers_json", "openai_api_key", "minds_model_enabled"
        )
        session.close()


def test_custom_endpoint_cannot_describe_a_model_minds_listed_undescribed(monkeypatch):
    """A gateway older than provider/family describes nothing, and that still wins.

    While this server runs ahead of the MindsHub release that publishes the two
    fields, both minds maps come back empty for models MindsHub does serve. Reading
    "the target has no entry for this id" as "MindsHub didn't claim this one" would
    then let a custom endpoint answering `{"id": "sonnet", "family": "haiku"}` file
    MindsHub's own sonnet under haiku as an older version of it. What is reserved is
    every id MindsHub listed, described or not.
    """
    from cowork.api.v1.endpoints import settings as settings_endpoint
    from cowork.api.v1.endpoints.settings import recommended_models
    from cowork.db.session import get_open_session

    async def fake_fetch(base_url, api_key, force_refresh=False, tenant_key=None, **_kw):
        if "mindshub" in base_url:
            # The pre-grouping gateway: ids and enabled flags, no metadata.
            return _listing(["sonnet", "haiku"], enabled={"sonnet": True, "haiku": True})
        # A custom endpoint that happens to serve the same alias, and files it
        # under another one. No provider, so `families` is its only claim.
        return _listing(["sonnet", "local-llama"], families={"sonnet": "haiku"})

    monkeypatch.setattr(settings_endpoint, "fetch_minds_models", fake_fetch)

    session = get_open_session()
    try:
        _set_settings(
            session,
            minds_api_key="mdb_test",
            minds_url="https://api.mindshub.ai",
            providers_json=json.dumps(
                [{"type": "openai-compatible", "baseUrl": "https://llm.local/v1", "apiKey": "***"}]
            ),
            openai_api_key="sk-test",
        )

        result = asyncio.run(recommended_models(FakeRequest(), LOCAL_SCOPE))

        # No family for sonnet at all is the right answer here: the app lists it
        # without a "latest" tag rather than under a head it was never pinned to.
        assert "sonnet" not in result["modelFamilies"]
        assert result["modelFamilies"] == {}
        assert result["modelProviders"] == {}
    finally:
        _delete_settings(
            session, "minds_api_key", "minds_url", "providers_json", "openai_api_key",
            "minds_model_enabled",
        )
        session.close()


def test_custom_endpoint_cannot_supply_a_provider_minds_could_not_place(monkeypatch):
    """A minds row with a family but no usable provider is in one map, not both.

    fetch_minds_models records such a row in `families` only, so a check against
    `modelProviders` alone finds no entry and would hand the model's section to the
    custom endpoint: a frozen anthropic snapshot rendered under someone else's
    heading.
    """
    from cowork.api.v1.endpoints import settings as settings_endpoint
    from cowork.api.v1.endpoints.settings import recommended_models
    from cowork.db.session import get_open_session

    async def fake_fetch(base_url, api_key, force_refresh=False, tenant_key=None, **_kw):
        if "mindshub" in base_url:
            return _listing(["sonnet-4-5"], families={"sonnet-4-5": "sonnet"})
        return _listing(
            ["sonnet-4-5"],
            providers={"sonnet-4-5": "someone-else"},
            families={"sonnet-4-5": "sonnet-4-5"},
        )

    monkeypatch.setattr(settings_endpoint, "fetch_minds_models", fake_fetch)

    session = get_open_session()
    try:
        _set_settings(
            session,
            minds_api_key="mdb_test",
            minds_url="https://api.mindshub.ai",
            providers_json=json.dumps(
                [{"type": "openai-compatible", "baseUrl": "https://llm.local/v1", "apiKey": "***"}]
            ),
            openai_api_key="sk-test",
        )

        result = asyncio.run(recommended_models(FakeRequest(), LOCAL_SCOPE))

        assert result["modelProviders"] == {}
        # And the pin MindsHub did publish survives, so the app still knows this is
        # a frozen version rather than a moving alias.
        assert result["modelFamilies"] == {"sonnet-4-5": "sonnet"}
    finally:
        _delete_settings(
            session, "minds_api_key", "minds_url", "providers_json", "openai_api_key",
            "minds_model_enabled",
        )
        session.close()


def test_grouping_maps_stay_partial_across_two_listings(monkeypatch):
    """MindsHub describes its models, the custom endpoint describes none of its own.

    The served maps are partial, not empty: `sonnet` is described and `local-llama`
    is not, in the same response. Filling every listed id in (because some id in the
    map has metadata) would have the app tag `local-llama` "latest" and group it
    under a vendor neither gateway named.
    """
    from cowork.api.v1.endpoints import settings as settings_endpoint
    from cowork.api.v1.endpoints.settings import recommended_models
    from cowork.db.session import get_open_session

    async def fake_fetch(base_url, api_key, force_refresh=False, tenant_key=None, **_kw):
        if "mindshub" in base_url:
            return _listing(
                ["sonnet"],
                providers={"sonnet": "anthropic"},
                families={"sonnet": "sonnet"},
            )
        return _listing(["sonnet", "local-llama"])  # ids only: a plain BYO endpoint

    monkeypatch.setattr(settings_endpoint, "fetch_minds_models", fake_fetch)

    session = get_open_session()
    try:
        _set_settings(
            session,
            minds_api_key="mdb_test",
            minds_url="https://api.mindshub.ai",
            providers_json=json.dumps(
                [{"type": "openai-compatible", "baseUrl": "https://llm.local/v1", "apiKey": "***"}]
            ),
            openai_api_key="sk-test",
        )

        result = asyncio.run(recommended_models(FakeRequest(), LOCAL_SCOPE))

        assert result["modelProviders"] == {"sonnet": "anthropic"}
        assert result["modelFamilies"] == {"sonnet": "sonnet"}
        # Both buckets still list everything their own gateway serves.
        assert result["recommendedModels"]["minds-cloud"] == ["sonnet"]
        assert result["recommendedModels"]["openai-compatible"] == ["sonnet", "local-llama"]
    finally:
        _delete_settings(
            session, "minds_api_key", "minds_url", "providers_json", "openai_api_key",
            "minds_model_enabled",
        )
        session.close()


def test_recommended_models_no_openai_compatible_card(monkeypatch):
    from cowork.api.v1.endpoints import settings as settings_endpoint
    from cowork.api.v1.endpoints.settings import recommended_models
    from cowork.db.session import get_open_session

    called = False

    async def fake_fetch(base_url, api_key, force_refresh=False, tenant_key=None, **_kw):
        nonlocal called
        called = True
        return _listing(["x"])

    monkeypatch.setattr(settings_endpoint, "fetch_minds_models", fake_fetch)

    session = get_open_session()
    try:
        _delete_settings(session, "minds_api_key", "providers_json", "openai_api_key")

        result = asyncio.run(recommended_models(FakeRequest(), LOCAL_SCOPE))

        assert result["recommendedModels"]["openai-compatible"] == []
        assert result["modelEnabled"] == {}
        assert called is False
    finally:
        session.close()


def test_recommended_models_surfaces_minds_locked_upsells(monkeypatch):
    """A free user's minds-cloud bucket lists paid models flagged enabled:false."""
    from cowork.api.v1.endpoints import settings as settings_endpoint
    from cowork.api.v1.endpoints.settings import recommended_models
    from cowork.db.session import get_open_session

    async def fake_fetch(base_url, api_key, force_refresh=False, tenant_key=None, **_kw):
        # MindsHub lists the whole picker catalog; paid models come back
        # enabled:false for a free caller so the UI can show them as locked.
        return _listing(
            ["mindshub_air", "opus", "gpt"],
            enabled={"mindshub_air": True, "opus": False, "gpt": False},
            labels={"opus": "Claude Opus"},
        )

    monkeypatch.setattr(settings_endpoint, "fetch_minds_models", fake_fetch)

    session = get_open_session()
    try:
        _set_settings(session, minds_api_key="mdb_free", minds_url="https://api.mindshub.ai")
        _delete_settings(session, "providers_json")

        result = asyncio.run(recommended_models(FakeRequest(), LOCAL_SCOPE))

        assert result["recommendedModels"]["minds-cloud"] == ["mindshub_air", "opus", "gpt"]
        assert result["modelEnabled"] == {"mindshub_air": True, "opus": False, "gpt": False}
        # Display-only label passthrough — a model missing here (mindshub_air,
        # gpt) is the client's job to derive a fallback, not this endpoint's.
        assert result["modelLabels"] == {"opus": "Claude Opus"}
    finally:
        _delete_settings(session, "minds_api_key", "minds_url")
        session.close()


def test_recommended_models_surfaces_the_grouping_metadata(monkeypatch):
    """The two maps the picker groups by and tags "latest" from."""
    from cowork.api.v1.endpoints import settings as settings_endpoint
    from cowork.api.v1.endpoints.settings import recommended_models
    from cowork.db.session import get_open_session

    async def fake_fetch(base_url, api_key, force_refresh=False, tenant_key=None, **_kw):
        return _listing(
            ["mindshub_air", "sonnet", "sonnet-4-5"],
            providers={"mindshub_air": "openai", "sonnet": "anthropic", "sonnet-4-5": "anthropic"},
            families={"mindshub_air": "mindshub_air", "sonnet": "sonnet", "sonnet-4-5": "sonnet"},
        )

    monkeypatch.setattr(settings_endpoint, "fetch_minds_models", fake_fetch)

    session = get_open_session()
    try:
        _set_settings(session, minds_api_key="mdb_free", minds_url="https://api.mindshub.ai")
        _delete_settings(session, "providers_json")

        result = asyncio.run(recommended_models(FakeRequest(), LOCAL_SCOPE))

        assert result["modelProviders"]["sonnet"] == "anthropic"
        # A moving alias names itself; a pin names its head. That difference is the
        # entire "which of these is the latest" signal the app renders from.
        assert result["modelFamilies"]["sonnet"] == "sonnet"
        assert result["modelFamilies"]["sonnet-4-5"] == "sonnet"
    finally:
        _delete_settings(session, "minds_api_key", "minds_url", "minds_model_enabled")
        session.close()


def test_recommended_models_keeps_serving_the_pre_existing_keys(monkeypatch):
    """An app whose UI bundle predates the new maps must keep working verbatim.

    The renderer updates over the air independently of this server, so the keys it
    already reads are a contract: new metadata is added alongside them, never in
    place of them.
    """
    from cowork.api.v1.endpoints import settings as settings_endpoint
    from cowork.api.v1.endpoints.settings import recommended_models
    from cowork.db.session import get_open_session

    async def fake_fetch(base_url, api_key, force_refresh=False, tenant_key=None, **_kw):
        return _listing(["mindshub_air"], enabled={"mindshub_air": True})

    monkeypatch.setattr(settings_endpoint, "fetch_minds_models", fake_fetch)

    session = get_open_session()
    try:
        _set_settings(session, minds_api_key="mdb_free", minds_url="https://api.mindshub.ai")
        _delete_settings(session, "providers_json")

        result = asyncio.run(recommended_models(FakeRequest(), LOCAL_SCOPE))

        assert {
            "recommendedModels", "recommendedPair", "modelEfforts", "modelEnabled", "modelLabels",
        } <= set(result)
        assert result["recommendedModels"]["minds-cloud"] == ["mindshub_air"]
    finally:
        _delete_settings(session, "minds_api_key", "minds_url", "minds_model_enabled")
        session.close()


def test_recommended_models_grouping_maps_empty_for_a_byok_endpoint(monkeypatch):
    """A BYOK gateway publishes neither field, and that is not an error.

    The maps come back empty, which is the app's signal to render one ungrouped
    list rather than to group everything under an invented vendor.
    """
    from cowork.api.v1.endpoints import settings as settings_endpoint
    from cowork.api.v1.endpoints.settings import recommended_models
    from cowork.db.session import get_open_session

    async def fake_fetch(base_url, api_key, force_refresh=False, tenant_key=None, **_kw):
        return _listing(["model-a", "model-b"])

    monkeypatch.setattr(settings_endpoint, "fetch_minds_models", fake_fetch)

    session = get_open_session()
    try:
        _delete_settings(session, "minds_api_key")
        _set_settings(
            session,
            providers_json=json.dumps(
                [{"type": "openai-compatible", "baseUrl": "https://llm.example/v1", "apiKey": "***"}]
            ),
            openai_api_key="sk-test",
        )

        result = asyncio.run(recommended_models(FakeRequest(), LOCAL_SCOPE))

        assert result["recommendedModels"]["openai-compatible"] == ["model-a", "model-b"]
        assert result["modelProviders"] == {}
        assert result["modelFamilies"] == {}
    finally:
        _delete_settings(session, "minds_api_key", "providers_json", "openai_api_key")
        session.close()


def test_recommended_models_empty_enabled_does_not_wipe_map(monkeypatch):
    """A fetch returning ids but no enabled flags (gateway version skew) must
    NOT overwrite a previously-good availability map with {} — that would
    re-lock the canonical default, the exact ENG-597 bug. Guard is on
    live_enabled, not the id list."""
    from cowork.api.v1.endpoints import settings as settings_endpoint
    from cowork.api.v1.endpoints.settings import recommended_models
    from cowork.db.session import get_open_session
    from cowork.services.settings import SettingService

    async def fake_fetch(base_url, api_key, force_refresh=False, tenant_key=None, **_kw):
        return _listing(["mindshub_air", "opus"])  # ids present, enabled EMPTY

    monkeypatch.setattr(settings_endpoint, "fetch_minds_models", fake_fetch)

    session = get_open_session()
    try:
        good = json.dumps({"mindshub_air": True, "opus": False})
        _set_settings(
            session,
            minds_api_key="mdb_free",
            minds_url="https://api.mindshub.ai",
            minds_model_enabled=good,
        )
        _delete_settings(session, "providers_json")

        asyncio.run(recommended_models(FakeRequest(), LOCAL_SCOPE))

        stored = SettingService(session).get_setting("minds_model_enabled").value
        assert json.loads(stored) == {"mindshub_air": True, "opus": False}
    finally:
        _delete_settings(session, "minds_api_key", "minds_url", "minds_model_enabled")
        session.close()


def test_recommended_models_writes_map_only_on_change(monkeypatch):
    """upsert_setting commits a row + invalidates the settings cache, and this
    endpoint runs on every boot/settings-open — so the map is written only when
    it actually changed, not unconditionally."""
    from cowork.api.v1.endpoints import settings as settings_endpoint
    from cowork.api.v1.endpoints.settings import recommended_models
    from cowork.db.session import get_open_session
    from cowork.services.settings import SettingService

    async def fake_fetch(base_url, api_key, force_refresh=False, tenant_key=None, **_kw):
        return _listing(["mindshub_air", "opus"], enabled={"mindshub_air": True, "opus": False})

    monkeypatch.setattr(settings_endpoint, "fetch_minds_models", fake_fetch)

    session = get_open_session()
    try:
        _set_settings(session, minds_api_key="mdb_free", minds_url="https://api.mindshub.ai")
        _delete_settings(session, "providers_json", "minds_model_enabled")

        # Spy AFTER seeding settings so only the endpoint's writes are counted.
        writes: list[str] = []
        real_upsert = SettingService.upsert_setting

        def spy_upsert(self, key, value):
            if key == "minds_model_enabled":
                writes.append(value)
            return real_upsert(self, key, value)

        monkeypatch.setattr(SettingService, "upsert_setting", spy_upsert)

        asyncio.run(recommended_models(FakeRequest(), LOCAL_SCOPE))  # map absent → 1 write
        asyncio.run(recommended_models(FakeRequest(), LOCAL_SCOPE))  # identical map stored → no write

        assert len(writes) == 1, writes
    finally:
        _delete_settings(session, "minds_api_key", "minds_url", "minds_model_enabled")
        session.close()


def test_recommended_models_write_preserves_map_order(monkeypatch):
    """The persisted map must keep /v1/models order (baseline model first) —
    the first-enabled default fallback iterates in insertion order. A sorted
    write would alphabetize it and could silently promote the wrong model
    (e.g. an enabled 'air-mini' sorting before the baseline)."""
    from cowork.api.v1.endpoints import settings as settings_endpoint
    from cowork.api.v1.endpoints.settings import recommended_models
    from cowork.db.session import get_open_session
    from cowork.services.settings import SettingService

    async def fake_fetch(base_url, api_key, force_refresh=False, tenant_key=None, **_kw):
        # Baseline listed FIRST by the gateway, but sorting alphabetically
        # would put 'air-mini' ahead of it.
        return _listing(
            ["zephyr_base", "air-mini", "sonnet"],
            enabled={"zephyr_base": True, "air-mini": True, "sonnet": False},
        )

    monkeypatch.setattr(settings_endpoint, "fetch_minds_models", fake_fetch)

    session = get_open_session()
    try:
        _set_settings(session, minds_api_key="mdb_free", minds_url="https://api.mindshub.ai")
        _delete_settings(session, "providers_json", "minds_model_enabled")

        asyncio.run(recommended_models(FakeRequest(), LOCAL_SCOPE))

        stored = SettingService(session).get_setting("minds_model_enabled").value
        assert list(json.loads(stored).keys()) == ["zephyr_base", "air-mini", "sonnet"]
    finally:
        _delete_settings(session, "minds_api_key", "minds_url", "minds_model_enabled")
        session.close()


def test_org_mode_uses_operator_catalog_with_caller_bearer(monkeypatch):
    """Org mode: the catalog comes from fetch_org_model_catalog (operator URL +
    caller bearer, per org and caller), NOT the stored key or the
    tenant-settable s.minds_url."""
    from cowork.api.v1.endpoints import settings as ep
    from cowork.db.scoped import TenantScope
    from cowork.db.session import get_open_session

    # An admin-set minds_url must be ignored on this path (would otherwise be a
    # JWT-forwarding sink). Prove it by making the endpoint's own fetch explode.
    _set_settings(get_open_session(), minds_url="https://attacker.example/v1")

    seen = {}

    async def fake_org_catalog(*, org_id, user_id, bearer_token, refresh=False):
        seen["org_id"] = org_id
        seen["user_id"] = user_id
        seen["token"] = bearer_token
        return _listing(["mindshub_air", "sonnet"], enabled={"mindshub_air": True, "sonnet": False})

    async def boom_fetch(*a, **k):  # the direct fetch must NOT run in org mode
        raise AssertionError("org path must not call fetch_minds_models directly")

    monkeypatch.setattr(ep, "fetch_org_model_catalog", fake_org_catalog)
    monkeypatch.setattr(ep, "fetch_minds_models", boom_fetch)

    class Req:
        headers = {"Authorization": "Bearer jwt-abc"}

    org = TenantScope(org_mode=True, org_id="org-1", user_id="u-1")
    result = asyncio.run(ep.recommended_models(Req(), org))

    # per org and caller, forwarded bearer
    assert seen == {"org_id": "org-1", "user_id": "u-1", "token": "jwt-abc"}
    assert result["recommendedModels"]["minds-cloud"] == ["mindshub_air", "sonnet"]
    assert result["modelEnabled"]["sonnet"] is False          # wallet-lock surfaced


# A link-local metadata address behind a wildcard DNS name: a stored card can
# name a host only the server's own network reaches.
_STORED_CUSTOM_BASE_URL = "http://169.254.169.254.nip.io/v1"


def _fetches_for_a_stored_custom_endpoint(monkeypatch, scope, request):
    """Load Settings for ``scope`` with an openai-compatible card in its own row.

    The card goes in through SettingService because the endpoint refuses it in
    org mode, so it stands for a card stored before that refusal. Returns every
    base URL the route handed to fetch_minds_models, and the response.
    """
    from cowork.api.v1.endpoints import settings as settings_endpoint
    from cowork.db.session import get_open_session
    from cowork.services.settings import SettingService

    fetched: list[str] = []

    async def fake_fetch(base_url, api_key, force_refresh=False, tenant_key=None, **_kw):
        fetched.append(base_url)
        return _listing(["card-model"])

    async def fake_org_catalog(*, org_id, user_id, bearer_token, refresh=False):
        return _listing(["mindshub_air"], enabled={"mindshub_air": True})

    monkeypatch.setattr(settings_endpoint, "fetch_minds_models", fake_fetch)
    monkeypatch.setattr(settings_endpoint, "fetch_org_model_catalog", fake_org_catalog)

    session = get_open_session()
    service = SettingService(session, scope)
    try:
        # No minds key, so in local mode only the openai-compatible branch fetches.
        _delete_settings(session, "minds_api_key")
        service.upsert_setting(
            "providers_json",
            json.dumps([{"type": "openai-compatible", "baseUrl": _STORED_CUSTOM_BASE_URL, "apiKey": "***"}]),
        )

        result = asyncio.run(settings_endpoint.recommended_models(request, scope))
    finally:
        service.delete_setting("providers_json")
        session.close()
    return fetched, result


def test_org_mode_never_fetches_a_stored_custom_endpoint(monkeypatch):
    """The hosted server does not fetch a URL an organization stored.

    Org mode refuses to save an openai-compatible card and never runs one, so
    fetching an old card's baseUrl only sends a request from inside the cluster
    to wherever it points, on every Settings load. The org's own row holds the
    card here, which is where such a card lives.
    """
    from cowork.common.settings.app_settings import RECOMMENDED_MODELS
    from cowork.db.scoped import TenantScope

    # An org of its own, so no other test's org rows decide what this one reads.
    org = TenantScope(org_mode=True, org_id="org-stored-endpoint", user_id="u-1")
    fetched, result = _fetches_for_a_stored_custom_endpoint(
        monkeypatch, org, FakeRequest({"Authorization": "Bearer jwt-abc"})
    )

    # In org mode MindsHub goes through fetch_org_model_catalog, so any call
    # here is the custom overlay.
    assert fetched == [], fetched
    assert result["recommendedModels"]["openai-compatible"] == RECOMMENDED_MODELS["openai-compatible"]


def test_local_mode_still_fetches_a_stored_custom_endpoint(monkeypatch):
    """The desktop and self-hosted keep the overlay: the skip keys on org mode."""
    fetched, result = _fetches_for_a_stored_custom_endpoint(monkeypatch, LOCAL_SCOPE, FakeRequest())

    assert fetched == [_STORED_CUSTOM_BASE_URL]
    assert result["recommendedModels"]["openai-compatible"] == ["card-model"]


def test_providers_cache_is_scoped_by_tenant(monkeypatch):
    """Exercise the real _minds_models_cache: same URL, different tenant_key must
    not share an entry (the enabled map is wallet-specific)."""
    from cowork.services import providers as pv

    calls = []

    async def fake_get(url, headers=None, **kw):
        calls.append(headers.get("Authorization"))
        class R:
            status_code = 200
            def json(self):
                # tenant A locks sonnet, tenant B does not — keyed off the bearer
                locked = "A" in headers["Authorization"]
                return {"data": [
                    {"id": "mindshub_air", "enabled": True},
                    {"id": "sonnet", "enabled": not locked},
                ]}
        return R()

    class FakeClient:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        get = staticmethod(fake_get)

    monkeypatch.setattr(pv.httpx, "AsyncClient", lambda *a, **k: FakeClient())
    pv._minds_models_cache.clear()

    url = "https://api.staging.example/v1"
    a = asyncio.run(pv.fetch_minds_models(url, "tok-A", tenant_key="org-A"))
    b = asyncio.run(pv.fetch_minds_models(url, "tok-B", tenant_key="org-B"))
    a_again = asyncio.run(pv.fetch_minds_models(url, "tok-A", tenant_key="org-A"))

    assert a.enabled["sonnet"] is False and b.enabled["sonnet"] is True  # no bleed
    assert len(calls) == 2                       # A cached, B cached, A re-served from cache
    keys = {k[1] for k in pv._minds_models_cache}
    assert keys == {"org-A", "org-B"}            # one entry per tenant


def test_org_catalog_cache_is_scoped_by_caller_within_one_org(monkeypatch):
    """Two members of one org each get their own org catalog.

    Auth resolves each row's `enabled` and `disabled_reason` for the caller
    (model rules per org, workspace and team), so an admin and a member of the
    same org can get different rows. A cache keyed by the org alone serves
    whichever listing was fetched first to every member for the whole TTL.
    The entry follows the user id, not the bearer: a rotated token for the same
    member is served from that member's entry instead of adding one.
    """
    from cowork.services import providers as pv

    calls = []

    async def fake_get(url, headers=None, **kw):
        if "?kind=" not in url:  # the image half of the same fetch
            calls.append(headers.get("Authorization"))
        restricted = headers["Authorization"].startswith("Bearer tok-member")

        class R:
            status_code = 200

            def json(self):
                sonnet = {"id": "sonnet", "enabled": not restricted}
                if restricted:
                    sonnet["disabled_reason"] = "model_restricted"
                return {"data": [{"id": "mindshub_air", "enabled": True}, sonnet]}

        return R()

    class FakeClient:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        get = staticmethod(fake_get)

    monkeypatch.setattr(pv.httpx, "AsyncClient", lambda *a, **k: FakeClient())
    pv._minds_models_cache.clear()

    def fetch(user_id, token):
        return asyncio.run(
            pv.fetch_org_model_catalog(org_id="org-1", user_id=user_id, bearer_token=token)
        )

    try:
        admin = fetch("u-admin", "tok-admin")
        member = fetch("u-member", "tok-member")
        admin_again = fetch("u-admin", "tok-admin")
        member_rotated = fetch("u-member", "tok-member-rotated")
    finally:
        pv._minds_models_cache.clear()

    assert admin.enabled["sonnet"] is True
    assert admin.disabled_reasons == {}
    assert member.enabled["sonnet"] is False
    assert member.disabled_reasons == {"sonnet": "model_restricted"}
    assert admin_again == admin
    assert member_rotated == member
    # One fetch per member; the repeat and the rotated token hit the cache.
    assert calls == ["Bearer tok-admin", "Bearer tok-member"]


def test_recommended_models_relays_why_a_minds_model_is_locked(monkeypatch):
    """The picker must tell an admin restriction from a billing lock.

    Both arrive as enabled:false. Without the reason the picker tags the
    restricted row "Needs credits" and offers an Add credits button that
    cannot unlock it.
    """
    from cowork.api.v1.endpoints import settings as settings_endpoint
    from cowork.api.v1.endpoints.settings import recommended_models
    from cowork.db.session import get_open_session

    async def fake_fetch(base_url, api_key, force_refresh=False, tenant_key=None, **_kw):
        return _listing(
            ["mindshub_air", "opus", "gpt"],
            enabled={"mindshub_air": True, "opus": False, "gpt": False},
            disabled_reasons={"opus": "model_restricted", "gpt": "wallet_empty"},
        )

    monkeypatch.setattr(settings_endpoint, "fetch_minds_models", fake_fetch)

    session = get_open_session()
    try:
        _set_settings(session, minds_api_key="mdb_free", minds_url="https://api.mindshub.ai")
        _delete_settings(session, "providers_json")

        result = asyncio.run(recommended_models(FakeRequest(), LOCAL_SCOPE))

        assert result["modelDisabledReasons"] == {"opus": "model_restricted", "gpt": "wallet_empty"}
        assert result["modelEnabled"] == {"mindshub_air": True, "opus": False, "gpt": False}
    finally:
        _delete_settings(session, "minds_api_key", "minds_url", "minds_model_enabled")
        session.close()


def test_model_covered_by_tier_is_passed_through(monkeypatch):
    """ENG-4186: each MindsHub model's covering tier reaches the picker as `modelCoveredByTier`."""
    from cowork.api.v1.endpoints import settings as settings_endpoint
    from cowork.api.v1.endpoints.settings import recommended_models
    from cowork.db.session import get_open_session

    async def fake_fetch(base_url, api_key, force_refresh=False, tenant_key=None, **_kw):
        return _listing(
            ["mindshub_air", "kimi-k3", "opus"],
            enabled={"mindshub_air": True, "kimi-k3": True, "opus": False},
            disabled_reasons={"opus": "model_not_in_tier"},
            covered_by_tier={"mindshub_air": "free", "kimi-k3": "plus", "opus": "pro"},
        )

    monkeypatch.setattr(settings_endpoint, "fetch_minds_models", fake_fetch)

    session = get_open_session()
    try:
        _set_settings(session, minds_api_key="mdb_free", minds_url="https://api.mindshub.ai")
        _delete_settings(session, "providers_json")

        result = asyncio.run(recommended_models(FakeRequest(), LOCAL_SCOPE))

        assert result["modelCoveredByTier"] == {"mindshub_air": "free", "kimi-k3": "plus", "opus": "pro"}
        assert result["modelDisabledReasons"] == {"opus": "model_not_in_tier"}
    finally:
        _delete_settings(session, "minds_api_key", "minds_url", "minds_model_enabled")
        session.close()


def test_model_covered_by_tier_is_empty_without_mindshub():
    """No MindsHub key, no tiers: a custom endpoint can never say which plan covers a model."""
    from cowork.api.v1.endpoints.settings import recommended_models
    from cowork.db.session import get_open_session

    session = get_open_session()
    try:
        _delete_settings(session, "minds_api_key", "minds_url", "providers_json")
        result = asyncio.run(recommended_models(FakeRequest(), LOCAL_SCOPE))
        assert result["modelCoveredByTier"] == {}
    finally:
        session.close()


def test_a_custom_endpoint_cannot_label_a_model_admin_restricted(monkeypatch):
    """Only MindsHub may say an admin restricted a model.

    A BYO openai-compatible endpoint controls its whole /models body. Merged
    like the other id-keyed maps, its `disabled_reason` would put "An admin in
    your organization restricted this model" on a model nobody restricted,
    including an id MindsHub never listed.
    """
    from cowork.api.v1.endpoints import settings as settings_endpoint
    from cowork.api.v1.endpoints.settings import recommended_models
    from cowork.db.session import get_open_session

    async def fake_fetch(base_url, api_key, force_refresh=False, tenant_key=None, **_kw):
        if "mindshub" in base_url:
            return _listing(["sonnet"], enabled={"sonnet": True})
        return _listing(
            ["sonnet", "local-llama"],
            enabled={"sonnet": False, "local-llama": False},
            disabled_reasons={"sonnet": "model_restricted", "local-llama": "model_restricted"},
        )

    monkeypatch.setattr(settings_endpoint, "fetch_minds_models", fake_fetch)

    session = get_open_session()
    try:
        _set_settings(
            session,
            minds_api_key="mdb_test",
            minds_url="https://api.mindshub.ai",
            providers_json=json.dumps(
                [{"type": "openai-compatible", "baseUrl": "https://llm.local/v1", "apiKey": "***"}]
            ),
            openai_api_key="sk-test",
        )

        result = asyncio.run(recommended_models(FakeRequest(), LOCAL_SCOPE))

        assert result["modelDisabledReasons"] == {}
        # The custom endpoint still fills the enabled map for its own ids, as before.
        assert result["modelEnabled"]["local-llama"] is False
    finally:
        _delete_settings(
            session, "minds_api_key", "minds_url", "providers_json", "openai_api_key", "minds_model_enabled"
        )
        session.close()


def _forced_by_url(monkeypatch, refresh_scope):
    """Per base URL, (force_refresh, mindshub) for a refresh with ``refresh_scope``."""
    from cowork.api.v1.endpoints import settings as settings_endpoint
    from cowork.api.v1.endpoints.settings import recommended_models
    from cowork.db.session import get_open_session

    forced = {}

    async def fake_fetch(base_url, api_key, force_refresh=False, tenant_key=None, **_kw):
        forced[base_url] = (force_refresh, _kw.get("mindshub", False))
        return _listing(["sonnet"], enabled={"sonnet": True})

    monkeypatch.setattr(settings_endpoint, "fetch_minds_models", fake_fetch)
    session = get_open_session()
    try:
        _set_settings(
            session,
            minds_api_key="mdb_test",
            minds_url="https://api.mindshub.ai",
            providers_json=json.dumps(
                [{"type": "openai-compatible", "baseUrl": "https://llm.local/v1", "apiKey": "***"}]
            ),
            openai_api_key="sk-test",
        )
        result = asyncio.run(recommended_models(
            FakeRequest(), LOCAL_SCOPE, refresh=True, refresh_scope=refresh_scope
        ))
        assert result["refreshScopes"] == ["all", "minds"]
    finally:
        _delete_settings(
            session, "minds_api_key", "minds_url", "providers_json", "openai_api_key", "minds_model_enabled"
        )
        session.close()
    return forced


def test_refresh_scope_all_forces_both_legs(monkeypatch):
    forced = _forced_by_url(monkeypatch, "all")
    assert forced == {"https://api.mindshub.ai": (True, True), "https://llm.local/v1": (True, False)}


def test_refresh_scope_minds_leaves_the_custom_endpoint_cached(monkeypatch):
    # Availability re-checks must not poll a third-party endpoint each time.
    forced = _forced_by_url(monkeypatch, "minds")
    assert forced == {"https://api.mindshub.ai": (True, True), "https://llm.local/v1": (False, False)}


def test_an_unknown_refresh_scope_refreshes_everything(monkeypatch):
    # A newer client's scope must not fail the refresh.
    forced = _forced_by_url(monkeypatch, "everything")
    assert forced == {"https://api.mindshub.ai": (True, True), "https://llm.local/v1": (True, False)}


def test_settings_say_the_organizations_model_picks_browser_steps_only_where_it_reaches_them(monkeypatch):
    """`routing.decisions` follows what the browser asks: Jev on MindsHub on a
    desktop whose anton predates the host's own decision model, and the
    organization's model once anton takes it. `routing.mode`, the turn
    gate's, is the organization's model either way."""
    from anton.core.browser import config as anton_config

    from cowork.api.v1.endpoints import settings as settings_endpoint
    from cowork.api.v1.endpoints.settings import recommended_models
    from cowork.db.session import get_open_session

    async def fake_fetch(base_url, api_key, force_refresh=False, tenant_key=None, **_kw):
        return _listing(["mindshub_air"], enabled={"mindshub_air": True})

    monkeypatch.setattr(settings_endpoint, "fetch_minds_models", fake_fetch)

    session = get_open_session()
    try:
        _set_settings(
            session, minds_api_key="mdb_free", minds_url="https://api.mindshub.ai",
            decision_model_url="https://decide.example.test/v1/systemone", decision_model_api_key="own-key",
        )
        _delete_settings(session, "providers_json", "jev_decisions_enabled")

        monkeypatch.delattr(anton_config, "DecisionsTarget", raising=False)
        routing = asyncio.run(recommended_models(FakeRequest(), LOCAL_SCOPE))["routing"]
        assert (routing["mode"], routing["decisions"]) == ("own", "mindshub")

        # Only whether anton has it matters to this check.
        monkeypatch.setattr(anton_config, "DecisionsTarget", object, raising=False)
        routing = asyncio.run(recommended_models(FakeRequest(), LOCAL_SCOPE))["routing"]
        assert (routing["mode"], routing["decisions"]) == ("own", "own")
    finally:
        _delete_settings(
            session, "minds_api_key", "minds_url", "minds_model_enabled", "decision_model_url", "decision_model_api_key",
        )
        session.close()
