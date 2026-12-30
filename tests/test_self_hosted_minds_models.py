"""A self-hosted server with no MINDS_URL never lists MindsHub's models: not on
the boot warm, not for the model picker, not to check a model on a settings write,
not to refresh the saved list before an unattended turn.
With MINDS_URL set, or on a desktop, all four list them as before."""
from __future__ import annotations

import asyncio

import pytest

import cowork.services.providers as providers
from cowork.api.v1.endpoints import settings as settings_endpoint
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE
from cowork.db.session import get_open_session
from cowork.schemas.settings import SettingUpsertRequest
from cowork.services import model_list_refresh
from cowork.services.settings import SettingService
from _fakes import FakeRequest
from _self_hosted import enable_self_hosted

CHAT_MODEL = "mindshub_air"
IMAGE_MODEL = "gpt-image-2.6-flare"


def _listing():
    return providers.MindsModelListing(
        ids=[CHAT_MODEL], efforts={}, enabled={CHAT_MODEL: True}, labels={}, providers={}, families={},
        role_defaults={}, disabled_reasons={}, image_models={IMAGE_MODEL: True}, covered_by_tier={},
    )


@pytest.fixture(
    params=[(True, False), (True, True), (False, False)],
    ids=["self-hosted", "self-hosted-with-minds-url", "desktop"],
)
def deployment(request, monkeypatch):
    """Yields whether MindsHub's listing may be read."""
    self_hosted, minds_url = request.param
    monkeypatch.delenv("COWORK_DEPLOYMENT_KIND", raising=False)
    monkeypatch.delenv("MINDS_URL", raising=False)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    if self_hosted:
        enable_self_hosted(monkeypatch)
    if minds_url:
        monkeypatch.setenv("MINDS_URL", "https://hub.example.com/v1")
    get_app_settings.cache_clear()
    session = get_open_session()
    service = SettingService(session)
    # A stored minds_url opts in too; another module's test can leave one in the shared store.
    try:
        service.delete_setting("minds_url")
    except ValueError:
        pass
    service.upsert_setting("minds_api_key", "mdb_test_key")
    service.upsert_setting("planning_provider", "minds_cloud")
    try:
        yield not self_hosted or minds_url
    finally:
        for key in (
            "minds_api_key", "planning_provider", "planning_model", "image_model",
            "minds_model_enabled", "minds_image_model_enabled", "minds_model_restricted",
        ):
            try:
                service.delete_setting(key)
            except ValueError:
                pass
        session.close()
        get_app_settings.cache_clear()


@pytest.fixture
def fetched(monkeypatch):
    urls: list[str] = []

    async def fake(minds_url, api_key, *args, **kwargs):
        urls.append(minds_url)
        return _listing()

    monkeypatch.setattr(providers, "fetch_minds_models", fake)
    monkeypatch.setattr(settings_endpoint, "fetch_minds_models", fake)
    monkeypatch.setattr(model_list_refresh, "fetch_minds_models", fake)
    return urls


def test_the_warm(deployment, fetched):
    session = get_open_session()
    try:
        asyncio.run(providers.warm_enabled_model_map(session))
    finally:
        session.close()
    assert bool(fetched) is deployment


def test_the_recommended_models(deployment, fetched):
    asyncio.run(settings_endpoint.recommended_models(FakeRequest(), LOCAL_SCOPE))
    assert bool(fetched) is deployment


@pytest.mark.parametrize("key, value", [("planning_model", CHAT_MODEL), ("image_model", IMAGE_MODEL)])
def test_the_model_check_on_a_settings_write(deployment, fetched, key, value):
    asyncio.run(settings_endpoint.upsert_setting(key, SettingUpsertRequest(value=value), LOCAL_SCOPE, None))
    assert bool(fetched) is deployment


def test_the_refresh_before_an_unattended_turn(deployment, fetched):
    model_list_refresh.reset_for_tests()
    try:
        asyncio.run(model_list_refresh.refresh_saved_model_list_if_stale(LOCAL_SCOPE))
    finally:
        model_list_refresh.reset_for_tests()
    assert bool(fetched) is deployment
