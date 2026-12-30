"""An organization in org mode runs on MindsHub only.

Org-mode turns always run on MindsHub with a key minted for the turn, so a
stored own-model provider can never run there. The settings API refuses one in
org mode (local mode still accepts it), and an organization that already holds
such rows resolves to MindsHub anyway.
"""
from __future__ import annotations

import asyncio
import json

import pytest
from fastapi import HTTPException

from cowork.api.v1.endpoints.settings import (
    _reject_own_model_in_org,
    bulk_upsert_settings,
    upsert_setting,
)
from cowork.common.settings.user_settings import Provider, UserSettings
from cowork.db.scoped import LOCAL_SCOPE, TenantScope
from cowork.principal import ORG_MANAGE_ROLE, Principal
from cowork.schemas.settings import SettingsBulkUpsertRequest, SettingUpsertRequest

ORG = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
ORG_SCOPE = TenantScope(org_mode=True, org_id=ORG, user_id="u-admin")
ADMIN = Principal(user_id="u-admin", org_id=ORG, roles=frozenset({ORG_MANAGE_ROLE}))

# The writes from the staging repro, and the rest of the own-model surface.
OWN_MODEL_WRITES = [
    ("planning_provider", "openai_compatible"),
    ("coding_provider", "anthropic"),
    ("router_provider", "openai-compatible"),
    ("openai_base_url", "https://api.openai.com/v1"),
    ("openai_api_key", "sk-test"),
    ("anthropic_api_key", "sk-ant-test"),
    ("gemini_api_key", "g-test"),
    ("openai_compatible_api_key", "oc-test"),
    ("providers_json", json.dumps([{"type": "openai-compatible", "baseUrl": "https://api.openai.com/v1"}])),
    ("model_overrides", json.dumps({"planning": {"providerType": "openai-compatible", "model": "gpt-4o-mini"}})),
]

# What a Web Settings save legitimately sends, including moving back to MindsHub.
MINDSHUB_WRITES = [
    ("planning_provider", "minds_cloud"),
    ("coding_provider", "minds_cloud"),
    ("router_provider", "minds_cloud"),
    ("model_mode", "custom"),
    ("planning_model", "sonnet"),
    ("openai_base_url", ""),
    ("openai_api_key", ""),
    ("anthropic_api_key", "***"),
    ("providers_json", json.dumps([{"type": "minds-cloud", "apiKey": ""}])),
    ("model_overrides", json.dumps({"planning": {"providerType": "minds-cloud", "model": "sonnet"}})),
]


@pytest.mark.parametrize(("key", "value"), OWN_MODEL_WRITES)
def test_org_mode_refuses_an_own_model_provider_endpoint_or_key(key, value):
    with pytest.raises(HTTPException) as err:
        _reject_own_model_in_org(ORG_SCOPE, {key: value})
    assert err.value.status_code == 400
    assert key in err.value.detail
    assert "runs on MindsHub" in err.value.detail


@pytest.mark.parametrize(("key", "value"), MINDSHUB_WRITES)
def test_org_mode_accepts_mindshub_and_clearing(key, value):
    _reject_own_model_in_org(ORG_SCOPE, {key: value})


@pytest.mark.parametrize(("key", "value"), OWN_MODEL_WRITES)
def test_local_mode_still_accepts_an_own_model_provider(key, value):
    _reject_own_model_in_org(LOCAL_SCOPE, {key: value})


def test_bulk_save_is_refused_whole_and_names_every_refused_key():
    body = SettingsBulkUpsertRequest(values={
        "greeting": "hi",
        "planning_provider": "openai_compatible",
        "openai_base_url": "https://api.openai.com/v1",
    })
    with pytest.raises(HTTPException) as err:
        asyncio.run(bulk_upsert_settings(body, ORG_SCOPE, ADMIN))
    assert err.value.status_code == 400
    assert "openai_base_url, planning_provider" in err.value.detail


def test_single_key_write_is_refused_in_org_mode():
    with pytest.raises(HTTPException) as err:
        asyncio.run(upsert_setting("planning_provider", SettingUpsertRequest(value="anthropic"), ORG_SCOPE, ADMIN))
    assert err.value.status_code == 400


@pytest.fixture()
def tenancy(monkeypatch):
    from cowork.common.settings.app_settings import get_app_settings

    def set_mode(mode: str) -> None:
        monkeypatch.setenv("COWORK_TENANCY_MODE", mode)
        get_app_settings.cache_clear()

    yield set_mode
    get_app_settings.cache_clear()


def _stuck() -> UserSettings:
    return UserSettings.model_construct(
        planning_provider=Provider.OPENAI_COMPATIBLE,
        coding_provider=Provider.OPENAI_COMPATIBLE,
        router_provider=Provider.ANTHROPIC,
        openai_base_url="https://api.openai.com/v1",
        anthropic_api_key=None,
        openai_api_key=None,
        gemini_api_key=None,
        openai_compatible_api_key=None,
        minds_api_key=None,
    )


def test_org_mode_resolves_stored_own_model_rows_to_mindshub(tenancy):
    from cowork.services.browser import llm_on_mindshub

    tenancy("org")
    stuck = _stuck()
    assert stuck.resolved_planning_provider is Provider.MINDS_CLOUD
    assert stuck.resolved_coding_provider is Provider.MINDS_CLOUD
    assert stuck.resolved_router_provider is Provider.MINDS_CLOUD
    # The browser is offered on Web only when the agent runs on MindsHub.
    assert llm_on_mindshub(stuck)


def test_local_mode_still_resolves_the_configured_own_endpoint(tenancy):
    tenancy("local")
    assert _stuck().resolved_planning_provider is Provider.OPENAI_COMPATIBLE
