"""Tests for backfill_minds_url — rewrite the legacy MindsHub host.

The MindsHub default base URL changed from https://mdb.ai to
https://api.mindshub.ai, but no migration updated existing rows. mdb.ai's
/api/v1 path now 404s, so a pre-flip user is stuck with a failing provider
and no UI field to fix it. backfill_minds_url heals those rows on boot.
"""

import json

import pytest
from sqlmodel import Session, create_engine

from cowork import migrations
from cowork.common.settings.app_settings import default_minds_api_host
from cowork.db.session import get_open_session
from cowork.migrations import backfill_minds_url
from cowork.models.setting import Setting
from cowork.services.settings import SettingService

CANONICAL = default_minds_api_host()


def _seed(session, key, value):
    SettingService(session).upsert_setting(key, value)


def _value(session, key):
    row = SettingService(session)._fetch_row(key)
    return row.value if row else None


def test_backfill_rewrites_providers_json_mindsurl(tmp_path):
    session = get_open_session()
    try:
        providers = [
            {"type": "anthropic", "apiKey": "***", "isDefault": True},
            {"type": "minds-cloud", "apiKey": "***", "mindsUrl": "https://mdb.ai", "isDefault": False},
        ]
        _seed(session, "providers_json", json.dumps(providers))
        _seed(session, "minds_url", "https://mdb.ai")

        changed = backfill_minds_url(session)
        assert changed is True

        pj = json.loads(_value(session, "providers_json"))
        minds = next(p for p in pj if p["type"] == "minds-cloud")
        assert minds["mindsUrl"] == CANONICAL
        assert "mdb.ai" not in _value(session, "providers_json")
        assert _value(session, "minds_url") == CANONICAL
    finally:
        SettingService(session).delete_setting("providers_json")
        SettingService(session).delete_setting("minds_url")


def test_backfill_is_idempotent_and_noop_when_clean(tmp_path):
    session = get_open_session()
    try:
        providers = [{"type": "minds-cloud", "apiKey": "***", "mindsUrl": CANONICAL}]
        _seed(session, "providers_json", json.dumps(providers))

        # Already canonical → no change reported.
        assert backfill_minds_url(session) is False
        assert "mdb.ai" not in _value(session, "providers_json")

        # Re-introduce the legacy host (simulating a stale "Save settings"),
        # confirm a subsequent boot self-heals, then is a no-op again.
        _seed(session, "providers_json", json.dumps(
            [{"type": "minds-cloud", "apiKey": "***", "mindsUrl": "https://mdb.ai"}]
        ))
        assert backfill_minds_url(session) is True
        assert backfill_minds_url(session) is False
    finally:
        SettingService(session).delete_setting("providers_json")


def test_backfill_handles_trailing_slash_and_http(tmp_path):
    session = get_open_session()
    try:
        _seed(session, "minds_url", "http://mdb.ai/")
        assert backfill_minds_url(session) is True
        assert _value(session, "minds_url") == CANONICAL + "/"
    finally:
        SettingService(session).delete_setting("minds_url")


def test_desktop_imports_skip_host_aliases_after_every_seed(private_inference_launch, monkeypatch, caplog):
    fixture = {
        "ANTON_MINDS_URL": "https://stale-api.example.test",
        "ANTON_PUBLISH_URL": "https://stale-publisher.example.test",
        "ANTON_OPENAI_BASE_URL": "https://provider.example.test/v1",
    }
    monkeypatch.setattr(migrations, "_parse_env_file", lambda: fixture)
    engine = create_engine("sqlite://")
    Setting.__table__.create(engine)
    with Session(engine) as session:
        assert migrations.migrate_env_to_db(session)
        assert not migrations.migrate_env_to_db(session)
        sentinel = SettingService(session)._fetch_row(migrations._MIGRATION_SENTINEL)
        session.delete(sentinel)
        session.commit()
        assert migrations.migrate_env_to_db(session)
        assert migrations.sync_env_vars_to_db(session, fixture) == ["openai_base_url"]
        assert _value(session, "minds_url") is None
        assert _value(session, "publish_url") is None
        assert _value(session, "openai_base_url") == fixture["ANTON_OPENAI_BASE_URL"]
    ignored = [record for record in caplog.records if getattr(record, "event", "") == "desktop_host_import_ignored"]
    assert {record.env_name for record in ignored} == {"ANTON_MINDS_URL", "ANTON_PUBLISH_URL"}
    assert all("example.test" not in str(record.__dict__) for record in ignored)


def test_standalone_imports_keep_operator_hosts(nothing_held):
    engine = create_engine("sqlite://")
    Setting.__table__.create(engine)
    with Session(engine) as session:
        migrations.sync_env_vars_to_db(session, {
            "ANTON_MINDS_URL": "https://operator-api.example.test",
            "ANTON_PUBLISH_URL": "https://operator-publish.example.test",
        })
        assert _value(session, "minds_url") == "https://operator-api.example.test"
        assert _value(session, "publish_url") == "https://operator-publish.example.test"


def test_legacy_backfill_edits_only_the_minds_card_once(monkeypatch):
    target = "https://mdb.ai.example.test:8443"
    monkeypatch.setattr(migrations, "desktop_minds_api_origin", lambda: target)
    legacy = {"type": "minds-cloud", "mindsUrl": "https://MDB.AI/v1", "name": "https://mdb.ai"}
    private = {"type": "minds-cloud", "mindsUrl": target}
    other = {"type": "openai-compatible", "baseUrl": "https://mdb.ai.example.test/v1"}
    engine = create_engine("sqlite://")
    Setting.__table__.create(engine)
    with Session(engine) as session:
        _seed(session, "providers_json", json.dumps([legacy, private, other]))
        assert backfill_minds_url(session)
        assert json.loads(_value(session, "providers_json")) == [{**legacy, "mindsUrl": target + "/v1"}, private, other]
        assert not backfill_minds_url(session)


@pytest.mark.parametrize(("base_url", "openai_key", "provider"), [
    ("http://gateway.example:8111/v1", "", "openai_compatible"),
    ("http://gateway.example:8443/v1", "", "minds_cloud"),
    ("https://api.staging.mindshub.ai/v1", "", "minds_cloud"),
    ("", "test-openai-key", "openai_compatible"),
    ("", "", "minds_cloud"),
])
def test_desktop_imports_select_the_provider_for_its_endpoint(
    private_inference_launch, monkeypatch, base_url, openai_key, provider,
):
    imported = {
        "ANTON_MINDS_API_KEY": "test-minds-key", "ANTON_OPENAI_API_KEY": openai_key,
        "ANTON_MINDS_URL": "http://gateway.example:8443", "ANTON_OPENAI_BASE_URL": base_url,
        "ANTON_CODING_PROVIDER": "openai-compatible",
    }
    monkeypatch.setattr(migrations, "_parse_env_file", lambda: imported)
    engine = create_engine("sqlite://")
    Setting.__table__.create(engine)
    with Session(engine) as session:
        assert migrations.migrate_env_to_db(session)
        assert _value(session, "coding_provider") == provider
        SettingService(session).upsert_setting("coding_provider", "anthropic")
        migrations.sync_env_vars_to_db(session, imported)
        assert _value(session, "coding_provider") == provider
