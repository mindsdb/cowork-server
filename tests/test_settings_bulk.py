"""ENG-1126: atomic, side-effect-free settings writes.

save_all is all-or-nothing (a Settings save can't half-apply), and test-providers
is read-only (a "test" no longer silently writes provider_status).
"""
import pytest
from fastapi import HTTPException

from cowork.api.v1.endpoints.settings import bulk_upsert_settings
from cowork.db.scoped import LOCAL_SCOPE
from cowork.db.session import get_open_session
from cowork.schemas.settings import SettingsBulkUpsertRequest
from cowork.services.settings import SettingService


def _cleanup(session, *keys):
    svc = SettingService(session)
    for k in keys:
        try:
            svc.delete_setting(k)
        except ValueError:
            pass


def test_save_all_writes_every_key_in_one_transaction():
    session = get_open_session()
    try:
        _cleanup(session, "greeting", "tone", "planning_provider")
        svc = SettingService(session)
        written = svc.save_all(
            {"greeting": "hello", "tone": "formal", "planning_provider": "openai"}
        )
        assert set(written) == {"greeting", "tone", "planning_provider"}
        loaded = svc.load()
        assert loaded.greeting == "hello"
        assert loaded.tone == "formal"
        assert loaded.planning_provider.value == "openai"
    finally:
        _cleanup(session, "greeting", "tone", "planning_provider")
        session.close()


def test_favicon_round_trips_through_save_list_and_clear():
    favicon = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg'/%3E"
    session = get_open_session()
    try:
        _cleanup(session, "favicon", "nav_logo")
        service = SettingService(session)
        service.save_all({"favicon": favicon, "nav_logo": "sidebar-logo"})
    finally:
        session.close()

    session = get_open_session()
    try:
        service = SettingService(session)
        assert service.load().favicon == favicon
        setting = next(row for row in service.list_settings() if row.key == "favicon")
        assert setting.value == favicon
        assert setting.is_sensitive is False
        assert setting.is_set is True

        service.save_all({"favicon": ""})
        assert service.get_setting("favicon").value == ""
        assert service.load().favicon == ""
        assert service.get_setting("nav_logo").value == "sidebar-logo"
    finally:
        _cleanup(session, "favicon", "nav_logo")
        session.close()


def test_save_all_is_all_or_nothing_on_an_invalid_value():
    session = get_open_session()
    try:
        _cleanup(session, "greeting", "planning_provider")
        svc = SettingService(session)
        with pytest.raises(ValueError):
            svc.save_all(
                {"greeting": "written?", "planning_provider": "not-a-provider"}
            )
        # The valid key in the same batch must NOT have been written.
        assert svc._fetch_row("greeting") is None
    finally:
        _cleanup(session, "greeting", "planning_provider")
        session.close()


def test_save_all_skips_masked_and_none():
    session = get_open_session()
    try:
        _cleanup(session, "anthropic_api_key", "greeting")
        svc = SettingService(session)
        written = svc.save_all({"anthropic_api_key": "***", "greeting": "hi"})
        assert written == ["greeting"]
        assert svc._fetch_row("anthropic_api_key") is None
    finally:
        _cleanup(session, "anthropic_api_key", "greeting")
        session.close()


async def test_bulk_endpoint_400s_on_invalid_and_writes_nothing():
    session = get_open_session()
    try:
        _cleanup(session, "tone", "planning_provider")
        with pytest.raises(HTTPException) as exc:
            await bulk_upsert_settings(
                SettingsBulkUpsertRequest(
                    values={"tone": "casual", "planning_provider": "nope"}
                ),
                LOCAL_SCOPE,
                None,
            )
        assert exc.value.status_code == 400
        assert SettingService(session)._fetch_row("tone") is None
    finally:
        _cleanup(session, "tone", "planning_provider")
        session.close()


async def test_bulk_endpoint_turns_the_limits_switch_on_with_new_budgets():
    """First save with the limits switch on, through the app's own session:
    it used to stage the switch twice and answer 500."""
    keys = ("limits_enabled", "max_tool_rounds", "max_continuations")
    session = get_open_session()
    try:
        _cleanup(session, *keys)
        await bulk_upsert_settings(
            SettingsBulkUpsertRequest(
                values={"limits_enabled": "true", "max_tool_rounds": "5", "max_continuations": "2"}
            ),
            LOCAL_SCOPE,
            None,
        )
        loaded = SettingService(session).load()
        assert loaded.limits_enabled is True
        assert loaded.max_tool_rounds == 5
        assert loaded.max_continuations == 2
    finally:
        _cleanup(session, *keys)
        session.close()


async def test_test_providers_does_not_persist(monkeypatch):
    from cowork.api.v1.endpoints import settings as ep

    async def fake_ping(providers, *, use_default_minds_host=True):
        from cowork.services.providers import ProviderPingResults

        return ProviderPingResults(
            statuses={"anthropic": "ok"}, details={"anthropic": "connected"}, denials={}
        )

    monkeypatch.setattr(ep, "ping_providers", fake_ping)

    session = get_open_session()
    try:
        _cleanup(session, "anthropic_api_key", "provider_status", "provider_status_details")
        SettingService(session).upsert_setting("anthropic_api_key", "sk-test")

        result = await ep.test_providers(
            LOCAL_SCOPE,
            ep._TestProvidersBody(providers=[{"type": "anthropic", "apiKey": "***"}]),
        )
        assert result["providerStatus"] == {"anthropic": "ok"}
        # The point of ENG-1126: a test writes nothing.
        svc = SettingService(session)
        assert svc._fetch_row("provider_status") is None
        assert svc._fetch_row("provider_status_details") is None
    finally:
        _cleanup(session, "anthropic_api_key", "provider_status", "provider_status_details")
        session.close()


async def test_bulk_upsert_skips_none_values():
    # `None` is a skip sentinel alongside "***" (the client's write-diff sends
    # it for untouched fields) — it must validate, not 422, and write nothing.
    session = get_open_session()
    try:
        _cleanup(session, "greeting", "tone")
        result = await bulk_upsert_settings(
            SettingsBulkUpsertRequest(values={"greeting": None, "tone": "formal"}),
            LOCAL_SCOPE,
            None,
        )
        assert result["updated"] == ["tone"]
        assert SettingService(session)._fetch_row("greeting") is None
    finally:
        _cleanup(session, "greeting", "tone")
        session.close()


async def test_bulk_endpoint_saves_show_figure_sources():
    session = get_open_session()
    try:
        _cleanup(session, "show_figure_sources")
        result = await bulk_upsert_settings(
            SettingsBulkUpsertRequest(values={"show_figure_sources": "false"}),
            LOCAL_SCOPE,
            None,
        )
        assert result["updated"] == ["show_figure_sources"]
        assert SettingService(session).load().show_figure_sources is False
    finally:
        _cleanup(session, "show_figure_sources")
        session.close()


# ── The browser needs a decisions model (ENG-4138) ─────────────────────────

_DECISION_KEYS = ("browser_enabled", "jev_decisions_enabled", "decision_model_url", "decision_model_api_key")


async def test_turning_the_browser_on_without_a_decisions_model_400s_and_writes_nothing():
    session = get_open_session()
    try:
        _cleanup(session, *_DECISION_KEYS)
        with pytest.raises(HTTPException) as exc:
            await bulk_upsert_settings(
                SettingsBulkUpsertRequest(values={"jev_decisions_enabled": "false", "browser_enabled": "true"}),
                LOCAL_SCOPE,
                None,
            )
        assert exc.value.status_code == 400 and "decisions model" in exc.value.detail
        assert SettingService(session)._fetch_row("browser_enabled") is None
        # Off is always fine.
        result = await bulk_upsert_settings(
            SettingsBulkUpsertRequest(values={"jev_decisions_enabled": "false", "browser_enabled": "false"}),
            LOCAL_SCOPE,
            None,
        )
        assert set(result["updated"]) == {"jev_decisions_enabled", "browser_enabled"}
    finally:
        _cleanup(session, *_DECISION_KEYS)
        session.close()


async def test_the_organizations_own_decision_model_and_the_browser_save_together(monkeypatch):
    from cowork.services import browser

    # Where the organization's model reaches the browser (an anton that takes it).
    monkeypatch.setattr(browser, "own_model_reaches_browser", lambda: True)
    session = get_open_session()
    try:
        _cleanup(session, *_DECISION_KEYS)
        await bulk_upsert_settings(
            SettingsBulkUpsertRequest(values={
                "jev_decisions_enabled": "false", "browser_enabled": "true",
                "decision_model_url": "https://decide.example.test/v1/systemone", "decision_model_api_key": "own",
            }),
            LOCAL_SCOPE,
            None,
        )
        loaded = SettingService(session).load()
        assert loaded.browser_enabled is True and loaded.decision_model_url.endswith("/systemone")
        # Clearing it later is allowed: the browser then reads as off.
        await bulk_upsert_settings(
            SettingsBulkUpsertRequest(values={"decision_model_url": ""}), LOCAL_SCOPE, None,
        )
        from cowork.services.browser import browser_runs

        assert browser_runs(SettingService(session).load()) is False
    finally:
        _cleanup(session, *_DECISION_KEYS)
        session.close()


async def test_an_own_decision_model_the_browser_cant_reach_doesnt_turn_it_on(monkeypatch):
    """No proxy URL on the web, or an anton that predates it on the desktop:
    the browser would never ask the organization's model, so it can't be
    what lets the browser on, and the refusal says why."""
    from cowork.services import browser

    monkeypatch.setattr(browser, "own_model_reaches_browser", lambda: False)
    session = get_open_session()
    try:
        _cleanup(session, *_DECISION_KEYS)
        with pytest.raises(HTTPException) as exc:
            await bulk_upsert_settings(
                SettingsBulkUpsertRequest(values={
                    "jev_decisions_enabled": "false", "browser_enabled": "true",
                    "decision_model_url": "https://decide.example.test/v1/systemone", "decision_model_api_key": "own",
                }),
                LOCAL_SCOPE,
                None,
            )
        assert exc.value.status_code == 400 and "can't use the organization's own decision model" in exc.value.detail
        assert SettingService(session)._fetch_row("browser_enabled") is None
    finally:
        _cleanup(session, *_DECISION_KEYS)
        session.close()


@pytest.mark.parametrize("url", [
    "decisions.example.test/v1", "ftp://decisions.example.test/v1", "https://", "https:///v1", "http://[::1",
    "https://u:p@decide.example.test/v1",
])
async def test_a_decision_model_url_without_a_scheme_and_host_is_refused_on_save(url):
    """Both writers refuse it, as Settings' test does, and nothing is
    written: the gate can't send to it, and anton's browser refuses it."""
    from cowork.api.v1.endpoints.settings import upsert_setting
    from cowork.schemas.settings import SettingUpsertRequest

    session = get_open_session()
    try:
        _cleanup(session, *_DECISION_KEYS)
        with pytest.raises(HTTPException) as exc:
            await bulk_upsert_settings(
                SettingsBulkUpsertRequest(values={"decision_model_url": url, "decision_model_api_key": "own"}),
                LOCAL_SCOPE,
                None,
            )
        assert exc.value.status_code == 400 and "full web address" in exc.value.detail
        with pytest.raises(HTTPException) as exc:
            await upsert_setting("decision_model_url", SettingUpsertRequest(value=url), LOCAL_SCOPE, None)
        assert exc.value.status_code == 400
        service = SettingService(session)
        assert service._fetch_row("decision_model_url") is None and service._fetch_row("decision_model_api_key") is None
    finally:
        _cleanup(session, *_DECISION_KEYS)
        session.close()


async def test_a_decision_model_url_saves_with_a_scheme_and_host_and_clears_blank():
    from cowork.api.v1.endpoints.settings import upsert_setting
    from cowork.schemas.settings import SettingUpsertRequest

    session = get_open_session()
    try:
        _cleanup(session, *_DECISION_KEYS)
        for url in ("https://decide.example.test/v1/systemone", " http://10.0.0.5:8080/decide ", ""):
            await upsert_setting("decision_model_url", SettingUpsertRequest(value=url), LOCAL_SCOPE, None)
            assert SettingService(session).load().decision_model_url == url
    finally:
        _cleanup(session, *_DECISION_KEYS)
        session.close()


async def test_a_stored_url_the_browser_refuses_asks_for_a_decision_model_again(monkeypatch):
    """A URL stored before Settings checked it, where the organization's model
    would reach the browser: the refusal asks for a decision model, not for
    Jev, since a corrected URL is what turns the browser on, as status says
    (`browser.own_decisions_unused` is false)."""
    from cowork.services import browser

    monkeypatch.setattr(browser, "own_model_reaches_browser", lambda: True)
    session = get_open_session()
    try:
        _cleanup(session, *_DECISION_KEYS)
        SettingService(session).save_all({
            "jev_decisions_enabled": "false",
            "decision_model_url": "decisions.example.test/v1", "decision_model_api_key": "own",
        })
        assert browser.own_decisions_unused(SettingService(session).load()) is False
        with pytest.raises(HTTPException) as exc:
            await bulk_upsert_settings(
                SettingsBulkUpsertRequest(values={"browser_enabled": "true"}), LOCAL_SCOPE, None,
            )
        assert exc.value.status_code == 400 and "needs a decisions model" in exc.value.detail
        await bulk_upsert_settings(
            SettingsBulkUpsertRequest(values={
                "browser_enabled": "true", "decision_model_url": "https://decide.example.test/v1",
            }),
            LOCAL_SCOPE,
            None,
        )
        assert SettingService(session).load().browser_enabled is True
    finally:
        _cleanup(session, *_DECISION_KEYS)
        session.close()


def test_a_bad_decision_model_url_stored_before_the_check_still_loads():
    """The check is on the write, not the field: a value stored earlier
    can't break reading settings."""
    session = get_open_session()
    try:
        _cleanup(session, *_DECISION_KEYS)
        service = SettingService(session)
        service.save_all({"decision_model_url": "decisions.example.test/v1"})
        assert service.load().decision_model_url == "decisions.example.test/v1"
        listed = {row.key: row.value for row in service.list_settings()}
        assert listed["decision_model_url"] == "decisions.example.test/v1"
    finally:
        _cleanup(session, *_DECISION_KEYS)
        session.close()


@pytest.fixture
def probed(monkeypatch):
    """The decision endpoint Settings' test reaches, recorded, answering ``error``."""
    from types import SimpleNamespace

    from cowork.handlers import jev_route

    state = SimpleNamespace(calls=[], error="")

    async def probe(target, *, model, timeout_seconds):
        state.calls.append((target.url, target.api_key, model))
        return jev_route.JevRoute(ms=5, error=state.error)

    monkeypatch.setattr(jev_route, "probe", probe)
    return state


async def test_the_decision_model_test_sends_the_typed_endpoint_and_key(probed):
    from cowork.api.v1.endpoints import settings as ep

    body = ep._TestDecisionModelBody.model_validate(
        {"url": "https://decide.example.test/v1/systemone", "apiKey": "typed", "model": "jev-own"},
    )
    assert await ep.check_decision_model(body, LOCAL_SCOPE, None) == {"ok": True, "error": None, "ms": 5}
    probed.error = "http_401"
    assert (await ep.check_decision_model(body, LOCAL_SCOPE, None))["error"] == "http_401"
    assert probed.calls[0] == ("https://decide.example.test/v1/systemone", "typed", "jev-own")


async def test_the_decision_model_test_sends_the_stored_key_only_to_the_stored_url(probed):
    from cowork.api.v1.endpoints import settings as ep

    session = get_open_session()
    try:
        _cleanup(session, *_DECISION_KEYS)
        SettingService(session).save_all({
            "decision_model_url": "https://decide.example.test/v1/systemone", "decision_model_api_key": "stored",
        })
        stored = ep._TestDecisionModelBody.model_validate({"apiKey": "***"})
        assert (await ep.check_decision_model(stored, LOCAL_SCOPE, None))["ok"] is True
        assert probed.calls == [("https://decide.example.test/v1/systemone", "stored", "jev")]
        elsewhere = ep._TestDecisionModelBody.model_validate({"url": "https://attacker.example.test/collect"})
        with pytest.raises(HTTPException) as exc:
            await ep.check_decision_model(elsewhere, LOCAL_SCOPE, None)
        assert exc.value.status_code == 400 and len(probed.calls) == 1
    finally:
        _cleanup(session, *_DECISION_KEYS)
        session.close()


async def test_only_an_organization_admin_tests_the_decision_model(probed):
    from cowork.api.v1.endpoints import settings as ep
    from cowork.db.scoped import TenantScope
    from cowork.principal import ORG_MANAGE_ROLE, Principal

    scope = TenantScope(org_mode=True, org_id="org-1", user_id="u1")
    body = ep._TestDecisionModelBody.model_validate({"url": "https://decide.example.test/d", "apiKey": "typed"})
    with pytest.raises(HTTPException) as exc:
        await ep.check_decision_model(body, scope, Principal(user_id="u1", org_id="org-1"))
    assert exc.value.status_code == 403 and probed.calls == []
    admin = Principal(user_id="u1", org_id="org-1", roles=frozenset({ORG_MANAGE_ROLE}))
    assert (await ep.check_decision_model(body, scope, admin))["ok"] is True
