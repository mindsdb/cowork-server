"""A self-hosted server treats minds_url as usable only when the operator set it;
the default MindsHub host never counts there."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from anton.config.settings import AntonSettings
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine
from starlette.requests import Request

import cowork.models.setting  # noqa: F401  (registers the settings table)
from cowork.api.v1.endpoints import coding, coding_runtime
from cowork.common.settings import user_settings
from cowork.coding import runtime
from cowork.coding.engines.base import EngineCredentials
from cowork.common.settings import runtime_credential
from cowork.common.settings.app_settings import get_app_settings
from cowork.common.settings.user_settings import Provider, UserSettings, mindshub_url_configured
from cowork.db.scoped import LOCAL_SCOPE
from cowork.handlers.jev_route import gate_mode
from cowork.harnesses.anton_harness.harness import anton_settings_for_user
from cowork.services import mindshub_teams
from cowork.services.mindshub_client import MindsHubAnswer, MindsHubReply
from cowork.services.quick_edit import NO_DECISIONS, decisions_for
from cowork.services.settings import SettingService
from _self_hosted import enable_self_hosted


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("COWORK_DEPLOYMENT_KIND", raising=False)
    monkeypatch.delenv("MINDS_URL", raising=False)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


@pytest.fixture
def self_hosted(monkeypatch):
    enable_self_hosted(monkeypatch)
    get_app_settings.cache_clear()


def test_self_hosted_with_no_minds_url_is_not_configured(self_hosted):
    assert UserSettings().minds_url
    assert mindshub_url_configured(UserSettings()) is False


def test_self_hosted_with_an_empty_minds_url_is_not_configured(self_hosted, monkeypatch):
    monkeypatch.setenv("MINDS_URL", "  ")
    assert mindshub_url_configured(UserSettings()) is False


def test_self_hosted_with_minds_url_in_the_environment_is_configured(self_hosted, monkeypatch):
    monkeypatch.setenv("MINDS_URL", "https://hub.example.com/v1")
    assert mindshub_url_configured(UserSettings()) is True


def test_self_hosted_with_a_stored_minds_url_is_configured(self_hosted):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        service = SettingService(session)
        assert mindshub_url_configured(service.load()) is False
        service.upsert_setting("minds_url", "https://hub.example.com/v1")
        assert mindshub_url_configured(service.load()) is True


def test_a_server_that_is_not_self_hosted_is_always_configured():
    assert mindshub_url_configured(UserSettings()) is True


def _own_endpoint_and_a_mindshub_key() -> UserSettings:
    # The router role has no key of its own, so it resolves to the first keyed provider.
    return UserSettings(
        minds_api_key="mdb_x",
        openai_base_url="http://llm.internal/v1",
        planning_provider=Provider.OPENAI_COMPATIBLE,
        coding_provider=Provider.OPENAI_COMPATIBLE,
        router_provider=Provider.ANTHROPIC,
    )


def test_self_hosted_with_no_minds_url_never_falls_back_to_mindshub(self_hosted):
    assert _own_endpoint_and_a_mindshub_key().resolved_router_provider is Provider.OPENAI_COMPATIBLE


def test_self_hosted_with_minds_url_set_runs_an_unkeyed_role_on_the_planning_provider(self_hosted, monkeypatch):
    monkeypatch.setenv("MINDS_URL", "https://hub.example.com/v1")
    assert _own_endpoint_and_a_mindshub_key().resolved_router_provider is Provider.OPENAI_COMPATIBLE


def test_a_desktop_falls_back_to_mindshub():
    assert _own_endpoint_and_a_mindshub_key().resolved_router_provider is Provider.MINDS_CLOUD


def _mindshub_roles_and_nothing_else() -> UserSettings:
    return UserSettings(
        minds_api_key="mdb_x",
        planning_provider=Provider.MINDS_CLOUD,
        coding_provider=Provider.MINDS_CLOUD,
        router_provider=Provider.MINDS_CLOUD,
    )


def test_self_hosted_with_no_minds_url_never_resolves_a_mindshub_role_to_it(self_hosted):
    settings = _mindshub_roles_and_nothing_else()
    resolved = {settings.resolved_planning_provider, settings.resolved_coding_provider, settings.resolved_router_provider}
    assert Provider.MINDS_CLOUD not in resolved
    assert gate_mode(settings) == "llm"


def test_self_hosted_with_no_minds_url_asks_for_it_not_for_a_key(self_hosted):
    status = _mindshub_roles_and_nothing_else().config_status
    assert status["config_ready"] is False
    assert "MINDS_URL" in status["config_error"]


def test_self_hosted_with_minds_url_set_keeps_mindshub_roles(self_hosted, monkeypatch):
    monkeypatch.setenv("MINDS_URL", "https://hub.example.com/v1")
    assert _mindshub_roles_and_nothing_else().resolved_router_provider is Provider.MINDS_CLOUD


@pytest.fixture
def no_anton_env_file(monkeypatch):
    monkeypatch.setitem(AntonSettings.model_config, "env_file", None)


def test_self_hosted_with_no_minds_url_gives_the_agent_no_mindshub_key_or_url(self_hosted, no_anton_env_file):
    agent = anton_settings_for_user(_mindshub_roles_and_nothing_else())
    assert not agent.minds_api_key
    assert agent.minds_url == ""


def test_self_hosted_with_minds_url_set_gives_the_agent_its_mindshub_key_and_url(
    self_hosted, no_anton_env_file, monkeypatch
):
    monkeypatch.setenv("MINDS_URL", "https://hub.example.com/v1")
    agent = anton_settings_for_user(_mindshub_roles_and_nothing_else())
    assert (agent.minds_api_key, agent.minds_url) == ("mdb_x", "https://hub.example.com/v1")


def test_self_hosted_with_no_minds_url_asks_for_decisions_without_a_mindshub_key(self_hosted, no_anton_env_file):
    seen = []
    anton = SimpleNamespace(
        decisions_available=lambda settings: seen.append((settings.minds_api_key, settings.minds_url)) or False,
        decisions_config=lambda settings: None,
    )
    assert decisions_for(anton, _mindshub_roles_and_nothing_else()) is NO_DECISIONS
    assert seen == [("", "")]


def test_self_hosted_with_no_minds_url_gives_code_mode_no_mindshub_key_or_url(self_hosted):
    assert coding._credentials(_mindshub_roles_and_nothing_else(), LOCAL_SCOPE) == EngineCredentials(minds_url="", minds_api_key="")


def test_self_hosted_with_minds_url_set_gives_code_mode_its_mindshub_key_and_url(self_hosted, monkeypatch):
    monkeypatch.setenv("MINDS_URL", "https://hub.example.com/v1")
    credentials = coding._credentials(_mindshub_roles_and_nothing_else(), LOCAL_SCOPE)
    assert (credentials.minds_url, credentials.minds_api_key) == ("https://hub.example.com/v1", "mdb_x")


def test_self_hosted_with_no_minds_url_gives_the_runtime_inference_proxy_no_mindshub_key(self_hosted, monkeypatch):
    sent = []

    async def proxy_inference(request, path, credentials):
        sent.append(credentials)

    monkeypatch.setattr(coding_runtime, "_control", lambda: SimpleNamespace(authenticate_run_token=lambda *_args: None))
    monkeypatch.setattr(coding_runtime, "SettingService", lambda *_args: SimpleNamespace(load=_mindshub_roles_and_nothing_else))
    monkeypatch.setattr(coding_runtime, "proxy_inference", proxy_inference)
    request = Request({"type": "http", "method": "POST", "path": "/", "headers": [(b"authorization", b"Bearer run-token")]})
    asyncio.run(coding_runtime.runtime_inference_proxy("computer", "run", "responses", request, scope=None, session=None))
    assert sent == [EngineCredentials(minds_url="", minds_api_key="")]


@pytest.fixture
def mindshub_asked(monkeypatch):
    for name in ("AUTH_SERVICE_BASE_URL", "COWORK_TURN_AUTH_INTERNAL_BASE_URL", "ENV", "COWORK_MINDS_AUTH_ORIGIN"):
        monkeypatch.delenv(name, raising=False)
    asked = []

    async def reply(path, bearer):
        asked.append(bearer)
        return MindsHubReply(MindsHubAnswer.OK, payload={"permissions": []})

    mindshub_teams.reset_caches_for_tests()
    monkeypatch.setattr(mindshub_teams, "get_mindshub_reply", reply)
    yield asked
    mindshub_teams.reset_caches_for_tests()


def test_self_hosted_code_mode_with_minds_url_elsewhere_never_reads_zdr(self_hosted, mindshub_asked, monkeypatch):
    # The read goes to MindsHub's auth host whatever MINDS_URL says.
    monkeypatch.setenv("MINDS_URL", "https://hub.example.com/v1")
    assert runtime._zdr_known_on(coding._credentials(_mindshub_roles_and_nothing_else(), LOCAL_SCOPE)) is False
    assert mindshub_asked == []


def test_self_hosted_code_mode_with_minds_url_on_mindshub_reads_zdr(self_hosted, mindshub_asked, monkeypatch):
    monkeypatch.setenv("MINDS_URL", "https://api.mindshub.ai/v1")
    runtime._zdr_known_on(coding._credentials(_mindshub_roles_and_nothing_else(), LOCAL_SCOPE))
    assert mindshub_asked == ["mdb_x"]


def test_self_hosted_code_mode_refusal_without_minds_url_names_it(self_hosted):
    # The renderer reads the prefix; the key is always set on a self-hosted server.
    message = runtime_credential.missing_minds_key_message()
    assert message.startswith("MindsHub is not connected") and "MINDS_URL" in message


@pytest.fixture
def no_role_env(monkeypatch):
    for name in ("PLANNING_PROVIDER", "CODING_PROVIDER", "ROUTER_PROVIDER", "PLANNING_MODEL", "CODING_MODEL", "ROUTER_MODEL"):
        monkeypatch.delenv(name, raising=False)


def _own_endpoint_only(**keys) -> UserSettings:
    return UserSettings(
        minds_api_key="mdb_x", openai_base_url="http://llm.internal/v1",
        planning_provider=Provider.OPENAI_COMPATIBLE, planning_model="big", **keys,
    )


def test_self_hosted_router_with_no_provider_set_runs_on_the_planning_endpoint_with_its_model(
    self_hosted, no_role_env
):
    settings = _own_endpoint_only(openai_compatible_api_key="k", router_model="fast")
    assert settings.resolved_router_provider is Provider.OPENAI_COMPATIBLE
    assert settings.resolved_coding_provider is Provider.OPENAI_COMPATIBLE
    assert (settings.resolved_router_model, settings.resolved_gate_model) == ("fast", "fast")


def test_self_hosted_roles_with_no_model_set_run_the_planning_model_on_an_endpoint_with_no_default(
    self_hosted, no_role_env
):
    # The server fills in the Anthropic defaults for these roles; that is no model of the operator's.
    settings = _own_endpoint_only(openai_compatible_api_key="k")
    assert (settings.resolved_coding_model, settings.resolved_router_model) == ("big", "big")
    assert settings.resolved_gate_model == "big"


def test_self_hosted_unkeyed_router_never_falls_back_to_openai_on_a_shared_key(self_hosted, no_role_env):
    # Without OPENAI_BASE_URL in the environment, OpenAI here would mean api.openai.com.
    settings = _own_endpoint_only(openai_api_key="sk-shared")
    assert settings.resolved_router_provider is Provider.OPENAI_COMPATIBLE
    assert settings.resolved_coding_provider is Provider.OPENAI_COMPATIBLE


def test_self_hosted_router_set_to_an_unkeyed_provider_drops_that_providers_model(self_hosted, no_role_env):
    settings = _own_endpoint_only(openai_compatible_api_key="k", router_provider=Provider.ANTHROPIC, router_model="claude-x")
    assert settings.resolved_router_provider is Provider.OPENAI_COMPATIBLE
    assert settings.resolved_router_model == "big"


def _agent_on_anthropic() -> UserSettings:
    return UserSettings(
        minds_api_key="mdb_x", anthropic_api_key="sk-ant", planning_provider=Provider.ANTHROPIC,
        coding_provider=Provider.ANTHROPIC, router_provider=Provider.ANTHROPIC,
    )


def test_self_hosted_code_mode_reads_zdr_from_mindshub_whatever_the_agent_runs_on(
    self_hosted, mindshub_asked, monkeypatch
):
    # Codex always runs on MindsHub, so its web search follows MindsHub's ZDR answer.
    monkeypatch.setenv("MINDS_URL", "https://api.mindshub.ai/v1")
    runtime._zdr_known_on(coding._credentials(_agent_on_anthropic(), LOCAL_SCOPE))
    assert mindshub_asked == ["mdb_x"]


def test_self_hosted_remote_code_run_reads_zdr_from_mindshub_whatever_the_agent_runs_on(
    self_hosted, mindshub_asked, monkeypatch
):
    monkeypatch.setenv("MINDS_URL", "https://api.mindshub.ai/v1")
    monkeypatch.setattr(user_settings, "get_user_settings", lambda _scope: _agent_on_anthropic())
    asyncio.run(coding_runtime._zdr_known_on(LOCAL_SCOPE))
    assert mindshub_asked == ["mdb_x"]
