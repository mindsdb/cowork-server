"""Hosted web search stays off on the switched openai_compatible path.

On anton's Responses flavor, either ChatSessionConfig web flag becomes OpenAI's
hosted web_search tool. That tool reads the web from the provider's side,
outside the deployment's egress gateway (on Azure it runs on Bing). So when
COWORK_OPENAI_COMPATIBLE_API puts an openai_compatible planning provider on
that path, both sessions built on the planning role, a chat turn's and a
connector credential probe's, turn both flags off. Every other session keeps
anton's defaults: MindsHub keeps its native web tools, and direct OpenAI, now on
the Responses flavor too, keeps the native web tools that flavor provides.
"""
from types import SimpleNamespace

# Imported before any test here swaps anton's CoreSettings for a stand-in: the first import of
# anton.config.settings builds AntonSettings on whatever CoreSettings is then, and keeps it.
import anton.config.settings  # noqa: F401
import pytest
from pydantic import SecretStr

from cowork.common.settings.user_settings import Provider, UserSettings
from cowork.harnesses.anton_harness import harness
from cowork.services.mindshub_teams import ZdrState

# A local address, so a request that escapes the stubs below is refused at
# once rather than sent anywhere.
_BASE_URL = "http://127.0.0.1:9/v1"

_SETTINGS = {
    Provider.OPENAI_COMPATIBLE: dict(
        openai_compatible_api_key=SecretStr("sk-compat"),
        openai_base_url=_BASE_URL,
        planning_model="gpt-5.6-sol",
        coding_model="gpt-5.6-luna",
        router_model="gpt-5.6-luna",
    ),
    Provider.OPENAI: dict(openai_api_key=SecretStr("sk-openai")),
    Provider.MINDS_CLOUD: dict(
        minds_api_key=SecretStr("mdb-key"), minds_url="https://api.mindshub.ai"
    ),
}

_TOOL = {
    "name": "scratchpad",
    "description": "Run Python.",
    "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}},
}


def _settings(provider: Provider) -> UserSettings:
    return UserSettings(
        _env_file=None,
        planning_provider=provider,
        coding_provider=provider,
        router_provider=provider,
        episodic_memory=False,
        **_SETTINGS[provider],
    )


async def _session_config(
    monkeypatch, settings: UserSettings, *, changed_settings: UserSettings | None = None,
    zdr: ZdrState = ZdrState.OFF, handler_zdr: ZdrState | None = None,
):
    """One turn's ChatSessionConfig, built by the real harness. *zdr*: the stored key's
    read; *handler_zdr*: the handler's read passed to the harness."""
    from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
    from cowork.db.session import get_open_session
    from cowork.services.conversations import ConversationService

    async def _turn_zdr_state(_user):
        return zdr

    monkeypatch.setattr(harness, "_turn_zdr_state", _turn_zdr_state)

    monkeypatch.setattr(
        "cowork.common.settings.user_settings.get_user_settings", lambda: settings
    )
    if changed_settings is not None:
        build_client = harness.AntonHarness._build_llm_client

        def _build_after_settings_change(*args, **kwargs):
            monkeypatch.setattr(
                "cowork.common.settings.user_settings.get_user_settings",
                lambda: changed_settings,
            )
            return build_client(*args, **kwargs)

        monkeypatch.setattr(
            harness.AntonHarness, "_build_llm_client", staticmethod(_build_after_settings_change)
        )
    # Capture the config rather than a session: no scratchpad, no connectors.
    monkeypatch.setattr(harness, "build_chat_session", lambda config: config)
    monkeypatch.setattr("anton.core.datasources.data_vault.LocalDataVault", None)
    monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "false")
    with get_open_session() as db:
        conversation = ConversationService(
            ScopedSession(db, LOCAL_SCOPE)
        ).create_conversation(topic="web tools")
        config = (await harness.AntonHarness()._build_chat_session(conversation, zdr=handler_zdr)).session
    return config


@pytest.mark.asyncio
async def test_switched_planning_request_carries_no_hosted_web_search(
    monkeypatch, openai_compatible_api, anton_responses_ready
):
    from cowork.common.chat_session import build_chat_session

    openai_compatible_api("responses")
    anton_responses_ready()
    requests = []

    async def _completed():
        yield SimpleNamespace(
            type="response.completed",
            response=SimpleNamespace(usage=None, status="completed", model="gpt-5.6-sol"),
        )

    async def responses_create(_self, **kwargs):
        requests.append(kwargs)
        return _completed()

    async def chat_create(_self, **kwargs):
        raise AssertionError("the planning call went to chat completions")

    monkeypatch.setattr("openai.resources.responses.AsyncResponses.create", responses_create)
    monkeypatch.setattr(
        "openai.resources.chat.completions.AsyncCompletions.create", chat_create
    )

    config = await _session_config(monkeypatch, _settings(Provider.OPENAI_COMPATIBLE))
    session = build_chat_session(config)
    try:
        # The call every agent-loop step makes; the session adds its native
        # web tools to it.
        async for _event in session.plan_stream_with_recovery(
            system="You are Cowork.",
            tools=[_TOOL],
            messages_factory=lambda: [
                {"role": "user", "content": "Search the web for today's top headline."}
            ],
        ):
            pass
    finally:
        await session.close()

    (request,) = requests
    assert request["model"] == "gpt-5.6-sol"
    assert {"type": "web_search"} not in request["tools"]
    assert [tool.get("name") for tool in request["tools"]] == ["scratchpad"]
    assert (config.web_search_enabled, config.web_fetch_enabled) == (False, False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "api", "ready"),
    [
        # The switch at its default.
        (Provider.OPENAI_COMPATIBLE, None, True),
        # Asked for, but the installed anton's Responses path isn't ready, so
        # planning stays on chat completions and keeps its fallback web tools.
        (Provider.OPENAI_COMPATIBLE, "responses", False),
        # The switch names openai_compatible only.
        (Provider.OPENAI, "responses", True),
        (Provider.MINDS_CLOUD, "responses", True),
    ],
)
async def test_web_tools_keep_their_defaults_off_the_switched_path(
    monkeypatch, openai_compatible_api, anton_responses_ready, provider, api, ready
):
    openai_compatible_api(api)
    anton_responses_ready(ready)

    config = await _session_config(monkeypatch, _settings(provider))
    await config.llm_client.aclose()

    assert (config.web_search_enabled, config.web_fetch_enabled) == (True, True)


@pytest.mark.asyncio
async def test_zdr_turns_off_mindshubs_web_tools(monkeypatch, openai_compatible_api, anton_responses_ready):
    # Under ZDR MindsHub drops native web tools, so the session doesn't offer them.
    openai_compatible_api(None)
    anton_responses_ready()

    config = await _session_config(monkeypatch, _settings(Provider.MINDS_CLOUD), zdr=ZdrState.ON)
    await config.llm_client.aclose()

    assert (config.web_search_enabled, config.web_fetch_enabled) == (False, False)


@pytest.mark.asyncio
async def test_an_unreadable_zdr_keeps_mindshubs_web_tools(monkeypatch, openai_compatible_api, anton_responses_ready):
    # Only a known ZDR turns them off; a failed read doesn't cost a non-ZDR user web search.
    openai_compatible_api(None)
    anton_responses_ready()

    config = await _session_config(monkeypatch, _settings(Provider.MINDS_CLOUD), zdr=ZdrState.UNKNOWN)
    await config.llm_client.aclose()

    assert (config.web_search_enabled, config.web_fetch_enabled) == (True, True)


@pytest.mark.asyncio
@pytest.mark.parametrize("handler_zdr", [ZdrState.OFF, ZdrState.ON])
async def test_the_handlers_zdr_read_wins_over_the_stored_keys(
    monkeypatch, openai_compatible_api, anton_responses_ready, handler_zdr,
):
    # The stored key can't read the org (UNKNOWN); the handler's bearer read is what the turn uses.
    openai_compatible_api(None)
    anton_responses_ready()
    overlaid: list[ZdrState] = []
    overlay = harness._overlay_user_settings

    def _overlay(anton_settings, user, *, zdr=ZdrState.OFF):
        overlaid.append(zdr)
        return overlay(anton_settings, user, zdr=zdr)

    monkeypatch.setattr(harness, "_overlay_user_settings", _overlay)
    config = await _session_config(
        monkeypatch, _settings(Provider.MINDS_CLOUD), zdr=ZdrState.UNKNOWN, handler_zdr=handler_zdr,
    )
    await config.llm_client.aclose()

    assert overlaid == [handler_zdr]
    on = handler_zdr is ZdrState.ON
    assert (config.web_search_enabled, config.web_fetch_enabled) == (not on, not on)


async def _probe_session_config(
    monkeypatch, settings: UserSettings, *, changed_settings: UserSettings | None = None
):
    """Drive the real handler through client construction and its probe session."""
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.handlers import probe as handler_module
    from cowork.services.connectors import probe as probe_module

    # The handler reads its settings in a unit; anything after it would read
    # them through get_user_settings. Both answer from `current`.
    current = {"settings": settings}
    monkeypatch.setattr(handler_module, "_read_probe_settings", lambda _session: current["settings"])
    monkeypatch.setattr(
        "cowork.common.settings.user_settings.get_user_settings",
        lambda *a, **k: current["settings"],
    )
    configs = []

    def _capture(config):
        configs.append(config)
        raise RuntimeError("config captured")

    monkeypatch.setattr(probe_module, "build_chat_session", _capture)
    monkeypatch.setattr(
        handler_module.store, "get", lambda _id: {"values": {"password": "hunter2"}}
    )
    monkeypatch.setattr(
        handler_module.registry, "get_connector",
        lambda _id: SimpleNamespace(form=SimpleNamespace(
            form_id="probe-form", model_dump=lambda: {"form_id": "probe-form"}
        )),
    )
    handler = handler_module.ProbeHandler(scope=LOCAL_SCOPE)
    async for event in handler.run(
        submission_id="staged", connector_id="postgres", method=None,
        name="test connection", conversation_id=None,
    ):
        if changed_settings is not None and "Starting probe" in event:
            # The handler has built its client and yielded to the consumer.
            # A settings write can complete before CredentialProbe.run starts.
            current["settings"] = changed_settings
    (config,) = configs
    await config.llm_client.aclose()
    return config


@pytest.mark.asyncio
@pytest.mark.parametrize("known_on", [True, False])
async def test_a_probe_under_zdr_drops_the_scratchpads_web_search(
    monkeypatch, openai_compatible_api, anton_responses_ready, known_on
):
    import anton.core.settings as anton_settings

    from cowork.handlers import probe as handler_module

    class CoreSettings:
        # Stands in for an anton that has the switch.
        scratchpad_web_search = "on"

    async def zdr_known_on(_self, _settings):
        return known_on

    monkeypatch.setattr(anton_settings, "CoreSettings", CoreSettings)
    monkeypatch.setattr(handler_module.ProbeHandler, "_zdr_known_on", zdr_known_on)
    openai_compatible_api(None)
    anton_responses_ready()

    config = await _probe_session_config(monkeypatch, _settings(Provider.MINDS_CLOUD))

    assert (config.web_search_enabled, config.web_fetch_enabled) == (not known_on,) * 2
    if known_on:
        assert config.settings.scratchpad_web_search == "off"
    else:
        assert config.settings is None


@pytest.mark.asyncio
async def test_switched_probe_session_runs_without_web_tools(
    monkeypatch, openai_compatible_api, anton_responses_ready
):
    # A connector's credential probe runs a turn on the same planning role.
    openai_compatible_api("responses")
    anton_responses_ready()

    config = await _probe_session_config(monkeypatch, _settings(Provider.OPENAI_COMPATIBLE))

    assert (config.web_search_enabled, config.web_fetch_enabled) == (False, False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "api"),
    [(Provider.OPENAI_COMPATIBLE, None), (Provider.OPENAI, "responses")],
)
async def test_probe_session_keeps_web_tool_defaults_off_the_switched_path(
    monkeypatch, openai_compatible_api, anton_responses_ready, provider, api
):
    openai_compatible_api(api)
    anton_responses_ready()

    config = await _probe_session_config(monkeypatch, _settings(provider))

    assert (config.web_search_enabled, config.web_fetch_enabled) == (True, True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "before,after",
    [
        (Provider.OPENAI, Provider.OPENAI_COMPATIBLE),
        (Provider.OPENAI_COMPATIBLE, Provider.OPENAI),
    ],
)
async def test_harness_uses_one_settings_snapshot_for_client_and_web_policy(
    monkeypatch, openai_compatible_api, anton_responses_ready, before, after
):
    openai_compatible_api("responses")
    anton_responses_ready()
    config = await _session_config(
        monkeypatch, _settings(before), changed_settings=_settings(after)
    )
    try:
        switched = before is Provider.OPENAI_COMPATIBLE
        provider = config.llm_client.planning_provider
        # Direct OpenAI and switched openai_compatible both run on anton's
        # Responses flavor, so the endpoint tells the two snapshots apart.
        assert provider.native_web_tools() == {"web_search", "web_fetch"}
        assert (provider._base_url == _BASE_URL) is switched
        assert (config.web_search_enabled, config.web_fetch_enabled) == (not switched,) * 2
    finally:
        await config.llm_client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "before,after",
    [
        (Provider.OPENAI_COMPATIBLE, Provider.OPENAI),
        (Provider.OPENAI, Provider.OPENAI_COMPATIBLE),
    ],
)
async def test_probe_keeps_its_clients_web_policy_after_settings_change(
    monkeypatch, openai_compatible_api, anton_responses_ready, before, after
):
    openai_compatible_api("responses")
    anton_responses_ready()
    config = await _probe_session_config(
        monkeypatch, _settings(before), changed_settings=_settings(after)
    )
    switched = before is Provider.OPENAI_COMPATIBLE
    provider = config.llm_client.planning_provider
    # Both providers run on anton's Responses flavor; the endpoint tells them apart.
    assert provider.native_web_tools() == {"web_search", "web_fetch"}
    assert (provider._base_url == _BASE_URL) is switched
    assert (config.web_search_enabled, config.web_fetch_enabled) == (not switched,) * 2
