"""Cowork without MindsHub (ENG-6076): a person's own model keys (Anthropic,
OpenAI, an OpenAI-compatible endpoint such as a local Ollama) and an optional
web search provider of their own.

With neither MindsHub nor a provider of their own, a turn runs exactly as it
did before the fast search existed: the LLM gate's call is the same, no
MindsHub endpoint (search, decisions) or site icon is asked anything, and no
new event or saved row appears. With a provider of their own, anton's fallback
``web_search`` tool runs on it; the settings say so without ever returning the key.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from pydantic import SecretStr

from cowork.common.settings.user_settings import Provider, WebSearchProvider
from cowork.handlers import fast_search, jev_route
from cowork.handlers import response_routing as routing
from cowork.handlers.responses import ResponsesHandler
from cowork.handlers.response_routing import (
    DIRECT_CONTEXT,
    RouterBinding,
    _DELEGATE_TOOL,
    _DIRECT_MAX_TOKENS,
    _SYSTEM_PROMPT,
    _text_history,
    with_deployment_identity,
)


def _settings(provider: Provider, **extra):
    """Stored settings of a person on their own keys, with no MindsHub key."""
    values = dict(
        resolved_planning_provider=provider, resolved_router_provider=provider, resolved_coding_provider=provider,
        planning_provider=provider, decision_model_api_key=None, decision_model_url="", decision_model="",
        jev_decisions_enabled=True, minds_url="", minds_api_key=None, resolved_gate_model="gate-model",
        web_search_provider=None, web_search_api_key=None, web_search_base_url="",
        first_take_enabled=False,
    )
    values.update(extra)
    if "resolved_web_search_provider" not in extra:
        stored = values["web_search_provider"]
        values["resolved_web_search_provider"] = stored if stored is not None else (
            WebSearchProvider.MINDSHUB if provider is Provider.MINDS_CLOUD else WebSearchProvider.NONE
        )
    return SimpleNamespace(**values)


@pytest.fixture
def no_mindshub_calls(monkeypatch):
    """Fails the test on any MindsHub search, decision, site icon or HTTP request."""
    def refuse(what):
        async def call(*_args, **_kwargs):
            raise AssertionError(f"a turn without MindsHub asked {what}")
        return call

    from cowork.services import favicons

    monkeypatch.setattr(fast_search, "search", refuse("/v1/search"))
    monkeypatch.setattr(jev_route, "_post_decision", refuse("/v1/decisions"))
    monkeypatch.setattr(favicons, "icons_into", refuse("for site icons"))
    monkeypatch.setattr(favicons, "warm", lambda *a, **k: (_ for _ in ()).throw(AssertionError("icons")))
    monkeypatch.setattr(httpx.AsyncClient, "send", refuse("an HTTP host"))


class _GateProvider:
    """The LLM gate's model on the person's own keys: answers directly."""

    def __init__(self):
        self.calls = []

    def stream(self, **kwargs):
        from anton.core.llm.provider import StreamComplete, StreamTextDelta

        self.calls.append(kwargs)

        async def events():
            yield StreamTextDelta(text="The Wright brothers, in 1903.")
            yield StreamComplete(response=SimpleNamespace(
                content="", tool_calls=[], stop_reason="end_turn", model=None,
            ))

        return events()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", [Provider.ANTHROPIC, Provider.OPENAI, Provider.OPENAI_COMPATIBLE])
async def test_a_turn_on_own_keys_routes_as_before_and_asks_mindshub_nothing(
    monkeypatch, no_mindshub_calls, provider,
):
    import cowork.handlers.responses as responses

    settings = _settings(provider, openai_base_url="http://localhost:11434/v1")
    monkeypatch.setattr(responses, "get_user_settings", lambda *_a, **_k: settings)
    monkeypatch.setattr(jev_route, "get_user_settings", lambda *_a, **_k: settings, raising=False)
    gate = _GateProvider()
    binding = RouterBinding(provider=gate, model="gate-model", label=provider.value)
    monkeypatch.setattr(responses, "_settings_binding", lambda: binding)
    note_reads = []

    async def note(**_kwargs):
        note_reads.append(True)

    handler = ResponsesHandler()
    handler.harness_name = "anton"
    monkeypatch.setattr(handler, "_jev_context_note", note)
    history_text = "when was the airplane invented"

    started = asyncio.get_running_loop().time()
    decision, turn_llm = await handler._route_request(
        conversation_id=None, gate_rows=[], harness_input=[{"type": "text", "text": history_text}],
        has_attachments=False, project_path="/projects/p", attached_files=("deck.pdf",),
    )

    # The LLM gate decided and answered, as it always has on own keys.
    assert (decision.route, decision.reason) == (DIRECT_CONTEXT, "router_direct_response")
    assert turn_llm is None
    # Its one call is exactly today's: same prompt, messages, tool and limit.
    (call,) = gate.calls
    assert call == {
        "model": "gate-model",
        "system": routing.with_reply_language(with_deployment_identity(_SYSTEM_PROMPT), None),
        "messages": _text_history([{"role": "user", "content": history_text}]),
        "tools": [_DELEGATE_TOOL],
        "max_tokens": _DIRECT_MAX_TOKENS,
    }
    # Nothing of the fast search ran: no search, no context note, no files rule.
    assert handler.pending_search is None and handler._search_target is None
    assert note_reads == [] and handler._jev_note_task is None and handler._files_fallback is False
    assert asyncio.get_running_loop().time() - started < 1


@pytest.mark.asyncio
async def test_a_direct_answer_on_own_keys_streams_and_saves_what_it_did_before(monkeypatch, no_mindshub_calls):
    """The LLM gate's answer: the same frames and saved rows as before, no
    sources event, no search step, no saved search."""
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.db.units import run_db
    from cowork.models.message_event import MessageEvent
    from cowork.services.conversations import ConversationService
    from cowork.services.projects import GENERAL_PROJECT_ID
    from cowork.streaming.registry import RunIdentity, TurnLifecycle

    def seed(session):
        return ConversationService(session).create_conversation("t", project_id=GENERAL_PROJECT_ID).id

    conversation_id = await run_db(seed, scope=LOCAL_SCOPE)
    frames: list[str] = []

    class Buffer:
        is_closed = False

        async def append(self, _kind, data):
            frames.append(data["sse"])

        async def close(self, _status):
            self.is_closed = True

    route = routing.RouteDecision(
        route=DIRECT_CONTEXT, reason="router_direct_response", provider="anthropic", model="gate-model",
        text="The Wright brothers, in 1903.",
    )
    handler = ResponsesHandler()
    handler.harness_name = "anton"
    await handler._produce_direct(
        lifecycle=TurnLifecycle(identity=RunIdentity(correlation_id="direct-x")), conv_id=conversation_id,
        original_content="when was the airplane invented", question="when was the airplane invented",
        route=route, buffer=Buffer(), request_id="direct-x",
    )

    assert [f.split("\n", 1)[0].removeprefix("event: ") for f in frames] == [
        "response.created", "response.output_text.delta", "response.memory_read", "response.figure_sources",
        "response.completed",
    ]

    def read(session):
        rows = ConversationService(session).get_ordered_messages(conversation_id, include_pending=True)
        answer = rows[-1]
        events = session.exec(session.select(MessageEvent).where(MessageEvent.message_id == answer.id)).all()
        return [(m.role, m.content) for m in rows], [e.event_data["type"] for e in events]

    rows, events = await run_db(read, scope=LOCAL_SCOPE)
    assert rows == [("user", "when was the airplane invented"), ("assistant", "The Wright brothers, in 1903.")]
    assert events == [
        "response.output_text.delta", "response.memory_read", "response.figure_sources", "response.completed",
    ]


def test_an_agent_turn_on_own_keys_with_no_search_provider_gets_no_sources(monkeypatch):
    """Even for an app that shows sources: the agent's own native search on
    own keys adds no new event while no search of Cowork's is offered."""
    import cowork.handlers.responses as responses

    monkeypatch.setattr(responses, "get_user_settings", lambda *_a, **_k: _settings(Provider.ANTHROPIC))
    handler = ResponsesHandler()
    handler._shows_sources = True

    assert handler._formatter_sources(None) == {}


def test_an_agent_turn_with_its_own_search_provider_gets_sources(monkeypatch):
    import cowork.handlers.responses as responses

    monkeypatch.setattr(responses, "get_user_settings", lambda *_a, **_k: _settings(
        Provider.OPENAI_COMPATIBLE, web_search_provider=WebSearchProvider.EXA, web_search_api_key=SecretStr("k"),
    ))
    handler = ResponsesHandler()
    handler._shows_sources = True

    assert "web_sources" in handler._formatter_sources(None)


# ── the provider reaches anton's fallback web_search tool ─────────────────


def _anton_search_fields(settings) -> dict:
    return {f: getattr(settings, f, None) for f in ("external_search_provider", "exa_api_key", "brave_api_key")}


@pytest.mark.parametrize(
    "user",
    [
        _settings(Provider.ANTHROPIC),
        # A provider without its key is no provider.
        _settings(Provider.ANTHROPIC, web_search_provider=WebSearchProvider.EXA),
    ],
)
def test_with_no_search_provider_antons_settings_are_left_as_they_were(user):
    from anton.config.settings import AntonSettings

    from cowork.harnesses.anton_harness.harness import _apply_web_search_provider

    anton = AntonSettings()
    before = _anton_search_fields(anton)

    _apply_web_search_provider(anton, user)

    assert _anton_search_fields(anton) == before


def _newer_anton():
    """AntonSettings as an anton that takes ``exa_base_url`` has them (anton#1041)."""
    from anton.config.settings import AntonSettings

    if "exa_base_url" in AntonSettings.model_fields:
        return AntonSettings()

    class NewerAntonSettings(AntonSettings):
        exa_base_url: str | None = None

    return NewerAntonSettings()


def _exa_user(base_url=""):
    return _settings(
        Provider.OPENAI_COMPATIBLE, web_search_provider=WebSearchProvider.EXA,
        web_search_api_key=SecretStr("exa-key"), web_search_base_url=base_url,
    )


def test_exa_on_its_own_key_reaches_anton():
    from anton.config.settings import AntonSettings

    from cowork.harnesses.anton_harness.harness import _apply_web_search_provider

    anton = AntonSettings()
    _apply_web_search_provider(anton, _exa_user())

    assert (anton.external_search_provider, anton.exa_api_key) == ("exa", "exa-key")


def test_an_endpoint_reaches_an_anton_that_takes_one():
    from cowork.harnesses.anton_harness.harness import _apply_web_search_provider

    anton = _newer_anton()
    _apply_web_search_provider(anton, _exa_user("http://localhost:8080"))

    # A desktop's own machine may name any address.
    assert (anton.external_search_provider, anton.exa_base_url) == ("exa", "http://localhost:8080")


def test_an_endpoint_an_anton_cant_take_keeps_the_key_from_going_anywhere():
    """An anton older than exa_base_url (before 2.26.12.30.1rc2): the key
    is not silently sent to Exa's own endpoint instead."""
    from pydantic import BaseModel

    from cowork.harnesses.anton_harness.harness import _apply_web_search_provider

    class OlderAntonSettings(BaseModel):
        external_search_provider: str | None = None
        exa_api_key: str | None = None
        brave_api_key: str | None = None

    anton = OlderAntonSettings()

    _apply_web_search_provider(anton, _exa_user("https://search.example"))

    assert _anton_search_fields(anton) == {"external_search_provider": None, "exa_api_key": None, "brave_api_key": None}


def test_the_pinned_anton_takes_the_endpoint_so_saving_one_is_allowed():
    from anton.config.settings import AntonSettings

    from cowork.api.v1.endpoints.settings import _reject_unusable_web_search_url

    assert {"external_search_provider", "exa_api_key", "exa_base_url", "brave_api_key"} <= set(AntonSettings.model_fields)
    assert AntonSettings.model_config.get("env_prefix") == "ANTON_"
    _reject_unusable_web_search_url(updates={"web_search_provider": "exa", "web_search_base_url": "https://search.example"})


@pytest.mark.parametrize(
    ("user", "expected"),
    [
        (_exa_user("https://search.example"),
         {"external_search_provider": "exa", "exa_api_key": "exa-key", "exa_base_url": "https://search.example"}),
        (_settings(Provider.OPENAI_COMPATIBLE, web_search_provider=WebSearchProvider.BRAVE, web_search_api_key=SecretStr("b")),
         {"external_search_provider": "brave", "brave_api_key": "b"}),
    ],
)
def test_an_in_process_turns_anton_settings_carry_the_provider(user, expected):
    """The fields anton reads as ANTON_EXTERNAL_SEARCH_PROVIDER, ANTON_EXA_API_KEY,
    ANTON_EXA_BASE_URL and ANTON_BRAVE_API_KEY, set by the turn's credential overlay."""
    from anton.config.settings import AntonSettings

    from cowork.harnesses.anton_harness.harness import _apply_user_credentials

    anton = AntonSettings()
    _apply_user_credentials(anton, user)

    assert {field: getattr(anton, field) for field in expected} == expected


@pytest.mark.parametrize("url", ["https://search.example", "http://localhost:8080"])
def test_on_a_hosted_server_an_endpoint_never_reaches_anton(monkeypatch, url):
    """anton's client isn't pinned to a vetted address, so on a server with
    organization tenancy the turn runs without the provider rather than hand
    anton the endpoint (or send the key to Exa's own instead)."""
    from cowork.harnesses.anton_harness import harness
    from cowork.handlers import jev_route as route_module

    monkeypatch.setattr(route_module, "_hosted", lambda: True)
    anton = _newer_anton()
    before = _anton_search_fields(anton)

    harness._apply_web_search_provider(anton, _exa_user(url))

    assert _anton_search_fields(anton) == before


def test_on_a_hosted_server_a_provider_without_an_endpoint_still_reaches_anton(monkeypatch):
    from cowork.harnesses.anton_harness import harness
    from cowork.handlers import jev_route as route_module

    monkeypatch.setattr(route_module, "_hosted", lambda: True)
    anton = _newer_anton()

    harness._apply_web_search_provider(anton, _exa_user(""))

    assert (anton.external_search_provider, anton.exa_api_key) == ("exa", "exa-key")


def test_brave_on_its_own_key_reaches_anton():
    from anton.config.settings import AntonSettings

    from cowork.harnesses.anton_harness.harness import _apply_web_search_provider

    anton = AntonSettings()
    _apply_web_search_provider(anton, _settings(
        Provider.OPENAI_COMPATIBLE, web_search_provider=WebSearchProvider.BRAVE, web_search_api_key=SecretStr("b"),
    ))

    assert (anton.external_search_provider, anton.brave_api_key) == ("brave", "b")


# ── the settings: shape, the key never returned, the URL checked ──────────


@pytest.mark.asyncio
async def test_the_settings_list_the_provider_and_never_return_the_key():
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.db.units import run_db
    from cowork.services.settings import SettingService

    def save_and_list(session):
        from cowork.db.scoped import unsafe_unscoped_session

        service = SettingService(unsafe_unscoped_session(session), session.scope)
        service.upsert_setting("web_search_provider", "exa")
        service.upsert_setting("web_search_base_url", "https://api.exa.ai")
        service.upsert_setting("web_search_api_key", "exa-secret-key")
        return {s.key: s for s in service.list_settings() if s.key.startswith("web_search_")}

    listed = await run_db(save_and_list, scope=LOCAL_SCOPE)

    assert listed["web_search_provider"].value == "exa"
    assert listed["web_search_provider"].options == ["mindshub", "none", "exa", "brave"]
    assert listed["web_search_base_url"].value == "https://api.exa.ai"
    key = listed["web_search_api_key"]
    assert (key.is_sensitive, key.is_set, key.value) == (True, True, None)
    assert "exa-secret-key" not in json.dumps([s.model_dump(mode="json") for s in listed.values()])


@pytest.mark.parametrize("url", ["api.exa.ai", "ftp://x.example", "https://user:pw@x.example"])
def test_a_search_endpoint_that_isnt_a_web_address_is_refused(monkeypatch, url):
    from fastapi import HTTPException

    from cowork.api.v1.endpoints.settings import _reject_unusable_web_search_url
    from cowork.common.settings import user_settings

    monkeypatch.setattr(user_settings, "search_base_url_supported", lambda: True)

    with pytest.raises(HTTPException) as refused:
        _reject_unusable_web_search_url(updates={"web_search_base_url": url})
    assert refused.value.status_code == 400
    _reject_unusable_web_search_url(updates={"web_search_base_url": ""})
    _reject_unusable_web_search_url(updates={"web_search_base_url": "https://api.exa.ai"})


def _serve_own(monkeypatch, handler):
    seen = []

    def record(request):
        seen.append(request)
        return handler(request)

    monkeypatch.setattr(fast_search, "_own_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(record)))
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "status", "body", "ok", "error"),
    [
        ("exa", 200, {"results": [{"url": "https://a.example"}]}, True, None),
        ("brave", 200, {"web": {"results": []}}, True, None),
        ("exa", 401, {"error": "bad key exa-secret-key"}, False, "The search provider refused the API key."),
        ("brave", 429, {}, False, "The search provider is rate limiting this key; try again in a moment."),
        ("exa", 200, {"nope": 1}, False, "The search provider's answer wasn't search results."),
    ],
)
async def test_checking_the_search_provider_says_ok_or_why_and_never_echoes_the_key(
    monkeypatch, provider, status, body, ok, error,
):
    seen = _serve_own(monkeypatch, lambda request: httpx.Response(status, json=body))

    answer = await fast_search.probe(fast_search.SearchTarget(
        base_url="https://search.example" if provider == "exa" else "", api_key="exa-secret-key", kind=provider,
    ))

    assert (answer["ok"], answer["error"]) == (ok, error)
    assert "exa-secret-key" not in json.dumps(answer)
    (request,) = seen
    if provider == "exa":
        assert str(request.url) == "https://search.example/search"
        assert request.headers["x-api-key"] == "exa-secret-key"
    else:
        assert request.url.host == "api.search.brave.com"
        assert request.headers["x-subscription-token"] == "exa-secret-key"


@pytest.mark.asyncio
async def test_a_search_provider_that_cant_be_reached_is_named_without_its_error_text(monkeypatch):
    def broken(request):
        raise httpx.ConnectError("connect to exa-secret-key@host failed", request=request)

    _serve_own(monkeypatch, broken)

    answer = await fast_search.probe(fast_search.SearchTarget(base_url="", api_key="exa-secret-key", kind="exa"))

    assert answer["ok"] is False and "exa-secret-key" not in json.dumps(answer)


@pytest.mark.asyncio
async def test_the_stored_key_only_goes_to_the_stored_endpoint(monkeypatch):
    from fastapi import HTTPException

    from cowork.api.v1.endpoints import settings as endpoint

    stored = _settings(
        Provider.ANTHROPIC, web_search_provider=WebSearchProvider.EXA, web_search_api_key=SecretStr("stored-key"),
        web_search_base_url="https://search.example",
    )

    async def run_db(fn, scope):
        return stored

    sent = []

    async def check(target):
        sent.append({"provider": target.kind, "base_url": target.base_url, "api_key": target.api_key})
        return {"ok": True, "error": None, "ms": 1}

    from cowork.common.settings import user_settings

    monkeypatch.setattr(user_settings, "search_base_url_supported", lambda: True)
    monkeypatch.setattr(endpoint, "run_db", run_db)
    monkeypatch.setattr(endpoint, "_require_org_admin_for", lambda *a: None)
    monkeypatch.setattr(fast_search, "probe", check)

    # The stored key, to the stored endpoint.
    assert (await endpoint.check_web_search_provider(
        endpoint._TestWebSearchBody(api_key="***"), scope=None, principal=None,
    ))["ok"] is True
    assert sent == [{"provider": "exa", "base_url": "https://search.example", "api_key": "stored-key"}]
    # Another endpoint needs its own key.
    with pytest.raises(HTTPException) as refused:
        await endpoint.check_web_search_provider(
            endpoint._TestWebSearchBody(base_url="https://elsewhere.example", api_key="***"), scope=None, principal=None,
        )
    assert refused.value.status_code == 400 and len(sent) == 1



def test_an_endpoint_is_refused_until_the_installed_anton_takes_one(monkeypatch):
    from fastapi import HTTPException

    from cowork.api.v1.endpoints.settings import _reject_unusable_web_search_url
    from cowork.common.settings import user_settings

    monkeypatch.setattr(user_settings, "search_base_url_supported", lambda: False)

    with pytest.raises(HTTPException) as refused:
        _reject_unusable_web_search_url(updates={"web_search_base_url": "https://search.example"})
    assert refused.value.status_code == 400 and "newer agent" in refused.value.detail
    # Blank still saves: the provider's own endpoint.
    _reject_unusable_web_search_url(updates={"web_search_base_url": "", "web_search_provider": "exa"})


@pytest.mark.asyncio
async def test_the_check_refuses_an_endpoint_the_installed_anton_cant_take(monkeypatch):
    from fastapi import HTTPException

    from cowork.api.v1.endpoints import settings as endpoint
    from cowork.common.settings import user_settings

    async def run_db(fn, scope):
        return _settings(Provider.ANTHROPIC)

    monkeypatch.setattr(user_settings, "search_base_url_supported", lambda: False)
    monkeypatch.setattr(endpoint, "run_db", run_db)
    monkeypatch.setattr(endpoint, "_require_org_admin_for", lambda *a: None)

    with pytest.raises(HTTPException) as refused:
        await endpoint.check_web_search_provider(
            endpoint._TestWebSearchBody(provider="exa", base_url="https://search.example", api_key="k"),
            scope=None, principal=None,
        )
    assert refused.value.status_code == 400


# ── hosted: the setting is offered, the server searches through vetted egress ──


@pytest.mark.asyncio
async def test_on_a_hosted_server_the_web_search_settings_are_listed_and_saved(monkeypatch):
    from cowork.api.v1.endpoints.settings import _reject_unusable_web_search_url
    from cowork.db.scoped import LOCAL_SCOPE, unsafe_unscoped_session
    from cowork.db.units import run_db
    from cowork.services.settings import SettingService

    monkeypatch.setenv("COWORK_TURN_BACKEND", "remote")
    _reject_unusable_web_search_url(updates={"web_search_provider": "exa", "web_search_base_url": "https://api.exa.ai"})

    def listed(session):
        service = SettingService(unsafe_unscoped_session(session), session.scope)
        return {s.key: s.model_dump() for s in service.list_settings() if s.key.startswith("web_search_")}

    listed_settings = await run_db(listed, scope=LOCAL_SCOPE)
    assert set(listed_settings) == {"web_search_provider", "web_search_base_url", "web_search_api_key"}
    assert all("available" not in setting for setting in listed_settings.values())


@pytest.mark.asyncio
async def test_on_a_hosted_server_the_own_provider_search_goes_out_through_vetted_egress(monkeypatch):
    from cowork.handlers import jev_route as route_module
    from cowork.services.connectors.egress import PublicAddressTransport

    monkeypatch.setattr(route_module, "_hosted", lambda: True)
    monkeypatch.setattr(fast_search, "_own_client_for", None)

    client = fast_search._own_client()

    assert isinstance(client._transport, PublicAddressTransport)


@pytest.mark.parametrize(("provider", "shown"), [(None, False), (WebSearchProvider.NONE, False), (WebSearchProvider.EXA, True)])
def test_a_remote_turn_on_own_keys_shows_agent_sources_only_with_a_provider(monkeypatch, provider, shown):
    """A cloud pod on the organization's own Anthropic key: with no provider
    (unset reads as none off MindsHub) its native search adds no new event."""
    import cowork.handlers.responses as responses

    monkeypatch.setenv("COWORK_TURN_BACKEND", "remote")
    monkeypatch.setattr(responses, "get_user_settings", lambda *_a, **_k: _settings(
        Provider.ANTHROPIC, web_search_provider=provider, web_search_api_key=SecretStr("k"),
    ))
    handler = ResponsesHandler()
    handler._shows_sources = True

    assert ("web_sources" in handler._formatter_sources(None)) is shown


def test_a_remote_turn_on_mindshub_gets_agent_sources(monkeypatch):
    import cowork.handlers.responses as responses

    monkeypatch.setenv("COWORK_TURN_BACKEND", "remote")
    monkeypatch.setattr(responses, "get_user_settings", lambda *_a, **_k: _settings(Provider.MINDS_CLOUD))
    handler = ResponsesHandler()
    handler._shows_sources = True

    assert "web_sources" in handler._formatter_sources(None)


# ── a changed provider or endpoint never takes the stored key along ───────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("writes", "kept"),
    [
        ({"web_search_base_url": "https://other.example"}, False),
        ({"web_search_provider": "brave"}, False),
        ({"web_search_provider": "brave", "web_search_api_key": "***"}, False),
        ({"web_search_provider": "brave", "web_search_api_key": "new-key"}, True),
        # The same values: nothing changes.
        ({"web_search_provider": "exa", "web_search_base_url": "https://api.exa.ai"}, True),
    ],
)
async def test_changing_the_provider_or_endpoint_without_a_key_clears_the_stored_key(monkeypatch, writes, kept):
    from cowork.common.settings import user_settings
    from cowork.db.scoped import LOCAL_SCOPE, unsafe_unscoped_session
    from cowork.db.units import run_db
    from cowork.services.settings import SettingService

    monkeypatch.setattr(user_settings, "search_base_url_supported", lambda: True)

    def save(session):
        service = SettingService(unsafe_unscoped_session(session), session.scope)
        service.save_all({
            "web_search_provider": "exa", "web_search_base_url": "https://api.exa.ai",
            "web_search_api_key": "stored-key",
        })
        service.save_all(writes)
        return service.load().web_search_api_key

    key = await run_db(save, scope=LOCAL_SCOPE)

    assert (key is not None) is kept


@pytest.mark.asyncio
async def test_a_single_setting_write_clears_the_key_the_same_way():
    from cowork.db.scoped import LOCAL_SCOPE, unsafe_unscoped_session
    from cowork.db.units import run_db
    from cowork.services.settings import SettingService

    def save(session):
        service = SettingService(unsafe_unscoped_session(session), session.scope)
        service.save_all({"web_search_provider": "exa", "web_search_api_key": "stored-key"})
        service.upsert_setting("web_search_provider", "brave")
        return service.load().web_search_api_key

    assert await run_db(save, scope=LOCAL_SCOPE) is None


# ── turned-off connections without a decision model: as before ────────────


@pytest.mark.asyncio
async def test_without_a_decision_model_turned_off_connections_send_the_turn_to_the_agent(
    monkeypatch, no_mindshub_calls,
):
    import cowork.handlers.responses as responses

    settings = _settings(Provider.ANTHROPIC)
    monkeypatch.setattr(responses, "get_user_settings", lambda *_a, **_k: settings)
    gate = _GateProvider()
    monkeypatch.setattr(responses, "_settings_binding", lambda: RouterBinding(provider=gate, model="m", label="x"))
    handler = ResponsesHandler()
    handler.harness_name = "anton"

    decision, _ = await handler._route_request(
        conversation_id=None, gate_rows=[], harness_input=[{"type": "text", "text": "hi"}],
        has_attachments=False, has_disabled_connections=True,
    )

    assert decision.reason == "connection_context_present"
    assert gate.calls == []


@pytest.mark.asyncio
async def test_with_jev_turned_off_connections_are_jevs_to_weigh(monkeypatch):
    import cowork.handlers.responses as responses

    seen = {}

    async def fake_decide_route(**kwargs):
        seen.update(kwargs)
        return routing.RouteDecision(route=DIRECT_CONTEXT, reason="jev_direct", provider="jev")

    async def jev_decides():
        return True

    async def no_binding():
        return None, None

    async def turn_gate(_turn_llm):
        async def ask(_messages):
            raise AssertionError("not reached: decide_route is faked")
        return ask, None

    handler = ResponsesHandler()
    handler.harness_name = "anton"
    handler._turn_gate = turn_gate
    monkeypatch.setattr(handler, "_decision_model_may_decide", jev_decides)
    monkeypatch.setattr(handler, "_router_binding", no_binding)
    monkeypatch.setattr(responses, "decide_route", fake_decide_route)

    decision, _ = await handler._route_request(
        conversation_id=None, gate_rows=[], harness_input=[{"type": "text", "text": "hi"}],
        has_attachments=False, has_disabled_connections=True,
    )

    assert decision.reason == "jev_direct"
    assert seen["has_disabled_connections"] is True  # applied by decide_route only without Jev


@pytest.mark.asyncio
async def test_decide_route_applies_the_connections_rule_only_without_jev():
    async def jev(_messages):
        return jev_route.JevRoute(direct=True, p_direct=0.9, needs_search=False)

    history = [{"role": "user", "content": "hi"}]
    with_jev = await routing.decide_route(
        history=history, has_non_text_input=False, has_attachments=False, has_disabled_connections=True, jev=jev,
    )
    without = await routing.decide_route(
        history=history, has_non_text_input=False, has_attachments=False, has_disabled_connections=True,
    )

    assert with_jev.reason == "jev_direct"
    assert without.reason == "connection_context_present"



# ── "none" on MindsHub: no early search, nothing new ──────────────────────


def _mindshub_settings(provider):
    return _settings(Provider.MINDS_CLOUD, web_search_provider=provider)


def test_none_on_mindshub_sets_no_search_target_and_shows_no_sources(monkeypatch):
    import cowork.handlers.responses as responses

    settings = _mindshub_settings(WebSearchProvider.NONE)
    monkeypatch.setattr(responses, "get_user_settings", lambda *_a, **_k: settings)
    monkeypatch.setattr(responses, "inference_api_key_str", lambda *_a: "stored-key")
    handler = ResponsesHandler()
    handler._shows_sources = True

    ask = handler._jev_gate(None, settings)

    assert callable(ask)  # Jev still routes the turn
    assert handler._search_target is None  # but no early search runs
    handler._start_search(speculative=False)
    assert handler.pending_search is None
    assert handler._formatter_sources(None) == {}


@pytest.mark.parametrize(
    ("provider", "kind"), [(None, "mindshub"), (WebSearchProvider.MINDSHUB, "mindshub"), (WebSearchProvider.EXA, "exa")],
)
def test_the_early_search_runs_where_the_setting_says(monkeypatch, provider, kind):
    import cowork.handlers.responses as responses

    settings = _settings(
        Provider.MINDS_CLOUD, web_search_provider=provider, web_search_api_key=SecretStr("exa-key"),
        web_search_base_url="https://search.example",
    )
    monkeypatch.setattr(responses, "inference_api_key_str", lambda *_a: "stored-key")
    handler = ResponsesHandler()

    handler._jev_gate(None, settings)

    assert handler._search_target.kind == kind
    if kind == "exa":
        assert (handler._search_target.base_url, handler._search_target.api_key) == ("https://search.example", "exa-key")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "body"),
    [
        ("exa", {"results": [{"url": "https://a.example/x", "title": "## A title",
                              "highlights": ["**Bold** fact.", "Second."], "text": "Page text.",
                              "publishedDate": "2026-12-01"}]}),
        ("brave", {"web": {"results": [{"url": "https://a.example/x", "title": "## A title",
                                        "description": "**Bold** fact. Second.", "page_age": "2026-12-01"}]}}),
    ],
)
async def test_an_own_provider_search_reads_its_results_like_mindshubs(monkeypatch, kind, body):
    seen = _serve_own(monkeypatch, lambda request: httpx.Response(200, json=body))

    found = await fast_search.search(
        fast_search.SearchTarget(base_url="", api_key="k", kind=kind), query="q", mode="fresh", timeout_seconds=1.5,
    )

    (result,) = found.results
    assert (result.url, result.published_date) == ("https://a.example/x", "2026-12-01")
    event = fast_search.sources_event(found, route="direct")
    assert event["sources"][0]["title"] == "A title"
    assert event["sources"][0]["quote"] == "Bold fact. Second."
    (request,) = seen
    if kind == "exa":
        assert json.loads(request.content)["type"] == "auto"  # a current question reads live pages
    else:
        assert request.url.params["freshness"] == "pd"


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_key", ["minds-key", ""])
async def test_checking_mindshub_search_needs_no_key_of_its_own(monkeypatch, stored_key):
    from fastapi import HTTPException

    from cowork.api.v1.endpoints import settings as endpoint
    import cowork.common.settings.user_settings as user_settings_module

    async def run_db(fn, scope):
        return _settings(Provider.MINDS_CLOUD, minds_url="https://api.mindshub.ai")

    probed = []

    async def probe(target):
        probed.append(target)
        return {"ok": True, "error": None, "ms": 1}

    monkeypatch.setattr(endpoint, "run_db", run_db)
    monkeypatch.setattr(endpoint, "_require_org_admin_for", lambda *a: None)
    monkeypatch.setattr(user_settings_module, "inference_api_key_str", lambda *_a: stored_key)
    monkeypatch.setattr(fast_search, "probe", probe)
    scope = SimpleNamespace(org_mode=False, org_id=None, user_id=None)

    if stored_key:
        answer = await endpoint.check_web_search_provider(endpoint._TestWebSearchBody(provider="mindshub"), scope=scope, principal=None)
        assert answer["ok"] is True
        (target,) = probed
        assert (target.kind, target.api_key, target.base_url) == ("mindshub", "minds-key", "https://api.mindshub.ai/v1")
    else:
        with pytest.raises(HTTPException) as refused:
            await endpoint.check_web_search_provider(endpoint._TestWebSearchBody(provider="mindshub"), scope=scope, principal=None)
        assert refused.value.status_code == 400



@pytest.mark.asyncio
async def test_the_connections_for_the_note_are_read_once_a_minute(monkeypatch):
    import cowork.handlers.responses as responses

    reads = []

    async def listed(scope, *, client=None):
        reads.append(client)
        return [{"engine": "hubspot", "name": "hubspot"}]

    monkeypatch.setattr(responses, "listed_connections", listed)
    monkeypatch.setattr(responses, "_connections_cache", {})
    handler = ResponsesHandler()

    assert await handler._turn_connections() == await handler._turn_connections()
    assert len(reads) == 1


@pytest.mark.asyncio
async def test_a_note_that_times_out_falls_back_to_whether_the_project_holds_files(monkeypatch, tmp_path):
    import cowork.handlers.responses as responses

    monkeypatch.setattr(responses, "_CONTEXT_NOTE_SECONDS", 0.01)
    handler = ResponsesHandler()

    async def slow():
        await asyncio.sleep(5)

    for holds, expected in ((False, False), (True, True)):
        if holds:
            (tmp_path / "notes.md").write_text("x")
        handler._note_inputs = (str(tmp_path), ())
        handler._note_started = asyncio.get_running_loop().time() and __import__("time").monotonic()
        handler._jev_note_task = asyncio.create_task(slow())
        assert await handler._jev_note() == ""
        assert handler._files_fallback is expected
