import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from cowork.handlers.response_routing import (
    DELEGATED_AGENTIC,
    DIRECT_CONTEXT,
    RouteDecision,
    RouterBinding,
    decide_route,
)
from cowork.handlers.responses import ResponsesHandler
from cowork.turnqueue.producer import TurnLlm
from tests._logging_assertions import assert_log_fields


class _Provider:
    value = "minds_cloud"


class _Client:
    """Stands in for both the LLMClient and its router provider."""

    def __init__(self, response):
        self.response = response
        self.calls = []
        self.router_provider = self
        self.router_model = "router-model"

    async def complete(self, **kwargs):
        self.calls.append(kwargs)
        return self.response

    async def stream(self, **kwargs):
        """The scripted response as events — what anton's base `LLMProvider.stream`
        does for a provider that only implements `complete`."""
        from anton.core.llm.provider import StreamComplete, StreamTextDelta, StreamToolUseStart

        response = await self.complete(**kwargs)
        for call in response.tool_calls:
            yield StreamToolUseStart(id=getattr(call, "id", "t"), name=getattr(call, "name", "delegate"))
        if response.content:
            yield StreamTextDelta(text=response.content)
        yield StreamComplete(response=response)


def _response(*, content="", tool_calls=None, stop_reason="end_turn"):
    return SimpleNamespace(
        content=content,
        tool_calls=tool_calls or [],
        stop_reason=stop_reason,
    )


def test_handler_defers_anton_harness_initialization(monkeypatch):
    """Building the handler reads nothing: the harness name comes from the
    settings handle() reads in its first database unit, and Anton is built
    only once a turn is delegated."""
    import cowork.handlers.responses as responses

    monkeypatch.setattr(
        responses,
        "get_user_settings",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("settings read at construction")),
    )
    monkeypatch.setattr(
        responses,
        "get_harness",
        lambda name: (_ for _ in ()).throw(AssertionError("Anton must be lazy")),
    )

    handler = ResponsesHandler()

    assert handler.harness is None


@pytest.mark.asyncio
async def test_text_context_routes_direct_with_resolved_router(monkeypatch):
    import cowork.handlers.response_routing as routing

    client = _Client(_response(content="The result was 42."))

    async def fake_gate(binding, *, history, **_kwargs):
        assert binding.provider is client
        return "The result was 42."

    monkeypatch.setattr(
        routing,
        "get_user_settings",
        lambda: SimpleNamespace(resolved_router_provider=_Provider(), resolved_gate_model="router-model"),
    )
    monkeypatch.setattr(routing, "build_llm_client", lambda **kwargs: client)
    monkeypatch.setattr(routing, "_gate", fake_gate)

    decision = await decide_route(
        history=[
            {"role": "user", "content": "What was the result?"},
            {"role": "assistant", "content": "The result was 42."},
            {"role": "user", "content": "Repeat it."},
        ],
        has_non_text_input=False,
        has_attachments=False,
    )

    assert decision.route == DIRECT_CONTEXT
    assert decision.text == "The result was 42."
    assert decision.provider == "minds_cloud"
    assert decision.model == "router-model"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("has_non_text_input", "has_attachments", "has_disabled_connections", "reason"),
    [
        (True, False, False, "non_text_input"),
        (False, True, False, "attachments_present"),
        (False, False, True, "connection_context_present"),
    ],
)
async def test_ineligible_request_shapes_delegate_without_router_call(
    monkeypatch, has_non_text_input, has_attachments, has_disabled_connections, reason
):
    import cowork.handlers.response_routing as routing

    monkeypatch.setattr(routing, "build_llm_client", lambda **kwargs: (_ for _ in ()).throw(AssertionError()))

    decision = await decide_route(
        history=[{"role": "user", "content": "Hello"}],
        has_non_text_input=has_non_text_input,
        has_attachments=has_attachments,
        has_disabled_connections=has_disabled_connections,
    )

    assert decision.route == DELEGATED_AGENTIC
    assert decision.reason == reason


@pytest.mark.asyncio
async def test_gate_runs_on_resolved_gate_model_not_the_router_pick(monkeypatch):
    """ENG-1851: the gate's model is `resolved_gate_model`, not the user's
    router pick and not the client's router model. Both are chosen for chat
    or summarization; a model picked for those is routinely too slow to gate
    a turn inside the budget. (Reverses the ENG-1656 follow-up's routing half.)"""
    import cowork.handlers.response_routing as routing

    client = _Client(_response(content="The result was 42."))
    client.router_model = "opus"  # the user's router pick, as the client sees it
    seen_models = []

    async def fake_gate(binding, *, history, **_kwargs):
        seen_models.append(binding.model)
        return "The result was 42."

    monkeypatch.setattr(
        routing,
        "get_user_settings",
        lambda: SimpleNamespace(
            resolved_router_provider=_Provider(),
            resolved_router_model="opus",
            resolved_gate_model="mindshub_air",
        ),
    )
    monkeypatch.setattr(routing, "build_llm_client", lambda **kwargs: client)
    monkeypatch.setattr(routing, "_gate", fake_gate)

    decision = await decide_route(
        history=[{"role": "user", "content": "Hello"}],
        has_non_text_input=False,
        has_attachments=False,
    )

    assert seen_models == ["mindshub_air"]
    assert decision.model == "mindshub_air"


@pytest.mark.asyncio
async def test_router_decline_delegates(monkeypatch):
    import cowork.handlers.response_routing as routing

    client = _Client(_response(content="DELEGATE"))
    monkeypatch.setattr(
        routing,
        "get_user_settings",
        lambda: SimpleNamespace(resolved_router_provider=_Provider(), resolved_gate_model="router-model"),
    )
    monkeypatch.setattr(routing, "build_llm_client", lambda **kwargs: client)
    monkeypatch.setattr(
        routing,
        "_gate",
        lambda *args, **kwargs: __import__("asyncio").sleep(0, result=None),
    )

    decision = await decide_route(
        history=[{"role": "user", "content": "Search the web for today's news."}],
        has_non_text_input=False,
        has_attachments=False,
    )

    assert decision.route == DELEGATED_AGENTIC
    assert decision.reason == "router_declined_direct_response"


@pytest.mark.asyncio
async def test_router_error_fails_open_to_anton(monkeypatch):
    import cowork.handlers.response_routing as routing

    monkeypatch.setattr(
        routing,
        "get_user_settings",
        lambda: SimpleNamespace(resolved_router_provider=_Provider(), resolved_gate_model="router-model"),
    )
    monkeypatch.setattr(routing, "build_llm_client", lambda **kwargs: (_ for _ in ()).throw(RuntimeError("down")))

    decision = await decide_route(
        history=[{"role": "user", "content": "Hello"}],
        has_non_text_input=False,
        has_attachments=False,
    )

    assert decision.route == DELEGATED_AGENTIC
    assert decision.reason == "router_unavailable"
    assert decision.fallback is True


@pytest.mark.asyncio
async def test_slow_gate_times_out_and_fails_open(monkeypatch):
    """The budget bounds the time to the gate's first streamed event. Miss it
    and the turn delegates, attributed, with the stream closed behind it."""
    import cowork.handlers.response_routing as routing

    provider = _StreamProvider([_text("Hello!"), _complete()], first_delay=0.5)
    monkeypatch.setattr(
        routing,
        "get_user_settings",
        lambda: SimpleNamespace(resolved_router_provider=_Provider(), resolved_gate_model="router-model"),
    )
    monkeypatch.setattr(routing, "build_llm_client", lambda **kwargs: SimpleNamespace(router_provider=provider))
    monkeypatch.setattr(routing, "_GATE_FIRST_EVENT_SECONDS", 0.02)

    decision = await decide_route(
        history=[{"role": "user", "content": "Hello"}],
        has_non_text_input=False,
        has_attachments=False,
    )

    assert decision.route == DELEGATED_AGENTIC
    assert decision.reason == "router_timeout"
    assert decision.fallback is True
    assert decision.model == "router-model"
    assert provider.closed


def test_sse_frames_use_real_newlines():
    from cowork.streaming import sse_frame

    frame = sse_frame("response.created", {"type": "response.created"})

    assert frame.startswith("event: response.created\n")
    assert "\ndata: " in frame
    assert frame.endswith("\n\n")
    assert "\\n" not in frame  # regression: escaped newlines broke SSE parsing


def _routing_handler(monkeypatch):
    handler = ResponsesHandler()
    handler.harness_name = "anton"  # handle() sets it from the turn's settings
    # The LLM gate, as on a provider other than MindsHub; tests of the Jev
    # gate replace this.
    async def llm_gate(_turn_llm):
        return None, None

    handler._turn_gate = llm_gate
    return handler


@pytest.mark.asyncio
async def test_route_request_runs_gate_under_org_scope(monkeypatch):
    import cowork.handlers.responses as responses
    from cowork.common.settings.user_settings import _current_scope

    handler = _routing_handler(monkeypatch)
    sentinel_scope = object()
    handler.scope = sentinel_scope

    seen = {}

    async def fake_decide_route(**kwargs):
        seen["scope"] = _current_scope.get()
        return RouteDecision(route=DELEGATED_AGENTIC, reason="test")

    monkeypatch.setattr(responses, "decide_route", fake_decide_route)

    decision, turn_llm = await handler._route_request(
        conversation_id=None,
        gate_rows=[],
        harness_input=[{"type": "text", "text": "Hello"}],
        has_attachments=False,
    )

    assert seen["scope"] is sentinel_scope
    assert turn_llm is None


@pytest.mark.asyncio
async def test_gate_without_a_minted_turn_key_carries_no_correlation_id(monkeypatch):
    import cowork.handlers.responses as responses
    from anton.core.llm.tracing import get_trace_context

    handler = _routing_handler(monkeypatch)
    seen = {}

    async def fake_decide_route(**_kwargs):
        seen["gate_context"] = get_trace_context()
        return RouteDecision(route=DELEGATED_AGENTIC, reason="test")

    monkeypatch.setattr(responses, "decide_route", fake_decide_route)

    await handler._route_request(
        conversation_id="conv-1",
        gate_rows=[],
        harness_input=[{"type": "text", "text": "Hello"}],
        has_attachments=False,
        trace_metadata={"cowork_server_version": "1.2.3"},
    )

    assert seen["gate_context"].metadata == {"cowork_server_version": "1.2.3"}


@pytest.mark.asyncio
async def test_route_request_scrubs_secrets_from_history_and_current_prompt(monkeypatch):
    """the gate reads history straight from storage, bypassing the
    scrub a normal turn gets via AntonHarness._stamp_message/_scrub_user_input.
    A secret typed in an earlier turn, or in the current message, must not
    reach `decide_route` (and from there the gate's LLM) unmasked."""
    from uuid import uuid4

    from cowork.models.message_event import MessageEvent  # noqa: F401 — resolves the ORM relationship
    from cowork.models.message import Message
    from cowork.schemas.responses import Role
    import cowork.handlers.responses as responses

    handler = _routing_handler(monkeypatch)
    cid = uuid4()
    leaked_key = "sk-" + "a" * 30
    rows = [Message(conversation_id=cid, role=Role.user, content=f"my key is {leaked_key}")]

    seen = {}

    async def fake_decide_route(**kwargs):
        seen.update(kwargs)
        return RouteDecision(route=DELEGATED_AGENTIC, reason="test")

    monkeypatch.setattr(responses, "decide_route", fake_decide_route)

    current_key = "sk-" + "b" * 30
    await handler._route_request(
        conversation_id=cid,
        gate_rows=rows,
        harness_input=[{"type": "text", "text": f"and my other key is {current_key}"}],
        has_attachments=False,
    )

    blob = str(seen["history"])
    assert leaked_key not in blob
    assert current_key not in blob
    assert blob.count("[REDACTED_API_KEY]") == 2


@pytest.mark.asyncio
async def test_route_request_scrubs_a_registered_vault_secret_by_value(monkeypatch, tmp_path, request):
    """A datasource password has no API-key shape, so only its registered
    value can redact it. Covers the scrub given the registration; the call
    site is pinned by test_handle_registers_vault_secrets_before_routing."""
    from uuid import uuid4

    from anton.core.datasources.data_vault import LocalDataVault
    from anton.utils.datasources import _reset_registered_ds_vars

    from cowork.services.connectors.vault_secrets import register_vault_secrets
    from cowork.models.message_event import MessageEvent  # noqa: F401 — resolves the ORM relationship
    from cowork.models.message import Message
    from cowork.schemas.responses import Role
    import cowork.handlers.responses as responses

    monkeypatch.setenv("COWORK_VAULT_DIR", str(tmp_path / "vault"))
    LocalDataVault(tmp_path / "vault").save("postgres", "mydb", {
        "host": "db.example.com", "port": "5432", "database": "app",
        "user": "svc", "password": "hunter2xyz",
    })
    request.addfinalizer(_reset_registered_ds_vars)

    handler = _routing_handler(monkeypatch)
    await register_vault_secrets(handler.scope)

    cid = uuid4()
    rows = [Message(conversation_id=cid, role=Role.user, content="the password is hunter2xyz")]
    seen = {}

    async def fake_decide_route(**kwargs):
        seen.update(kwargs)
        return RouteDecision(route=DELEGATED_AGENTIC, reason="test")

    monkeypatch.setattr(responses, "decide_route", fake_decide_route)

    await handler._route_request(
        conversation_id=cid,
        gate_rows=rows,
        harness_input=[{"type": "text", "text": "hi"}],
        has_attachments=False,
    )

    blob = str(seen["history"])
    assert "hunter2xyz" not in blob
    assert "[DS_" in blob


@pytest.mark.asyncio
async def test_handle_registers_vault_secrets_before_routing(monkeypatch, tmp_path):
    """The gate scrubs history inside _route_request, so the vault's secrets
    must be registered before it runs, not later in _build_chat_session."""
    from uuid import uuid4

    import cowork.handlers.responses as responses
    from cowork.schemas.responses import ResponsesRequest

    handler = _routing_handler(monkeypatch)
    conv_id = uuid4()
    conversation = SimpleNamespace(id=conv_id, project=SimpleNamespace(path=str(tmp_path)))
    monkeypatch.setattr(
        responses,
        "ConversationService",
        lambda scoped: SimpleNamespace(
            get_conversation=lambda _cid: conversation,
            message_count=lambda _conversation: 0,
            record_turn_picks=lambda **_picks: None,
            get_recent_messages=lambda *_args, **_kwargs: [],
        ),
    )
    calls = []

    async def fake_register(scope):
        calls.append(("register", scope))

    monkeypatch.setattr(responses, "register_vault_secrets", fake_register)

    class _StopHere(Exception):
        pass

    async def fake_route_request(**kwargs):
        calls.append(("route_request", None))
        raise _StopHere

    handler._route_request = fake_route_request

    with pytest.raises(_StopHere):
        await handler.handle(ResponsesRequest(input="hi", conversation=str(conv_id)))

    assert calls == [("register", handler.scope), ("route_request", None)]


@pytest.mark.asyncio
async def test_handle_resolves_the_skill_viewer_before_the_turn_start_unit(monkeypatch):
    """The first unit reads which always-on skills reach the caller, team
    skills among them, so the caller's teams are read before it runs."""
    import cowork.handlers.responses as responses
    from cowork.schemas.responses import ResponsesRequest

    handler = _routing_handler(monkeypatch)
    calls = []

    async def no_secrets(_scope):
        return None

    async def resolve_viewer(scope):
        calls.append(("resolve_viewer", scope))

    class _StopHere(Exception):
        pass

    async def first_unit(work, *, scope):
        calls.append(("turn_start", work.func.__name__))
        raise _StopHere

    monkeypatch.setattr(responses, "register_vault_secrets", no_secrets)
    # A question that names no project by id reads on the file store's
    # threads, one that names it in a database unit: either is the first unit.
    monkeypatch.setattr(responses, "run_db", first_unit)
    monkeypatch.setattr(responses, "run_efs_unit", first_unit)
    handler._resolve_skill_viewer = resolve_viewer

    with pytest.raises(_StopHere):
        await handler.handle(ResponsesRequest(input="hi"))

    assert calls == [("resolve_viewer", handler.scope), ("turn_start", "_read_turn_start")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "reason", "fallback"),
    [
        ("provider", "router_unavailable", True),
        ("timeout", "router_timeout", True),
        ("binding", "router_unavailable", True),
        ("no_model", "router_model_unavailable", True),
        ("history", "router_unavailable", True),
        (None, "router_declined_direct_response", False),
    ],
)
async def test_handle_logs_every_router_fallback_at_default_level(
    monkeypatch, caplog, owned_logger, tmp_path, failure, reason, fallback,
):
    """Exercise the request boundary, including failures before the gate runs."""
    import logging
    from uuid import uuid4

    import cowork.handlers.response_routing as routing
    import cowork.handlers.responses as responses
    from cowork.schemas.responses import ResponsesRequest

    handler = _routing_handler(monkeypatch)
    conv_id = uuid4()
    private = "private-provider-response-and-prompt"

    def history(*_args, **_kwargs):
        if failure == "history":
            raise RuntimeError(private)
        return []

    monkeypatch.setattr(
        responses,
        "ConversationService",
        lambda scoped: SimpleNamespace(
            # A project with no files, so the gate still runs.
            get_conversation=lambda _cid: SimpleNamespace(id=conv_id, project=SimpleNamespace(path=str(tmp_path))),
            message_count=lambda _conversation: 0,
            record_turn_picks=lambda **_picks: None,
            get_recent_messages=history,
        ),
    )
    binding = RouterBinding(provider=object(), model="router-model", label="openai_compatible")

    async def resolve_binding():
        if failure == "binding":
            raise RuntimeError(private)
        return (None if failure == "no_model" else binding), None

    async def gate(_binding, *, history, **_kwargs):
        if failure == "provider":
            raise RuntimeError(private)
        if failure == "timeout":
            raise TimeoutError
        return None

    monkeypatch.setattr(handler, "_router_binding", resolve_binding)
    # responses.py resolves a turn's binding through its own import.
    monkeypatch.setattr(routing, "_settings_binding", lambda: None)
    monkeypatch.setattr(responses, "_settings_binding", lambda: None)
    monkeypatch.setattr(routing, "_gate", gate)

    class StopBeforeAgent(Exception):
        pass

    def stop_before_agent():
        raise StopBeforeAgent

    monkeypatch.setattr(handler, "_get_harness", stop_before_agent)
    logged = owned_logger(responses.__name__, level=logging.INFO)
    with pytest.raises(StopBeforeAgent):
        await handler.handle(
            ResponsesRequest(input="Hello", conversation=str(conv_id), stream=False)
        )

    event = "router_fallback" if fallback else "router_route"
    (record,) = [
        row for row in caplog.records
        if row.name == responses.__name__ and getattr(row, "event", None) == event
    ]
    assert record.levelno == (logging.WARNING if fallback else logging.INFO)
    assert record.exc_info is None
    # The serialized line, as the server writes it, carries every value.
    output = logged.output()
    assert_log_fields(
        output,
        event=event,
        log_level="WARNING" if fallback else "INFO",
        outcome=DELEGATED_AGENTIC,
        reason=reason,
        conversation_id=str(conv_id),
    )
    if failure in {None, "provider", "timeout"}:
        # The gate ran, so its own summary names the same outcome.
        assert_log_fields(
            output,
            event="router_gate_decided",
            log_level="WARNING",
            outcome=DELEGATED_AGENTIC,
            reason=reason,
            conversation_id=str(conv_id),
        )
    router_lines = [line for line in output.splitlines() if '"event":"router_' in line]
    assert router_lines and all("%s" not in line for line in router_lines)
    assert private not in output


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("project_file", "needs_search", "reason", "web"),
    [
        # Jev would answer from the web; the files may hold the answer.
        (True, True, "files_present", None),
        # Small talk still gets a direct answer, without the web.
        (True, False, "jev_direct", False),
        (False, True, "jev_direct", True),
    ],
)
async def test_handle_keeps_answers_about_a_projects_files_off_the_web(
    monkeypatch, caplog, owned_logger, tmp_path, project_file, needs_search, reason, web,
):
    """Jev sees file names but cannot answer a file question from the web."""
    import logging
    from uuid import uuid4

    import cowork.handlers.response_routing as routing
    import cowork.handlers.responses as responses
    from cowork.handlers import jev_route
    from cowork.schemas.responses import ResponsesRequest

    if project_file:
        (tmp_path / "q3_pipeline.csv").write_text("stage,amount")
    handler = _routing_handler(monkeypatch)
    conv_id = uuid4()
    monkeypatch.setattr(
        responses,
        "ConversationService",
        lambda scoped: SimpleNamespace(
            get_conversation=lambda _cid: SimpleNamespace(id=conv_id, project=SimpleNamespace(path=str(tmp_path))),
            message_count=lambda _conversation: 0,
            record_turn_picks=lambda **_picks: None,
            get_recent_messages=lambda *_a, **_k: [],
        ),
    )

    monkeypatch.setattr(responses, "_connections_cache", {})

    async def no_connections(_scope, **_kwargs):
        return [{"engine": "hubspot", "name": "hubspot"}, {"engine": "gmail", "name": "work"}]

    monkeypatch.setattr(responses, "listed_connections", no_connections)
    notes = []

    async def ask(_messages):
        notes.append(await handler._jev_note())
        return jev_route.JevRoute(direct=True, p_direct=0.9, needs_search=needs_search)

    async def no_binding():
        return None, None

    async def no_gate(*_args, **_kwargs):
        pytest.fail("the LLM gate must not run when Jev decides")

    answer_kwargs = {}

    def answer_binding(**kwargs):
        answer_kwargs.update(kwargs)
        return None  # delegates, so the turn reaches the agent below

    async def turn_gate(_turn_llm):
        return ask, None

    async def jev_decides():
        return True

    handler._turn_gate = turn_gate
    handler._answer_binding = answer_binding
    monkeypatch.setattr(handler, "_router_binding", no_binding)
    # Jev decides this organization's turns (the settings say so).
    monkeypatch.setattr(handler, "_decision_model_may_decide", jev_decides)
    monkeypatch.setattr(responses.jev_route, "gate_mode", lambda _settings: "jev")
    monkeypatch.setattr(routing, "_gate", no_gate)

    class StopBeforeAgent(Exception):
        pass

    def stop_before_agent():
        raise StopBeforeAgent

    monkeypatch.setattr(handler, "_get_harness", stop_before_agent)
    logged = owned_logger(responses.__name__, level=logging.INFO)
    with pytest.raises(StopBeforeAgent):
        await handler.handle(ResponsesRequest(
            input="when was the airplane invented", conversation=str(conv_id), stream=False,
            disabled_connections=[{"engine": "gmail", "name": "work"}],
        ))

    (record,) = [row for row in caplog.records if getattr(row, "event", None) == "router_route"]
    assert record.reason == reason
    assert answer_kwargs.get("web") is web
    # The serialized line, as the server writes it, carries Jev's probability.
    assert_log_fields(
        logged.output(), event="router_gate_decided", provider="jev", reason=reason, p_direct=0.9,
    )
    expected = "Connected connectors: hubspot"
    if project_file:
        expected += "\nFiles in the current project: q3_pipeline.csv"
    assert notes == [expected]


@pytest.mark.asyncio
async def test_route_request_sends_project_instructions_to_the_agent_before_any_router(monkeypatch):
    """No gate key, no first take and no router: only the agent's prompt carries the instructions."""
    import cowork.handlers.responses as responses

    handler = _routing_handler(monkeypatch)

    async def no_router(**_kwargs):
        pytest.fail("decide_route must not run")

    async def no_mint():
        pytest.fail("no gate key is minted")

    monkeypatch.setattr(responses, "decide_route", no_router)
    monkeypatch.setattr(handler, "_router_binding", no_mint)
    decision, turn_llm = await handler._route_request(
        conversation_id=None,
        gate_rows=[],
        harness_input=[{"type": "text", "text": "hi"}],
        has_attachments=False,
        has_disabled_connections=False,
        has_instructions=True,
        first_take=True,
    )

    assert (decision, turn_llm) == (RouteDecision(route=DELEGATED_AGENTIC, reason="project_instructions"), None)
    assert getattr(handler, "first_take", None) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("has_files", "direct", "needs_search", "reason"),
    [
        (True, True, True, "files_present"),
        (True, True, False, "jev_direct"),
        (False, True, True, "jev_direct"),
        (True, False, True, "jev_needs_agent"),
    ],
)
async def test_files_send_a_direct_route_that_would_search_to_the_agent(has_files, direct, needs_search, reason):
    from cowork.handlers import jev_route

    async def ask(_messages):
        return jev_route.JevRoute(direct=direct, p_direct=0.9 if direct else 0.1, needs_search=needs_search)

    decision = await decide_route(
        history=[{"role": "user", "content": "What's the porter's name?"}],
        has_non_text_input=False, has_attachments=False, has_disabled_connections=False,
        has_files=has_files, jev=ask,
    )

    assert decision.reason == reason


@pytest.mark.parametrize(
    ("entries", "holds"),
    [
        ([], False),
        # The server's own folders, in any case, and files the OS leaves.
        ([".anton/", "conversations/", "skills/", "Skills/"], False),
        (["desktop.ini", "Thumbs.db"], False),
        # An empty folder holds nothing to read.
        (["research/"], False),
        (["research/notes.md"], True),
        ([".anton/", "conversations/", "notes.md"], True),
        # An in-process agent reads the project folder itself, so a folder a
        # cloud turn's copy skips still holds files it can read.
        (["node_modules/x.js"], True),
    ],
)
def test_project_holds_files_counts_only_files_there_are_to_read(tmp_path, entries, holds):
    """An in-process turn's rule: its agent works in the project folder."""
    from cowork.services.files import project_holds_files_in_place

    for entry in entries:
        path = tmp_path / entry
        if entry.endswith("/"):
            path.mkdir(exist_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x")

    assert project_holds_files_in_place(tmp_path) is holds


_ORDINARY_FILE_LAYOUTS = [
    [],
    ["notes.md"],
    ["research/"],
    ["research/notes.md"],
    [".anton/anton.md", ".hidden.md"],
    ["conversations/c/notes.md", "skills/s/SKILL.md"],
    # The server's folder names below the root are the user's folders.
    ["docs/skills/guide.md"],
    ["Research/Memory/porter.md"],
    ["archive/conversations/2024.md"],
    ["memory/notes.md"],
    ["data/memory/notes.md"],
    ["node_modules/x.js", "__pycache__/m.pyc"],
    ["src/node_modules/x.js"],
    ["desktop.ini", "Thumbs.db"],
    ["Q3: results.csv"],
    ["data/back\\slash.csv"],
    ["<hard link>"],
    ["<link>"],
    ["<too large>"],
    ["<pipe>"],
]


def _lay_out(project, outside, entries):
    project.mkdir(parents=True, exist_ok=True)
    outside.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        if entry == "<hard link>":
            (outside / "shared.md").write_text("x")
            os.link(outside / "shared.md", project / "second-name.md")
        elif entry == "<link>":
            (outside / "target.md").write_text("x")
            (project / "link.md").symlink_to(outside / "target.md")
        elif entry == "<too large>":
            (project / "big.csv").write_text("x" * 2000)
        elif entry == "<pipe>":
            os.mkfifo(project / "pipe")
        elif entry.endswith("/"):
            (project / entry).mkdir(parents=True, exist_ok=True)
        else:
            (project / entry).parent.mkdir(parents=True, exist_ok=True)
            (project / entry).write_text("x")


@pytest.mark.skipif(os.name == "nt", reason="org mode runs on POSIX only")
@pytest.mark.parametrize("entries", _ORDINARY_FILE_LAYOUTS)
def test_routing_counts_exactly_the_files_a_cloud_turn_gets(tmp_path, org_deployment, entries):
    """A turn in a project with files skips the web gate and goes to the
    agent, so the agent must get those files: a project routes as holding
    files exactly when the cloud copy copies, or names as not copied, at
    least one file. Caches and hard links counted for routing and copied
    nothing before both used one rule."""
    from uuid import uuid4

    from cowork.db.scoped import TenantScope
    from cowork.services.files import project_holds_ordinary_files
    from cowork.services.project_file_copy import ProjectFileCopyLimits, ProjectFilesOutcome, stage_project_files
    from cowork.services.projects import projects_root

    scope = TenantScope(org_mode=True, org_id=str(uuid4()), user_id=str(uuid4()))
    project = projects_root(scope=scope) / "p"
    _lay_out(project, tmp_path / "outside", entries)
    holds = project_holds_ordinary_files(project)

    staged = stage_project_files(
        project, uuid4(), scope=scope,
        limits=ProjectFileCopyLimits(max_file_bytes=1000, max_files=10, max_total_bytes=10_000, seconds=30.0),
    )

    assert staged.outcome is ProjectFilesOutcome.STAGED
    assert holds is (staged.files + staged.not_copied > 0)


@pytest.mark.skipif(os.name == "nt", reason="org mode runs on POSIX only")
@pytest.mark.parametrize(
    ("entries", "in_process", "cloud"),
    [
        (["research/node_modules/x.js"], True, False),
        (["<hard link>"], True, False),
        (["notes.md"], True, True),
        # A memory folder, and the server's folder names below the root,
        # count on both.
        (["memory/notes.md"], True, True),
        (["docs/skills/guide.md"], True, True),
    ],
)
def test_an_in_process_turn_counts_what_its_agent_reads_in_place(tmp_path, entries, in_process, cloud):
    """A cloud turn counts by its copy's rule. An in-process turn's agent
    reads the project folder itself, so a cache or a second name for a file
    still holds something for it to read."""
    from cowork.services.files import project_holds_files_in_place, project_holds_ordinary_files

    project = tmp_path / "project"
    _lay_out(project, tmp_path / "outside", entries)

    assert (project_holds_files_in_place(project), project_holds_ordinary_files(project)) == (
        in_process, cloud,
    )


@pytest.mark.parametrize("rule", ["project_holds_files_in_place", "project_holds_ordinary_files"])
def test_a_missing_project_folder_holds_no_files(tmp_path, rule):
    from cowork.services import files

    assert getattr(files, rule)(tmp_path / "moved-away") is False


@pytest.mark.asyncio
@pytest.mark.parametrize(("backend", "cloud"), [("remote", True), ("inprocess", False)])
async def test_routing_reads_the_project_by_where_the_turn_runs(monkeypatch, backend, cloud):
    """The handler asks for the cloud rule exactly when turns run in a pod."""
    import cowork.handlers.responses as responses
    from cowork.services.files import ProjectContext

    monkeypatch.setenv("COWORK_TURN_BACKEND", backend)
    asked: list[dict] = []

    async def efs(call, **_kwargs):
        asked.append(call.keywords)
        return ProjectContext(has_files=False, has_instructions=False)

    monkeypatch.setattr(responses, "run_efs", efs)

    await ResponsesHandler()._read_project_context("/projects/p", files_known=False)

    assert asked == [{"files_known": False, "cloud": cloud}]


@pytest.mark.parametrize(
    ("entries", "instructions", "expected"),
    [
        # A missing folder holds neither.
        (None, None, (False, False)),
        # The new project's empty instructions file, or one with only blank lines, is none.
        ([], "", (False, False)),
        ([], "\n  \n", (False, False)),
        ([], "Answer in French.", (False, True)),
        (["notes.md"], None, (True, False)),
        (["notes.md"], "Answer in French.", (True, True)),
    ],
)
def test_read_project_context_reads_files_and_instructions(tmp_path, entries, instructions, expected):
    from cowork.services.files import ProjectContext, read_project_context

    project = tmp_path / "project"
    if entries is not None:
        project.mkdir()
        for entry in entries:
            (project / entry).write_text("x")
    if instructions is not None:
        (project / ".anton").mkdir()
        (project / ".anton" / "anton.md").write_text(instructions)

    assert read_project_context(project, files_known=False, cloud=False) == ProjectContext(*expected)


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        # The template anton writes when it sets up a workspace, untouched.
        ("{template}", False),
        # The same template from another anton version: a BOM, CRLF, no heading.
        ("\ufeff# Anton Workspace\r\n\r\nCreated: 2025-01-02\r\n", False),
        ("Created: 2025-01-02\n\n<!-- Add project context, conventions, and notes below.\n"
         "Anton reads this file at the start of every conversation. -->\n", False),
        # Text the user added under the template is instructions.
        ("{template}\narranca: send today's campaign email.\n", True),
    ],
)
def test_anton_template_alone_is_not_instructions(tmp_path, written, expected):
    """Pinned to the installed anton's own template, so a change to it fails
    here instead of sending every turn in a used project to the agent."""
    from anton.workspace import ANTON_MD_TEMPLATE

    from cowork.services.files import project_has_instructions

    (tmp_path / ".anton").mkdir()
    (tmp_path / ".anton" / "anton.md").write_text(
        written.replace("{template}", ANTON_MD_TEMPLATE.format(date="2026-11-12")), newline="",
    )

    assert project_has_instructions(tmp_path) is expected


def test_read_project_context_skips_the_listing_when_an_attachment_counts(monkeypatch, tmp_path):
    import cowork.services.files as files

    for rule in ("project_holds_files_in_place", "project_holds_ordinary_files"):
        monkeypatch.setattr(files, rule, lambda _path: pytest.fail("listed the folder"))

    assert files.read_project_context(tmp_path, files_known=True, cloud=False) == files.ProjectContext(
        has_files=True, has_instructions=False,
    )


def test_read_project_context_raises_a_failed_instructions_read(monkeypatch, tmp_path):
    """Only a missing file means no instructions; the caller decides the rest."""
    from cowork.services.files import read_project_context

    (tmp_path / ".anton").mkdir()
    (tmp_path / ".anton" / "anton.md").write_text("Answer in French.")

    def denied(path, flags):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr("cowork.services.files.open_fd", denied)

    with pytest.raises(PermissionError):
        read_project_context(tmp_path, files_known=False, cloud=False)


def test_a_project_path_that_is_a_file_holds_neither(tmp_path):
    from cowork.services.files import ProjectContext, read_project_context

    project = tmp_path / "project"
    project.write_text("x")

    assert read_project_context(project, files_known=False, cloud=False) == ProjectContext(False, False)


def test_an_anton_entry_that_is_a_file_means_no_instructions(tmp_path):
    from cowork.services.files import ProjectContext, read_project_context

    (tmp_path / ".anton").write_text("x")

    assert read_project_context(tmp_path, files_known=False, cloud=False) == ProjectContext(False, False)


@pytest.mark.parametrize("shape", ["directory", "fifo"])
def test_instructions_that_are_not_a_regular_file_are_none(tmp_path, shape):
    """As in ``stage_project_instructions``: only a regular file gives the agent instructions,
    and a pipe at that path is never opened, so the read cannot block."""
    import os

    from cowork.services.files import ProjectContext, read_project_context

    instructions = tmp_path / ".anton" / "anton.md"
    instructions.parent.mkdir()
    if shape == "directory":
        instructions.mkdir()
    else:
        if not hasattr(os, "mkfifo"):
            pytest.skip("no named pipes on this platform")
        os.mkfifo(instructions)

    assert read_project_context(tmp_path, files_known=True, cloud=False) == ProjectContext(True, False)


@pytest.mark.parametrize("gone", [FileNotFoundError, NotADirectoryError])
def test_instructions_removed_after_the_file_check_are_none(monkeypatch, tmp_path, gone):
    """The file, or its ``.anton`` folder, can go between the check and the read."""
    from cowork.services.files import ProjectContext, read_project_context

    (tmp_path / ".anton").mkdir()
    (tmp_path / ".anton" / "anton.md").write_text("Answer in French.")

    def removed(path, flags):
        raise gone(2, "gone", str(path))

    monkeypatch.setattr("cowork.services.files.open_fd", removed)

    assert read_project_context(tmp_path, files_known=True, cloud=False) == ProjectContext(True, False)


def test_read_project_context_raises_a_failed_instructions_stat(monkeypatch, tmp_path):
    """A stat that fails for any reason but a missing path raises too."""
    from cowork.services.files import read_project_context

    (tmp_path / ".anton").mkdir()
    (tmp_path / ".anton" / "anton.md").write_text("Answer in French.")
    def denied(fd):
        raise PermissionError("stat failed")

    monkeypatch.setattr("cowork.services.files.os.fstat", denied)

    with pytest.raises(PermissionError):
        read_project_context(tmp_path, files_known=True, cloud=False)

def test_the_context_note_names_without_contents_and_stays_bounded():
    from cowork.handlers.response_routing import context_note

    note = context_note(
        connectors=["hubspot"], project_files=[f"file_{n}.csv" for n in range(40)],
        attached_files=["deck.pdf"], instructions="  You help\tthe sales team.  ",
    )

    lines = note.splitlines()
    assert lines[0] == "Connected connectors: hubspot"
    assert lines[1].startswith("Files in the current project: file_0.csv, file_1.csv")
    assert lines[1].endswith("file_29.csv (and 10 more)")
    assert lines[2] == "Files attached earlier in this conversation: deck.pdf"
    assert lines[3] == "Project instructions begin: You help the sales team."
    assert context_note(connectors=[], project_files=[], attached_files=[], instructions="") == ""


def test_jevs_history_makes_room_for_the_context_note():
    from cowork.handlers.response_routing import JEV_HISTORY_CHARS, fit_jev_history

    messages = [
        {"role": "user", "content": "a" * 10_000},
        {"role": "assistant", "content": "b" * 10_000},
        {"role": "user", "content": "latest"},
    ]

    assert fit_jev_history(messages, reserve=0) == messages
    fitted = fit_jev_history(messages, reserve=JEV_HISTORY_CHARS - 15_000)
    # The oldest go first, and the view still starts on a user message.
    assert fitted == [messages[-1]]


@pytest.mark.parametrize(
    ("entries", "names"),
    [
        ([], []),
        # The server's own folders, in any case, and files the OS leaves.
        ([".anton/", "conversations/", "skills/", "Skills/"], []),
        (["desktop.ini", "Thumbs.db"], []),
        (["research/"], []),
        # Files first, then one folder down, in the order the folder lists them.
        (["research/notes.md", "b.csv", "A.md"], ["A.md", "b.csv", "research/notes.md"]),
        ([".anton/", "conversations/", "notes.md"], ["notes.md"]),
    ],
)
def test_project_file_names_lists_only_what_there_is_to_read(tmp_path, entries, names):
    from cowork.services.files import project_file_names

    for entry in entries:
        path = tmp_path / entry
        if entry.endswith("/"):
            path.mkdir(exist_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x")

    found = project_file_names(tmp_path)
    assert sorted(found) == sorted(names)
    # The folder's own files come before what is one folder down.
    nested = [n for n in found if "/" in n]
    assert found[len(found) - len(nested):] == nested


def test_project_file_names_stops_at_its_limit_and_a_missing_folder_has_none(tmp_path):
    from cowork.services.files import project_file_names

    for n in range(5):
        (tmp_path / f"f{n}.md").write_text("x")

    found = project_file_names(tmp_path, limit=3)
    assert len(found) == 3 and set(found) <= {f"f{n}.md" for n in range(5)}
    assert project_file_names(tmp_path / "moved-away") == []


def test_project_instructions_line_reads_the_first_line_and_follows_no_link(tmp_path):
    from cowork.services.files import project_instructions_line

    (tmp_path / ".anton").mkdir()
    assert project_instructions_line(tmp_path) == ""
    (tmp_path / "elsewhere.md").write_text("secret")
    (tmp_path / ".anton" / "anton.md").symlink_to(tmp_path / "elsewhere.md")
    assert project_instructions_line(tmp_path) == ""
    (tmp_path / ".anton" / "anton.md").unlink()
    (tmp_path / ".anton" / "anton.md").write_text("\n\n## Be brief\nsecond")
    assert project_instructions_line(tmp_path) == "Be brief"


@pytest.mark.parametrize(
    ("rows", "names"),
    [([SimpleNamespace(filename="deck.pdf"), SimpleNamespace(filename=None)], ("deck.pdf",)), ([], ())],
)
def test_reads_attached_files_names_the_attachments_from_any_turn(monkeypatch, rows, names):
    from uuid import uuid4

    import cowork.handlers.responses as responses

    monkeypatch.setattr(responses, "FileService", lambda _s: SimpleNamespace(list_file_rows=lambda _purpose: rows))

    assert ResponsesHandler._reads_attached_files(SimpleNamespace(), conversation_id=uuid4()) == names


@pytest.mark.asyncio
async def test_failed_context_reads_leave_the_note_without_them(monkeypatch):
    """A note Jev can't have is only a note without names: never a failed turn."""
    from uuid import uuid4

    import cowork.handlers.responses as responses

    def fail(*_args, **_kwargs):
        raise RuntimeError("store gone")

    async def efs_fails(*_args, **_kwargs):
        raise RuntimeError("store gone")

    async def connections_fail(_scope):
        raise RuntimeError("auth down")

    rolled_back = []
    monkeypatch.setattr(responses, "FileService", lambda _s: SimpleNamespace(list_file_rows=fail))
    monkeypatch.setattr(responses, "run_efs", efs_fails)
    monkeypatch.setattr(responses, "listed_connections", connections_fail)
    session = SimpleNamespace(rollback=lambda: rolled_back.append(True))

    assert ResponsesHandler._reads_attached_files(session, conversation_id=uuid4()) is None
    assert rolled_back == [True]
    note = await ResponsesHandler()._jev_context_note(
        project_path="/projects/p", attached_files=("deck.pdf",), disabled=None,
    )
    assert note.text == "Files attached earlier in this conversation: deck.pdf"
    # Parts it couldn't read: the note may not relax the files rule.
    assert note.complete is False and note.may_have_files is True


@pytest.mark.asyncio
async def test_a_failed_project_read_counts_as_files_and_instructions(monkeypatch):
    """Routing failures fail open to the agent: the turn goes there, as a
    router fallback (router_unavailable), never labeled project_instructions,
    and, as with instructions it may hold, with no gate key and no first take."""
    import cowork.handlers.responses as responses
    from cowork.services.files import ProjectContext

    async def efs_fails(*_args, **_kwargs):
        raise PermissionError("store gone")

    async def no_router(**_kwargs):
        pytest.fail("decide_route must not run")

    async def no_mint():
        pytest.fail("no gate key is minted")

    monkeypatch.setattr(responses, "run_efs", efs_fails)
    handler = _routing_handler(monkeypatch)
    monkeypatch.setattr(responses, "decide_route", no_router)
    monkeypatch.setattr(handler, "_router_binding", no_mint)

    project = await handler._read_project_context("/projects/p", files_known=False)
    decision, turn_llm = await handler._route_request(
        conversation_id=None,
        gate_rows=[],
        harness_input=[{"type": "text", "text": "hi"}],
        has_attachments=False,
        has_disabled_connections=False,
        has_files=project.has_files,
        has_instructions=project.has_instructions,
        project_unread=project.unread,
        first_take=True,
    )

    assert project == ProjectContext(has_files=True, has_instructions=False, unread=True)
    assert (decision, turn_llm) == (
        RouteDecision(route=DELEGATED_AGENTIC, reason="router_unavailable", fallback=True), None,
    )
    assert getattr(handler, "first_take", None) is None


@pytest.mark.asyncio
async def test_route_request_does_not_hand_the_composer_pick_to_the_gate(monkeypatch):
    """ENG-1851: the composer's per-conversation pick drives Anton's turn, not
    the gate. `_route_request` no longer accepts or forwards it."""
    import inspect

    import cowork.handlers.responses as responses

    handler = _routing_handler(monkeypatch)
    seen = {}

    async def fake_decide_route(**kwargs):
        seen.update(kwargs)
        return RouteDecision(route=DELEGATED_AGENTIC, reason="test")

    monkeypatch.setattr(responses, "decide_route", fake_decide_route)

    await handler._route_request(
        conversation_id=None,
        gate_rows=[],
        harness_input=[{"type": "text", "text": "Hello"}],
        has_attachments=False,
    )

    assert "model_override" not in seen
    assert "model" not in inspect.signature(handler._route_request).parameters


@pytest.mark.asyncio
async def test_ineligible_route_skips_the_history_query(monkeypatch):
    """A turn the gate cannot route never reads the gate's history: the
    request's unit skips it, and the gate answers from the shape alone."""
    from functools import partial

    import cowork.handlers.responses as responses
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.db.units import run_db
    from cowork.schemas.responses import ResponsesRequest
    from cowork.services.conversations import ConversationService

    class _NoHistory(ConversationService):
        def get_ordered_messages(self, *args, **kwargs):
            raise AssertionError("must not read the gate's history")

        def get_recent_messages(self, *args, **kwargs):
            raise AssertionError("must not read the gate's history")

    handler = _routing_handler(monkeypatch)
    monkeypatch.setattr(responses, "ConversationService", _NoHistory)

    start = await run_db(
        partial(
            handler._read_turn_start,
            request=ResponsesRequest(input="Hello"),
            has_disabled_connections=True,
        ),
        scope=LOCAL_SCOPE,
    )
    decision, turn_llm = await handler._route_request(
        conversation_id=start.conversation_id,
        harness_input=start.harness_input,
        gate_rows=start.gate_rows,
        has_attachments=True,
    )

    assert start.gate_rows == []
    assert decision.route == DELEGATED_AGENTIC
    assert decision.reason == "attachments_present"
    assert turn_llm is None


@pytest.mark.asyncio
async def test_history_query_failure_fails_open(monkeypatch):
    import cowork.handlers.responses as responses

    handler = _routing_handler(monkeypatch)
    monkeypatch.setattr(
        responses,
        "ConversationService",
        lambda scoped: SimpleNamespace(
            get_recent_messages=lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("db down")),
        ),
    )
    rolled_back = []

    rows = handler._read_gate_rows(
        SimpleNamespace(rollback=lambda: rolled_back.append(True)), conversation_id=None,
    )
    decision, turn_llm = await handler._route_request(
        conversation_id=None,
        harness_input=[{"type": "text", "text": "Hello"}],
        gate_rows=rows,
        has_attachments=False,
    )

    assert rows is None
    assert rolled_back == [True]
    assert decision.route == DELEGATED_AGENTIC
    assert decision.reason == "router_unavailable"
    assert decision.fallback is True
    assert turn_llm is None


@pytest.mark.asyncio
async def test_turn_start_counts_every_stored_row(monkeypatch):
    """turn_id names the turn's stream buffer, and boot recovery indexes the
    stored rows with it, so it counts every row: hidden tool rows and a
    stranded pending question too. The gate and the direct answer read the
    tail of the replayed history. Neither read loads every stored row to get
    there."""
    from functools import partial

    from sqlalchemy import event

    from cowork.common.settings.app_settings import get_app_settings
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.db.session import get_engine
    from cowork.db.units import run_db
    from cowork.handlers.response_routing import ANSWER_HISTORY_MESSAGES as MAX_HISTORY_MESSAGES
    from cowork.schemas.responses import ResponsesRequest
    from cowork.services.conversations import ConversationService
    from cowork.services.projects import GENERAL_PROJECT_ID

    tool_rows = [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "x", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "r"}]},
    ]

    def seed(session):
        service = ConversationService(session)
        conversation = service.create_conversation("topic", project_id=GENERAL_PROJECT_ID)
        for turn in range(12):
            service.save_user_message(conversation.id, f"question {turn}")
            service.save_assistant_turn(conversation.id, f"answer {turn}", [], tool_rows=tool_rows)
        service.save_user_message(conversation.id, "stranded", pending=True)
        return conversation.id

    def read_back(session, *, conversation_id):
        service = ConversationService(session)
        stored = service.get_ordered_messages(conversation_id, include_pending=True)
        replayed = service.get_ordered_messages(conversation_id)
        tail = [m.id for m in replayed if m.role in {"user", "assistant"}][-MAX_HISTORY_MESSAGES:]
        return len(stored), tail

    conversation_id = await run_db(seed, scope=LOCAL_SCOPE)
    handler = _routing_handler(monkeypatch)
    engine = get_engine(get_app_settings().database.uri)
    statements: list[str] = []

    def record(_conn, _cursor, statement, _parameters, _context, _executemany):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        start = await run_db(
            partial(
                handler._read_turn_start,
                request=ResponsesRequest(input="Hello", conversation=str(conversation_id)),
                has_disabled_connections=False,
            ),
            scope=LOCAL_SCOPE,
        )
    finally:
        event.remove(engine, "before_cursor_execute", record)
    stored, tail = await run_db(partial(read_back, conversation_id=conversation_id), scope=LOCAL_SCOPE)

    assert start.turn_id == stored == 12 * 4 + 1
    assert [m.id for m in start.gate_rows] == tail
    assert len(tail) == MAX_HISTORY_MESSAGES
    message_reads = [s for s in statements if "FROM messages" in s]
    assert message_reads
    assert [s for s in message_reads if "count(" not in s and "LIMIT" not in s] == []


@pytest.mark.asyncio
async def test_pre_minted_binding_skips_settings_and_is_used(monkeypatch):
    import cowork.handlers.response_routing as routing

    monkeypatch.setattr(
        routing, "get_user_settings",
        lambda: (_ for _ in ()).throw(AssertionError("settings must not load")),
    )
    monkeypatch.setattr(
        routing, "build_llm_client",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("client must not build")),
    )
    provider = _Client(_response(content="Hi there."))

    decision = await decide_route(
        history=[{"role": "user", "content": "Hello"}],
        has_non_text_input=False,
        has_attachments=False,
        binding=RouterBinding(provider=provider, model="minds-free", label="minds_cloud"),
    )

    assert decision.route == DIRECT_CONTEXT
    assert decision.provider == "minds_cloud"
    assert decision.model == "minds-free"
    assert provider.calls and provider.calls[0]["model"] == "minds-free"


@pytest.mark.asyncio
async def test_router_binding_mints_per_turn_key_in_hosted_org_mode(monkeypatch):
    import json

    import httpx2 as httpx
    import openai
    from anton.core.llm.tracing import TraceContext, reset_trace_context, set_trace_context

    import cowork.handlers.responses as responses
    import cowork.turnqueue.producer as producer
    from cowork.common.settings.user_settings import Provider

    import cowork.handlers.response_routing as routing

    handler = _routing_handler(monkeypatch)
    # This test checks key minting and tracing, not the gate's latency
    # budgets. The first streamed event goes through a real OpenAI client and
    # can miss the 2s production budget on a loaded CI runner, which falls back
    # to `delegated_agentic` and fails the route assertion below.
    monkeypatch.setattr(routing, "_GATE_FIRST_EVENT_SECONDS", 30.0)
    monkeypatch.setattr(routing, "_GATE_IDLE_SECONDS", 30.0)
    monkeypatch.setattr(routing, "_GATE_TOTAL_SECONDS", 60.0)
    monkeypatch.setattr(
        responses, "TurnQueueSettings",
        lambda: SimpleNamespace(backend="remote", is_remote=True, turn_key_ttl_seconds=1200, datasource_enabled=False,
                                needs_turn_key_id=False),
    )
    monkeypatch.setattr(
        responses, "get_user_settings",
        lambda scope: SimpleNamespace(
            resolved_router_provider=Provider.MINDS_CLOUD,
            resolved_router_model="kimi",        # the user's summarization pick
            resolved_gate_model="mindshub_air",  # what the gate actually runs on
            hub_workspace_id="ws-1",
        ),
    )
    block = {"provider": "minds-cloud", "api_key": "mdb_test", "base_url": "https://llm.mdb.ai/v1"}
    minted = {}
    requests = []

    def respond(request):
        requests.append(request)
        chunk = {
            "id": "chatcmpl-router", "object": "chat.completion.chunk", "created": 0,
            "model": "mindshub_air",
            "choices": [{"index": 0, "delta": {"content": "Hello."}, "finish_reason": "stop"}],
        }
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"},
            content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    real_client = openai.AsyncOpenAI
    monkeypatch.setattr(
        openai, "AsyncOpenAI",
        # anton hands the SDK its own http_client; the mock transport replaces it.
        lambda **kwargs: real_client(**{**kwargs, "http_client": http_client, "max_retries": 0}),
    )

    async def fake_mint(*, org_id, user_id, correlation_id, settings, workspace_id=None, coding_model=None, zdr_blocked=frozenset()):
        minted["corr"] = correlation_id
        minted["workspace_id"] = workspace_id
        return producer.TurnLlm(block=block, turn_key_id=None, ttl_seconds=1200)

    monkeypatch.setattr(producer, "mint_turn_llm", fake_mint)

    trace_token = set_trace_context(TraceContext(session_id="conv-router"))
    try:
        binding, turn_llm = await handler._router_binding()
        decision = await decide_route(
            history=[{"role": "user", "content": "Hello"}],
            has_non_text_input=False,
            has_attachments=False,
            binding=binding,
        )
    finally:
        reset_trace_context(trace_token)
        await http_client.aclose()

    assert binding is not None
    assert binding.label == "minds_cloud"
    assert binding.model == "mindshub_air"
    assert type(binding.provider).__name__ == "OpenAIProvider"
    assert decision.route == DIRECT_CONTEXT, decision
    assert len(requests) == 1
    assert requests[0].headers["Langfuse-Session-Id"] == "conv-router"
    # Exercise the installed Anton: assigning the attribute alone also passes
    # with an older dependency that never reads it when building headers.
    metadata = json.loads(requests[0].headers["Langfuse-Metadata"])
    assert metadata["role"] == "router"
    assert turn_llm == {"correlation_id": minted["corr"],
                        "llm": producer.TurnLlm(block=block, turn_key_id=None, ttl_seconds=1200)}
    # The routing gate's own pre-mint must carry the caller's picked workspace
    # too — this key is what a delegated remote turn ends up reusing as its
    # `llm` block, so skipping it here would silently exempt every hosted-org
    # turn that goes through the gate from workspace attribution.
    assert minted["workspace_id"] == "ws-1"


@pytest.mark.asyncio
async def test_router_binding_omits_workspace_id_when_none_picked(monkeypatch):
    import cowork.handlers.responses as responses
    import cowork.turnqueue.producer as producer
    from cowork.common.settings.user_settings import Provider

    handler = _routing_handler(monkeypatch)
    monkeypatch.setattr(
        responses, "TurnQueueSettings",
        lambda: SimpleNamespace(backend="remote", is_remote=True, turn_key_ttl_seconds=1200, datasource_enabled=False,
                                needs_turn_key_id=False),
    )
    monkeypatch.setattr(
        responses, "get_user_settings",
        lambda scope: SimpleNamespace(
            resolved_router_provider=Provider.MINDS_CLOUD,
            resolved_router_model="kimi",
            resolved_gate_model="mindshub_air",
            hub_workspace_id="",
        ),
    )
    minted = {}

    async def fake_mint(*, org_id, user_id, correlation_id, settings, workspace_id=None, coding_model=None, zdr_blocked=frozenset()):
        minted["workspace_id"] = workspace_id
        return producer.TurnLlm(
            block={"provider": "minds-cloud", "api_key": "mdb_test", "base_url": "http://gw/v1"},
            turn_key_id=None, ttl_seconds=1200,
        )

    monkeypatch.setattr(producer, "mint_turn_llm", fake_mint)

    await handler._router_binding()

    assert minted["workspace_id"] is None


@pytest.mark.asyncio
async def test_router_binding_passes_the_zdr_blocked_set_to_the_mint(monkeypatch):
    import cowork.handlers.responses as responses
    import cowork.turnqueue.producer as producer
    from cowork.common.settings.user_settings import Provider

    handler = _routing_handler(monkeypatch)
    monkeypatch.setattr(
        responses, "TurnQueueSettings",
        lambda: SimpleNamespace(backend="remote", is_remote=True, turn_key_ttl_seconds=1200, datasource_enabled=False,
                                needs_turn_key_id=False),
    )
    monkeypatch.setattr(
        responses, "get_user_settings",
        lambda scope: SimpleNamespace(
            resolved_router_provider=Provider.MINDS_CLOUD,
            resolved_router_model="kimi",
            resolved_gate_model="mindshub_air",
            hub_workspace_id="",
        ),
    )
    blocked = frozenset({"sonnet"})
    monkeypatch.setattr(producer, "turn_zdr_blocked", lambda settings, org_id: blocked)
    monkeypatch.setattr(producer, "turn_coding_model", lambda settings, org_id=None, zdr=None: "kimi" if zdr is blocked else None)
    minted = {}

    async def fake_mint(*, org_id, user_id, correlation_id, settings, workspace_id=None, coding_model=None, zdr_blocked=frozenset()):
        minted.update(coding_model=coding_model, zdr_blocked=zdr_blocked)
        return producer.TurnLlm(
            block={"provider": "minds-cloud", "api_key": "mdb_test", "base_url": "http://gw/v1"},
            turn_key_id=None, ttl_seconds=1200,
        )

    monkeypatch.setattr(producer, "mint_turn_llm", fake_mint)

    await handler._router_binding()

    assert minted == {"coding_model": "kimi", "zdr_blocked": blocked}


@pytest.mark.asyncio
async def test_router_binding_hands_the_key_prefix_to_the_turn_when_datasources_are_on(monkeypatch):
    """With the flag on the gate's mint returns the prefix as well, and the turn
    context carries it; dropping it would fail every hosted datasource turn."""
    from unittest.mock import AsyncMock

    import cowork.handlers.responses as responses
    import cowork.turnqueue.producer as producer
    from cowork.common.settings.user_settings import Provider

    handler = _routing_handler(monkeypatch)
    monkeypatch.setattr(
        responses, "TurnQueueSettings",
        lambda: SimpleNamespace(backend="remote", is_remote=True, turn_key_ttl_seconds=1200, datasource_enabled=True,
                                needs_turn_key_id=True),
    )
    monkeypatch.setattr(
        responses, "get_user_settings",
        lambda scope: SimpleNamespace(
            resolved_router_provider=Provider.MINDS_CLOUD,
            resolved_router_model="kimi",
            resolved_gate_model="mindshub_air",
            hub_workspace_id="ws-picked",
        ),
    )
    block = {"provider": "minds-cloud", "api_key": "mdb_gate.secret", "base_url": "http://gw/v1"}
    minted = {}

    async def fake_mint(*, org_id, user_id, correlation_id, settings, workspace_id=None, coding_model=None, zdr_blocked=frozenset()):
        minted["workspace_id"] = workspace_id
        return producer.TurnLlm(block=block, turn_key_id="mdb_gate", ttl_seconds=6000)

    monkeypatch.setattr(producer, "mint_turn_llm", fake_mint)
    monkeypatch.setattr(producer, "mint_llm_block", AsyncMock(side_effect=AssertionError("minted without the prefix")))

    _, turn_llm = await handler._router_binding()

    assert turn_llm["llm"].block == block
    assert turn_llm["llm"].turn_key_id == "mdb_gate"
    # The producer sizes the job's time limit to the key auth actually minted.
    assert turn_llm["llm"].ttl_seconds == 6000
    # The workspace a person picked binds the key whether or not datasources are on.
    assert minted["workspace_id"] == "ws-picked"


@pytest.mark.asyncio
@pytest.mark.parametrize(("datasource", "custom_api", "prefixed"), [
    ("false", "true", True), ("true", "false", True), ("false", "false", False),
])
async def test_the_gate_mints_a_prefixed_key_when_either_setting_needs_one(monkeypatch, datasource, custom_api, prefixed):
    """Custom API grants bind to the prefix as datasource grants do, so the gate mints it for either."""
    import cowork.handlers.responses as responses
    import cowork.turnqueue.producer as producer
    from cowork.common.settings.user_settings import Provider

    handler = _routing_handler(monkeypatch)
    monkeypatch.setenv("COWORK_TURN_BACKEND", "remote")
    monkeypatch.setenv("COWORK_TURN_DATASOURCE_ENABLED", datasource)
    monkeypatch.setenv("COWORK_TURN_CUSTOM_API_ENABLED", custom_api)
    monkeypatch.setattr(
        responses, "get_user_settings",
        lambda scope: SimpleNamespace(resolved_router_provider=Provider.MINDS_CLOUD, resolved_router_model="kimi",
                                      resolved_gate_model="mindshub_air", hub_workspace_id=""),
    )
    from cowork.turnqueue.auth_keys import MintedTurnKey

    monkeypatch.setattr(producer, "mint_turn_key_details", AsyncMock(
        return_value=MintedTurnKey(key="mdb_gate.secret", prefix="mdb_gate", ttl_seconds=1200)))

    _, turn_llm = await handler._router_binding()

    assert turn_llm["llm"].turn_key_id == ("mdb_gate" if prefixed else None)


@pytest.mark.asyncio
async def test_router_binding_absent_outside_remote_backend(monkeypatch):
    import cowork.handlers.responses as responses

    handler = _routing_handler(monkeypatch)
    monkeypatch.setattr(
        responses, "TurnQueueSettings", lambda: SimpleNamespace(backend="inprocess", is_remote=False)
    )

    assert await handler._router_binding() == (None, None)


@pytest.mark.asyncio
async def test_produce_direct_persists_before_emitting_and_roots_metadata(monkeypatch):
    import json
    from uuid import uuid4 as _uuid4

    import cowork.handlers.responses as responses

    handler = _routing_handler(monkeypatch)
    calls = []
    monkeypatch.setattr(responses, "ScopedSession", lambda session, scope: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(
        responses,
        "ConversationService",
        lambda scoped: SimpleNamespace(
            save_user_message=lambda cid, content, pending=False: calls.append("save_user") or SimpleNamespace(id=_uuid4()),
            save_assistant_turn=lambda cid, text, events, harness=None, tool_rows=None: calls.append("save_assistant"),
        ),
    )

    class _Buffer:
        def __init__(self):
            self.frames = []
            self.closed = None

        async def append(self, kind, record):
            calls.append("emit")
            self.frames.append(record["sse"])

        async def close(self, reason):
            self.closed = reason

    buffer = _Buffer()
    conv_id = _uuid4()
    route = RouteDecision(
        route=DIRECT_CONTEXT, reason="router_direct_response", model="m", text="Hi.",
    )

    await handler._produce_direct(
        lifecycle=responses.TurnLifecycle(),
        conv_id=conv_id,
        original_content="Hello",
        question="Hello",
        route=route,
        buffer=buffer,
        request_id="direct-test",
    )

    assert buffer.closed == "completed"
    # The whole answer is known before the first frame, so it is in the DB
    # before the client can see a completed turn — no pending row needed.
    assert calls.index("save_assistant") < calls.index("emit")
    created = json.loads(buffer.frames[0].split("data: ", 1)[1])
    assert created["conversation_id"] == str(conv_id)
    assert created["harness"] == "cowork-direct"
    for frame in buffer.frames:
        assert frame.endswith("\n\n") and "\\n" not in frame


@pytest.mark.asyncio
async def test_produce_direct_answers_a_full_pool_with_a_timed_retry(monkeypatch):
    """A direct answer that cannot be saved because the pool freed no
    connection in time ends with server_busy and the wait, not anton_error."""
    import json
    from uuid import uuid4 as _uuid4

    import cowork.handlers.responses as responses
    from cowork.db.units import DatabaseBusy

    handler = _routing_handler(monkeypatch)

    def no_free_connection(*args, **kwargs):
        raise DatabaseBusy("no database connection freed within POOL_TIMEOUT")

    monkeypatch.setattr(
        responses,
        "ConversationService",
        lambda scoped: SimpleNamespace(save_user_message=no_free_connection),
    )

    class _Buffer:
        def __init__(self):
            self.frames = []
            self.closed = None
            self.is_closed = False

        async def append(self, kind, record):
            self.frames.append(record["sse"])

        async def close(self, reason):
            self.closed = reason
            self.is_closed = True

    buffer = _Buffer()

    await handler._produce_direct(
        lifecycle=responses.TurnLifecycle(),
        conv_id=_uuid4(),
        original_content="Hello",
        question="Hello",
        route=RouteDecision(route=DIRECT_CONTEXT, reason="router_direct_response", model="m", text="Hi."),
        buffer=buffer,
        request_id="direct-test",
    )

    assert buffer.closed == "error"
    (frame,) = buffer.frames
    payload = json.loads(frame.split("data: ", 1)[1])
    assert payload["code"] == "server_busy"
    assert payload["error"] == "Cowork is busy. Try again in about 5 seconds."
    assert payload["retry_after"] == 5
    assert payload["retry_at"].endswith("Z")


@pytest.mark.asyncio
async def test_streaming_direct_response_registers_its_shared_redis_buffer(monkeypatch):
    import asyncio
    from uuid import UUID
    import fakeredis.aioredis

    import cowork.handlers.responses as responses
    from cowork.streaming import buffer as buffer_mod, cancellation, turn_claim, turn_index
    from cowork.streaming.registry import RunRegistry

    handler = _routing_handler(monkeypatch)
    handler.scope = SimpleNamespace(org_id="org-1", user_id="user-1")
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    for module in (buffer_mod, cancellation, turn_claim, turn_index):
        monkeypatch.setattr(module, "get_redis", lambda: redis)
    monkeypatch.setenv("COWORK_STREAM_BACKEND", "redis")
    runs = RunRegistry()
    monkeypatch.setattr(responses, "registry", runs)

    async def held_producer(**kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr(handler, "_produce_direct", held_producer)
    conversation_id = UUID("d27d3533-2e4e-4021-bb5a-6e238245974c")

    await handler._handle_direct_response(
        request=SimpleNamespace(stream=True),
        conversation_id=conversation_id,
        turn_id=3,
        original_content="Hello",
        question="Hello",
        route=RouteDecision(
            route=DIRECT_CONTEXT,
            reason="router_direct_response",
            model="m",
            text="Hi.",
        ),
    )

    try:
        recorded = await turn_index.get_turn(str(conversation_id))
        assert recorded.turn_id == 3
        assert recorded.run_id == handler.last_run_handle.run_id
        assert recorded.correlation_id == handler.last_run_handle.lifecycle.identity.correlation_id
        assert recorded.org_id == "org-1"
        assert recorded.user_id == "user-1"
    finally:
        await asyncio.sleep(0)  # start the bounded producer before shutdown
        await runs.shutdown()


# --- a direct answer's figure sources ------------------------------------------

_OVERTIME_QUESTION = "What does an hour of overtime cost over 2 shifts?"
_OVERTIME_ANSWER = "About $30 an hour, so $60 over 2 shifts."


def _saving_conversation_service(monkeypatch, saved: dict):
    from uuid import uuid4 as _uuid4

    import cowork.handlers.responses as responses

    def save_assistant_turn(cid, text, events, harness=None, tool_rows=None):
        saved["events"] = events
        return SimpleNamespace(id=_uuid4())

    monkeypatch.setattr(
        responses,
        "ConversationService",
        lambda scoped: SimpleNamespace(
            save_user_message=lambda cid, content, pending=False: SimpleNamespace(id=_uuid4()),
            save_assistant_turn=save_assistant_turn,
        ),
    )


class _DirectBuffer:
    def __init__(self):
        self.frames = []
        self.closed = None
        self.is_closed = False

    async def append(self, kind, record):
        self.frames.append(record["sse"])

    async def close(self, reason):
        self.closed = reason
        self.is_closed = True

    def events(self) -> list[dict]:
        import json

        return [json.loads(frame.split("data: ", 1)[1]) for frame in self.frames]


def _reading_earlier_answers(monkeypatch, *answers) -> list[tuple]:
    """Replace the earlier answers' read with one that finds ``answers``, and
    return the (conversation_id, scope) of each read it is asked for."""
    import cowork.handlers.responses as responses

    reads: list[tuple] = []

    async def read_earlier_answers(*, conversation_id, scope):
        reads.append((conversation_id, scope))
        return answers

    monkeypatch.setattr(responses, "read_earlier_answers", read_earlier_answers)
    return reads


async def _produce_direct_answer(
    monkeypatch, *, text: str, saved: dict, conv_id=None, handler: ResponsesHandler | None = None,
) -> _DirectBuffer:
    from uuid import uuid4 as _uuid4

    import cowork.handlers.responses as responses

    handler = handler or _routing_handler(monkeypatch)
    _saving_conversation_service(monkeypatch, saved)
    buffer = _DirectBuffer()
    await handler._produce_direct(
        lifecycle=responses.TurnLifecycle(),
        conv_id=conv_id or _uuid4(),
        original_content=_OVERTIME_QUESTION,
        question=_OVERTIME_QUESTION,
        route=RouteDecision(route=DIRECT_CONTEXT, reason="router_direct_response", model="m", text=text),
        buffer=buffer,
        request_id="direct-test",
    )
    return buffer


@pytest.mark.asyncio
async def test_a_direct_answer_carries_its_figure_sources_live_and_saved(monkeypatch):
    saved: dict = {}
    _reading_earlier_answers(monkeypatch)

    buffer = await _produce_direct_answer(monkeypatch, text=_OVERTIME_ANSWER, saved=saved)

    events = buffer.events()
    assert [e["type"] for e in events] == [
        "response.created", "response.output_text.delta", "response.memory_read", "response.figure_sources",
        "response.completed",
    ]
    assert [e["sequence_number"] for e in events] == [1, 2, 3, 4, 5]
    sources = events[3]
    assert sources["item_id"] == events[1]["item_id"]
    assert sources["steps"] == []
    assert {f["text"]: f["origin"] for f in sources["figures"]} == {"$30": "none", "$60": "none", "2": "question"}
    assert [e["type"] for e in saved["events"]] == [
        "response.output_text.delta", "response.memory_read", "response.figure_sources", "response.completed",
    ]
    assert saved["events"][2] == sources
    assert buffer.closed == "completed"


@pytest.mark.asyncio
async def test_a_direct_answer_without_figures_streams_as_before(monkeypatch):
    saved: dict = {}

    buffer = await _produce_direct_answer(monkeypatch, text="Hi.", saved=saved)

    events = buffer.events()
    assert [e["type"] for e in events] == [
        "response.created", "response.output_text.delta", "response.memory_read", "response.completed",
    ]
    assert [e["sequence_number"] for e in events] == [1, 2, 3, 4]
    assert [e["type"] for e in saved["events"]] == [
        "response.output_text.delta", "response.memory_read", "response.completed",
    ]
    # It runs no agent, so it reads no learned memory.
    assert events[2] == {"type": "response.memory_read", "sequence_number": 3, "read": False, "entries": 0}


@pytest.mark.asyncio
async def test_a_matcher_failure_leaves_the_direct_answer_whole(monkeypatch, caplog):
    import cowork.harnesses.anton_harness.stream_formatter as formatter

    def broken(**_kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(formatter, "find_figure_sources", broken)
    _reading_earlier_answers(monkeypatch)
    saved: dict = {}

    buffer = await _produce_direct_answer(monkeypatch, text=_OVERTIME_ANSWER, saved=saved)

    assert [e["type"] for e in buffer.events()] == [
        "response.created", "response.output_text.delta", "response.memory_read", "response.completed",
    ]
    assert buffer.closed == "completed"
    assert [r for r in caplog.records if r.name == formatter.logger.name and r.levelname == "ERROR"]


@pytest.mark.asyncio
async def test_a_non_streaming_direct_answer_returns_and_saves_its_figure_sources(monkeypatch):
    from uuid import uuid4 as _uuid4

    handler = _routing_handler(monkeypatch)
    saved: dict = {}
    _saving_conversation_service(monkeypatch, saved)
    _reading_earlier_answers(monkeypatch)

    response = await handler._handle_direct_response(
        request=SimpleNamespace(stream=False),
        conversation_id=_uuid4(),
        turn_id=1,
        original_content=_OVERTIME_QUESTION,
        question=_OVERTIME_QUESTION,
        route=RouteDecision(route=DIRECT_CONTEXT, reason="router_direct_response", model="m", text=_OVERTIME_ANSWER),
    )

    [output] = response.model_dump(mode="json")["output"]
    assert {f["text"]: f["origin"] for f in output["figure_sources"]["figures"]} == {
        "$30": "none", "$60": "none", "2": "question",
    }
    [saved_sources] = [e for e in saved["events"] if e["type"] == "response.figure_sources"]
    assert saved_sources["figures"] == output["figure_sources"]["figures"]
    # The order a streamed direct answer sends them in.
    assert [e["type"] for e in saved["events"]] == [
        "response.output_text.delta", "response.memory_read", "response.figure_sources", "response.completed",
    ]
    assert [e for e in saved["events"] if e["type"] == "response.memory_read"] == [
        {"type": "response.memory_read", "read": False, "entries": 0}
    ]


def _overtime_earlier_answer():
    """An earlier answer that read the overtime rate, $30, from a step."""
    from cowork.schemas.figure_sources import EarlierAnswer, Figure, FigureOrigin

    return EarlierAnswer(figures=[Figure(start=0, end=3, text="$30", origin=FigureOrigin.step)])


@pytest.mark.asyncio
async def test_a_direct_answer_marks_a_figure_an_earlier_answer_gave(monkeypatch):
    from uuid import uuid4 as _uuid4

    handler = _routing_handler(monkeypatch)
    conv_id = _uuid4()
    reads = _reading_earlier_answers(monkeypatch, _overtime_earlier_answer())
    saved: dict = {}

    buffer = await _produce_direct_answer(
        monkeypatch, text=_OVERTIME_ANSWER, saved=saved, conv_id=conv_id, handler=handler,
    )

    [live] = [e for e in buffer.events() if e["type"] == "response.figure_sources"]
    assert {f["text"]: f["origin"] for f in live["figures"]} == {
        "$30": "earlier_answer", "$60": "none", "2": "question",
    }
    assert [f["sources"] for f in live["figures"]] == [[], [], []]
    assert live["steps"] == []
    [persisted] = [e for e in saved["events"] if e["type"] == "response.figure_sources"]
    assert persisted == live
    assert reads == [(conv_id, handler.scope)]


@pytest.mark.asyncio
async def test_a_non_streaming_direct_answer_marks_a_figure_an_earlier_answer_gave(monkeypatch):
    from uuid import uuid4 as _uuid4

    handler = _routing_handler(monkeypatch)
    conv_id = _uuid4()
    saved: dict = {}
    _saving_conversation_service(monkeypatch, saved)
    reads = _reading_earlier_answers(monkeypatch, _overtime_earlier_answer())

    response = await handler._handle_direct_response(
        request=SimpleNamespace(stream=False),
        conversation_id=conv_id,
        turn_id=1,
        original_content=_OVERTIME_QUESTION,
        question=_OVERTIME_QUESTION,
        route=RouteDecision(route=DIRECT_CONTEXT, reason="router_direct_response", model="m", text=_OVERTIME_ANSWER),
    )

    [output] = response.model_dump(mode="json")["output"]
    assert {f["text"]: f["origin"] for f in output["figure_sources"]["figures"]} == {
        "$30": "earlier_answer", "$60": "none", "2": "question",
    }
    [persisted] = [e for e in saved["events"] if e["type"] == "response.figure_sources"]
    assert persisted["figures"] == output["figure_sources"]["figures"]
    assert reads == [(conv_id, handler.scope)]


@pytest.mark.asyncio
async def test_a_direct_answer_checks_for_figures_off_the_event_loop(monkeypatch):
    """The figure check parses the whole answer, which takes tens of
    milliseconds on a long one, so it runs in a worker thread, as the
    matching does: every other request waits on the loop."""
    import threading

    import cowork.handlers.responses as responses

    checked_on: list[int] = []
    real_has_figures = responses.has_figures

    def recording_has_figures(answer):
        checked_on.append(threading.get_ident())
        return real_has_figures(answer)

    monkeypatch.setattr(responses, "has_figures", recording_has_figures)
    _reading_earlier_answers(monkeypatch)

    await _produce_direct_answer(monkeypatch, text=_OVERTIME_ANSWER, saved={})

    loop_thread = threading.get_ident()
    assert len(checked_on) == 1
    assert checked_on[0] != loop_thread


@pytest.mark.asyncio
async def test_a_direct_answer_without_figures_reads_no_earlier_answers(monkeypatch):
    from uuid import uuid4 as _uuid4

    reads = _reading_earlier_answers(monkeypatch, _overtime_earlier_answer())
    saved: dict = {}

    await _produce_direct_answer(monkeypatch, text="Hi.", saved=saved)
    response = await _routing_handler(monkeypatch)._handle_direct_response(
        request=SimpleNamespace(stream=False),
        conversation_id=_uuid4(),
        turn_id=1,
        original_content="Hello",
        question="Hello",
        route=RouteDecision(route=DIRECT_CONTEXT, reason="router_direct_response", model="m", text="Hi."),
    )

    assert reads == []
    assert response.model_dump(mode="json")["output"][0].get("figure_sources") is None


# --- history view: tool rows become markers, not holes (ENG-1851) -----------


def test_text_history_keeps_tool_rows_as_markers():
    """Persisted tool block-rows reach the gate as one-line markers.

    Before, any list-shaped content was dropped, so the gate saw a transcript
    with the work removed — an answer that came from a live query looked like
    something it could restate from context.
    """
    from cowork.handlers.response_routing import _text_history

    history = [
        {"role": "user", "content": "what was last month's revenue?"},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t1", "name": "scratchpad",
             "input": {"code": "select sum(amount) ..."}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "482913.44"},
        ]},
        {"role": "assistant", "content": "Last month's revenue was $482,913.44."},
        {"role": "user", "content": "and the month before?"},
    ]

    seen = _text_history(history)

    assert [m["role"] for m in seen] == ["user", "assistant", "user", "assistant", "user"]
    assert seen[1]["content"] == "[ran tool: scratchpad]"
    assert seen[2]["content"] == "[tool output omitted]"
    # The payload never travels: the gate learns that work happened, not what it produced.
    assert "482913.44" not in seen[1]["content"] + seen[2]["content"]
    assert "select sum" not in seen[1]["content"]


def test_text_history_flattens_mixed_text_and_tool_blocks():
    from cowork.handlers.response_routing import _text_history

    seen = _text_history([
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "Checking now."},
            {"type": "tool_use", "id": "t1", "name": "web_search", "input": {}},
        ]},
    ])

    assert seen[1]["content"] == "Checking now.\n[ran tool: web_search]"


def test_text_history_drops_rows_with_nothing_sayable():
    from cowork.handlers.response_routing import _text_history

    seen = _text_history([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "unknown_block"}]},
        {"role": "assistant", "content": 42},
        {"role": "system", "content": "not for the gate"},
    ])

    assert seen == [{"role": "user", "content": "hi"}]


def test_gate_sees_persisted_tool_rows_end_to_end():
    """Pin the coupling to the persistence shape: rows exactly as
    `save_assistant_turn` writes them, through `to_openai_message` (what
    `_route_request` calls), reach the gate with markers intact."""
    from uuid import uuid4

    from cowork.models.message_event import MessageEvent  # noqa: F401 — resolves the ORM relationship
    from cowork.models.message import Message
    from cowork.handlers.response_routing import _text_history
    from cowork.schemas.responses import Role

    cid = uuid4()
    rows = [
        Message(conversation_id=cid, role=Role.user, content="pull the sales table"),
        Message(conversation_id=cid, role=Role.assistant, content=[
            {"type": "tool_use", "id": "t1", "name": "scratchpad", "input": {"code": "..."}},
        ]),
        Message(conversation_id=cid, role=Role.user, content=[
            {"type": "tool_result", "tool_use_id": "t1", "content": "rows: 1204"},
        ]),
        Message(conversation_id=cid, role=Role.assistant, content="Pulled 1,204 rows."),
    ]

    history = [
        m.to_openai_message().model_dump()
        for m in rows
        if m.role in {Role.user, Role.assistant}
    ]
    seen = _text_history(history)

    assert len(seen) == len(rows)
    assert seen[1]["content"] == "[ran tool: scratchpad]"
    assert seen[2]["content"] == "[tool output omitted]"


# --- attribution survives a failed gate call --------------------------------


@pytest.mark.asyncio
async def test_router_unavailable_keeps_model_attribution(monkeypatch):
    """A provider error (e.g. a 402 on a paid router pick) still fails open,
    and the decision names the model that failed so the trace is diagnosable."""
    import cowork.handlers.response_routing as routing

    class _Boom:
        router_model = "opus"

        def __init__(self):
            self.router_provider = self

        async def stream(self, **kwargs):
            raise RuntimeError("402 wallet_empty")
            yield  # unreachable; makes this an async generator, like the real provider

    monkeypatch.setattr(
        routing,
        "get_user_settings",
        lambda: SimpleNamespace(resolved_router_provider=_Provider(), resolved_gate_model="opus"),
    )
    monkeypatch.setattr(routing, "build_llm_client", lambda **kwargs: _Boom())

    decision = await decide_route(
        history=[{"role": "user", "content": "Hello"}],
        has_non_text_input=False,
        has_attachments=False,
    )

    assert decision.route == DELEGATED_AGENTIC
    assert decision.reason == "router_unavailable"
    assert decision.fallback is True
    assert decision.provider == "minds_cloud"
    assert decision.model == "opus"


# --- a failed gate call names its error in the log --------------------------


def _router_on_an_endpoint_answering(monkeypatch, status: int, error: dict):
    """A real anton router provider whose endpoint answers every request with
    ``status`` and ``{"error": error}``. The answer comes through the openai
    SDK's own HTTP layer, so the SDK builds the error the gate catches."""
    import httpx
    import openai
    from anton.core.llm.openai import OpenAIProvider

    real_client = openai.AsyncOpenAI

    def _client(**kwargs):
        transport = httpx.MockTransport(
            lambda request: httpx.Response(status, json={"error": error})
        )
        # anton hands the SDK its own http_client; the mock transport replaces it.
        return real_client(
            **{**kwargs, "http_client": httpx.AsyncClient(transport=transport), "max_retries": 0}
        )

    monkeypatch.setattr(openai, "AsyncOpenAI", _client)
    return OpenAIProvider(api_key="sk-router-key", base_url="https://api.openai.com/v1")


async def _route_on(provider):
    return await decide_route(
        history=[{"role": "user", "content": "What is a bar chart good for?"}],
        has_non_text_input=False,
        has_attachments=False,
        binding=RouterBinding(provider=provider, model="gpt-6-luna", label="openai_compatible"),
    )


def _gate_warnings(caplog):
    import logging

    return [
        r for r in caplog.records
        if r.name == "cowork.handlers.response_routing" and r.levelno == logging.WARNING
    ]


@pytest.mark.asyncio
async def test_router_unavailable_logs_the_refusal_without_its_message(
    monkeypatch, caplog, owned_logger, router_wire_budget,
):
    """OpenAI refuses the gate's function tool on chat completions when the
    router model reasons. The failure line names that refusal by class and
    status. Provider text can quote the request or echo a credential."""
    import logging

    from anton.core.llm import provider as anton_provider

    echoed_key = "sk-test-a1b2c3d4e5f6"
    message = (
        "Function tools with reasoning_effort are not supported for gpt-6-luna in "
        "/v1/chat/completions. To use function tools, use /v1/responses or set "
        f"reasoning_effort to 'none'. Key: {echoed_key}"
    )
    provider = _router_on_an_endpoint_answering(monkeypatch, 400, {
        "message": message,
        "type": "invalid_request_error",
        "param": "reasoning_effort",
        "code": None,
    })

    logged = owned_logger("cowork.handlers.response_routing", level=logging.WARNING)
    try:
        decision = await _route_on(provider)
    finally:
        await provider.aclose()

    # Nothing about the error rides on the decision, which feeds trace metadata.
    assert decision == RouteDecision(
        route=DELEGATED_AGENTIC,
        reason="router_unavailable",
        provider="openai_compatible",
        model="gpt-6-luna",
        fallback=True,
    )
    (record,) = _gate_warnings(caplog)
    expected_error = (
        "RequestRefusedError" if hasattr(anton_provider, "RequestRefusedError") else "BadRequestError"
    )
    assert (record.event, record.reason) == ("router_call_failed", "router_unavailable")
    assert (record.error_type, record.status_code) == (expected_error, 400)
    assert record.exc_info is None
    # The serialized line, as the server writes it, keeps the class and status
    # and none of the provider's text.
    output = logged.output()
    assert_log_fields(
        output,
        event="router_call_failed",
        reason="router_unavailable",
        provider="openai_compatible",
        error_type=expected_error,
        status_code=400,
    )
    assert "%s" not in output
    assert echoed_key not in output
    assert "Function tools" not in output
    assert "invalid_request_error" not in output


@pytest.mark.asyncio
async def test_router_unavailable_keeps_only_status_under_a_status_bearing_wrapper(monkeypatch, caplog):
    """A wrapper can retain HTTP status while its cause holds private body fields."""
    import logging

    import httpx
    import openai

    from cowork.handlers import response_routing as routing

    class RequestRefusedError(Exception):
        status_code = 400
        code = "parameter_refused"

    secret = "sk-test-provider-message"
    sdk_error = openai.BadRequestError(
        f"Function tools with reasoning_effort are not supported. Key: {secret}",
        response=httpx.Response(
            400, request=httpx.Request("POST", "https://example.com/v1/chat/completions")
        ),
        body={
            "type": secret + "-type",
            "code": secret + "-code",
            "param": secret + "-param",
        },
    )

    async def failed_gate(*args, **kwargs):
        raise RequestRefusedError(f"Refused request: {secret}") from sdk_error

    monkeypatch.setattr(routing, "_gate", failed_gate)
    with caplog.at_level(logging.WARNING, logger="cowork.handlers.response_routing"):
        decision = await _route_on(None)

    assert decision.reason == "router_unavailable"
    (record,) = _gate_warnings(caplog)
    assert (record.event, record.error_type, record.status_code) == (
        "router_call_failed", "RequestRefusedError", 400
    )
    assert secret not in repr(record.__dict__)
    assert record.args == ()
    assert record.exc_info is None


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [True, 99, 600, "400", "private_status_marker", None])
async def test_router_unavailable_drops_arbitrary_status_and_provider_body_fields(monkeypatch, caplog, status):
    import logging

    import httpx
    import openai

    from cowork.handlers import response_routing as routing

    private = "router_private_request_marker"
    error = openai.BadRequestError(
        private,
        response=httpx.Response(400, request=httpx.Request("POST", "https://example.com/" + private)),
        body={"type": private, "code": private, "param": private},
    )
    error.status_code = status

    async def failed_gate(*args, **kwargs):
        raise error

    monkeypatch.setattr(routing, "_gate", failed_gate)
    with caplog.at_level(logging.WARNING, logger=routing.__name__):
        decision = await _route_on(None)

    assert decision.reason == "router_unavailable"
    assert decision.fallback is True
    (record,) = _gate_warnings(caplog)
    assert (record.event, record.error_type, record.status_code) == (
        "router_call_failed", "BadRequestError", None
    )
    assert record.args == ()
    assert record.exc_info is None
    assert private not in repr(record.__dict__)
    assert "private_status_marker" not in repr(record.__dict__)
    assert error.status_code == status
    assert error.body == {"type": private, "code": private, "param": private}


@pytest.mark.asyncio
async def test_router_unavailable_logs_the_status_under_antons_own_error(
    monkeypatch, caplog, router_wire_budget,
):
    """anton raises its own error from the SDK's for the statuses it names, so
    the line reads only the status from that cause. Here,
    an Azure deployment that doesn't exist."""
    import logging

    provider = _router_on_an_endpoint_answering(monkeypatch, 404, {
        "code": "DeploymentNotFound",
        "message": "The API deployment for this resource does not exist.",
    })

    try:
        with caplog.at_level(logging.WARNING, logger="cowork.handlers.response_routing"):
            decision = await _route_on(provider)
    finally:
        await provider.aclose()

    assert decision.reason == "router_unavailable"
    (record,) = _gate_warnings(caplog)
    assert record.error_type != "NotFoundError"  # the class is anton's, not the SDK's
    assert record.status_code == 404
    assert "DeploymentNotFound" not in repr(record.__dict__)
    assert "does not exist" not in repr(record.__dict__)


# --- the streamed gate: budget the decision, not the answer (ENG-1851) -------


def _text(t):
    from anton.core.llm.provider import StreamTextDelta
    return StreamTextDelta(text=t)


def _tool():
    from anton.core.llm.provider import StreamToolUseStart
    return StreamToolUseStart(id="t1", name="delegate")


def _complete(stop_reason="end_turn", tool_calls=()):
    from anton.core.llm.provider import StreamComplete
    return StreamComplete(response=SimpleNamespace(stop_reason=stop_reason, tool_calls=list(tool_calls)))


class _StreamProvider:
    """A provider whose `stream()` replays scripted events, optionally slowly."""

    def __init__(self, events, *, first_delay=0.0, gap=0.0):
        self.events = events
        self.first_delay = first_delay
        self.gap = gap
        self.calls = []
        self.closed = False
        self.read_to_end = False

    async def stream(self, **kwargs):
        import asyncio

        self.calls.append(kwargs)
        try:
            await asyncio.sleep(self.first_delay)
            for i, event in enumerate(self.events):
                if i and self.gap:
                    await asyncio.sleep(self.gap)
                if isinstance(event, BaseException):
                    raise event
                yield event
            self.read_to_end = True
        finally:
            self.closed = True


def _binding(provider):
    return RouterBinding(provider=provider, model="gate-model", label="minds_cloud")


HISTORY = [{"role": "user", "content": "Hello"}]
PREAMBLE = ("Sure — let me pull up last month's revenue for you. I'll query the sales "
            "table, sum the amounts, and format the result nicely.")


@pytest.mark.asyncio
async def test_gate_streams_with_the_delegate_tool_and_bounded_output():
    from cowork.handlers.response_routing import _DIRECT_MAX_TOKENS, _gate

    provider = _StreamProvider([_tool()])
    await _gate(_binding(provider), history=HISTORY)

    (call,) = provider.calls
    assert call["model"] == "gate-model"
    assert [t["name"] for t in call["tools"]] == ["delegate"]
    assert call["max_tokens"] == _DIRECT_MAX_TOKENS
    assert call["messages"] == HISTORY


@pytest.mark.asyncio
async def test_gate_delegates_on_a_tool_call_and_closes_the_stream():
    from cowork.handlers.response_routing import _gate

    provider = _StreamProvider([_tool(), _text("never read")])
    assert await _gate(_binding(provider), history=HISTORY) is None
    assert provider.closed


@pytest.mark.asyncio
async def test_gate_returns_the_answer_once_the_stream_ends():
    from cowork.handlers.response_routing import _gate

    provider = _StreamProvider([_text("Hi "), _text("there."), _complete()])
    assert await _gate(_binding(provider), history=HISTORY) == "Hi there."


@pytest.mark.asyncio
async def test_gate_delegates_an_empty_or_truncated_answer():
    from cowork.handlers.response_routing import _gate

    assert await _gate(_binding(_StreamProvider([_text("  "), _complete()])), history=HISTORY) is None
    assert await _gate(_binding(_StreamProvider([_complete()])), history=HISTORY) is None
    assert await _gate(_binding(_StreamProvider([])), history=HISTORY) is None
    assert await _gate(_binding(_StreamProvider([_text("I can't")])), history=HISTORY) is None
    truncated = _StreamProvider([_text("a long answer that"), _complete("max_tokens")])
    assert await _gate(_binding(truncated), history=HISTORY) is None


@pytest.mark.asyncio
async def test_gate_delegates_on_a_tool_call_reported_only_on_the_completed_response():
    """A provider that fills a tool call's id/name across deltas never emits the
    Start (anton's chat-completions branch emits it only when the first delta
    carries both), so the completed response is checked too — otherwise the gate
    answers a turn the model meant to delegate."""
    from cowork.handlers.response_routing import _gate

    provider = _StreamProvider([_text("Let me look that up."), _complete(tool_calls=[{"name": "delegate"}])])
    assert await _gate(_binding(provider), history=HISTORY) is None


@pytest.mark.asyncio
async def test_gate_budget_bounds_the_first_event_not_the_generation(monkeypatch):
    """The decision is the first event, so a delegate call exits inside the
    first-event budget however long a whole answer would have taken — the
    property the buffered gate lacked."""
    import cowork.handlers.response_routing as routing

    monkeypatch.setattr(routing, "_GATE_FIRST_EVENT_SECONDS", 0.05)
    monkeypatch.setattr(routing, "_GATE_IDLE_SECONDS", 1.0)

    # Five chunks 0.03s apart: ~0.15s total, three times the first-event budget.
    slow_answer = _StreamProvider([_text("a"), _text("b"), _text("c"), _text("d"), _complete()], gap=0.03)
    assert await routing._gate(_binding(slow_answer), history=HISTORY) == "abcd"

    late_start = _StreamProvider([_tool()], first_delay=0.2)
    with pytest.raises(TimeoutError):
        await routing._gate(_binding(late_start), history=HISTORY)
    assert late_start.closed


@pytest.mark.asyncio
async def test_gate_total_budget_bounds_a_trickling_stream(monkeypatch):
    """`decide_route` runs before any SSE exists, so it blocks the client's POST.
    Per-event budgets alone cannot bound that: a stream that trickles inside the
    idle window runs arbitrarily long."""
    import asyncio

    import cowork.handlers.response_routing as routing

    monkeypatch.setattr(routing, "_GATE_FIRST_EVENT_SECONDS", 1.0)
    monkeypatch.setattr(routing, "_GATE_IDLE_SECONDS", 1.0)
    monkeypatch.setattr(routing, "_GATE_TOTAL_SECONDS", 0.12)

    #每 chunk well inside the idle bound, but sixteen of them overrun the total.
    trickle = _StreamProvider([_text(f"w{i} ") for i in range(16)] + [_complete()], gap=0.03)
    started = asyncio.get_running_loop().time()
    with pytest.raises(TimeoutError):
        await routing._gate(_binding(trickle), history=HISTORY)
    assert asyncio.get_running_loop().time() - started < 0.5
    assert trickle.closed


@pytest.mark.asyncio
async def test_gate_total_budget_survives_events_that_decide_nothing(monkeypatch):
    """An event that is neither text, tool call nor completion must not re-arm
    the idle window forever."""
    import cowork.handlers.response_routing as routing
    from anton.core.llm.provider import StreamReasoningDelta

    monkeypatch.setattr(routing, "_GATE_IDLE_SECONDS", 1.0)
    monkeypatch.setattr(routing, "_GATE_TOTAL_SECONDS", 0.12)

    noise = _StreamProvider([StreamReasoningDelta(text="thinking") for _ in range(16)], gap=0.03)
    with pytest.raises(TimeoutError):
        await routing._gate(_binding(noise), history=HISTORY)


# --- usage log: a delegated gate stream is read to its end, off the decision path


def _usage_log(monkeypatch, enabled):
    import cowork.handlers.response_routing as routing

    monkeypatch.setattr(routing, "get_app_settings", lambda: SimpleNamespace(usage_log=enabled))


async def _drained():
    import asyncio

    import cowork.handlers.response_routing as routing

    await asyncio.gather(*routing._drain_tasks)


@pytest.mark.asyncio
async def test_gate_cuts_a_delegated_stream_when_the_usage_log_is_off(monkeypatch):
    import cowork.handlers.response_routing as routing

    _usage_log(monkeypatch, False)
    provider = _StreamProvider([_tool(), _text("args"), _complete()])
    assert await routing._gate(_binding(provider), history=HISTORY) is None
    assert provider.closed
    assert not provider.read_to_end
    assert not routing._drain_tasks


@pytest.mark.asyncio
async def test_gate_reads_a_delegated_stream_to_its_end_when_the_usage_log_is_on(monkeypatch):
    """The provider records a call's usage from its last event, so the stream is
    read to the end, but only after the decision is already returned."""
    import cowork.handlers.response_routing as routing

    _usage_log(monkeypatch, True)
    provider = _StreamProvider([_tool(), _text("args"), _complete()], gap=0.05)
    assert await routing._gate(_binding(provider), history=HISTORY) is None
    assert not provider.read_to_end

    await _drained()
    assert provider.read_to_end
    assert provider.closed


@pytest.mark.asyncio
async def test_gate_drain_stops_at_the_gate_deadline(monkeypatch, caplog):
    import cowork.handlers.response_routing as routing

    _usage_log(monkeypatch, True)
    monkeypatch.setattr(routing, "_GATE_TOTAL_SECONDS", 0.1)
    stuck = _StreamProvider([_tool(), _text("args"), _complete()], gap=1.0)
    with caplog.at_level("INFO", logger=routing.__name__):
        assert await routing._gate(_binding(stuck), history=HISTORY) is None
        await _drained()

    assert stuck.closed
    assert not stuck.read_to_end
    assert any("usage_drain_timeout" in r.getMessage() and "model=gate-model" in r.getMessage()
               for r in caplog.records)


@pytest.mark.asyncio
async def test_gate_drain_failure_logs_the_error_class_not_its_text(monkeypatch, caplog):
    import logging

    import httpx
    import openai
    from anton.core.llm.tracing import TraceContext, reset_trace_context, set_trace_context

    import cowork.handlers.response_routing as routing

    _usage_log(monkeypatch, True)
    private = "drain_private_request_marker"
    error = openai.APIStatusError(
        private,
        response=httpx.Response(529, request=httpx.Request("POST", "https://example.com/" + private)),
        body={"message": private},
    )
    failing = _StreamProvider([_tool(), error])
    token = set_trace_context(TraceContext(session_id="conv-17"))
    try:
        with caplog.at_level(logging.WARNING, logger=routing.__name__):
            assert await routing._gate(_binding(failing), history=HISTORY) is None
            await _drained()
    finally:
        reset_trace_context(token)

    (record,) = _gate_warnings(caplog)
    assert record.getMessage() == (
        "[gate] usage_drain_failed conversation=conv-17 model=gate-model "
        "error=APIStatusError status=529")
    assert record.exc_info is None
    assert private not in repr(record.__dict__)


# --- Done-when #5: the two paths can never both answer -----------------------


@pytest.mark.asyncio
async def test_a_preamble_before_a_tool_call_delegates_and_says_nothing(monkeypatch):
    """The gate returns nothing until its stream ends, so a model that talks
    before delegating cannot have already spoken to the user.

    `handle()` returns a direct answer without ever building the harness, so a
    committed preamble would abandon the request: the user is told the work is
    coming and no agent ever runs."""
    import cowork.handlers.response_routing as routing

    chunks = [_text(PREAMBLE[i:i + 20]) for i in range(0, len(PREAMBLE), 20)]
    provider = _StreamProvider(chunks + [_tool()])
    monkeypatch.setattr(
        routing,
        "get_user_settings",
        lambda: SimpleNamespace(resolved_router_provider=_Provider(), resolved_gate_model="router-model"),
    )
    monkeypatch.setattr(routing, "build_llm_client", lambda **kwargs: SimpleNamespace(router_provider=provider))

    decision = await decide_route(
        history=HISTORY, has_non_text_input=False, has_attachments=False, has_disabled_connections=False,
    )

    assert len(PREAMBLE) > 120  # long enough that any commit-early rule would have fired
    assert decision.route == DELEGATED_AGENTIC
    assert decision.reason == "router_declined_direct_response"
    assert decision.text == ""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "events, first_delay",
    [
        ([_tool()], 0.0),                                            # delegated outright
        ([_text("preamble"), _tool()], 0.0),                          # delegated after talking
        ([_text("x"), _complete(tool_calls=[{"name": "delegate"}])], 0.0),  # tool only on the response
        ([_text("x"), _complete("max_tokens")], 0.0),                 # overran the output budget
        ([_complete()], 0.0),                                         # said nothing
        ([_text("x"), _complete()], 0.4),                             # missed the budget
    ],
)
async def test_no_delegated_route_ever_carries_text(monkeypatch, events, first_delay):
    """The invariant behind Done-when #5, over every shape that delegates:
    `_handle_direct_response` is reached only for DIRECT_CONTEXT, and only a
    DIRECT_CONTEXT decision carries text — so the gate's answer and Anton's are
    mutually exclusive by construction."""
    import cowork.handlers.response_routing as routing

    monkeypatch.setattr(routing, "_GATE_FIRST_EVENT_SECONDS", 0.05)
    monkeypatch.setattr(
        routing,
        "get_user_settings",
        lambda: SimpleNamespace(resolved_router_provider=_Provider(), resolved_gate_model="router-model"),
    )
    provider = _StreamProvider(events, first_delay=first_delay)
    monkeypatch.setattr(routing, "build_llm_client", lambda **kwargs: SimpleNamespace(router_provider=provider))

    decision = await decide_route(
        history=HISTORY, has_non_text_input=False, has_attachments=False, has_disabled_connections=False,
    )

    assert decision.route == DELEGATED_AGENTIC
    assert decision.text == ""


@pytest.mark.asyncio
async def test_a_direct_decision_carries_the_whole_answer(monkeypatch):
    import cowork.handlers.response_routing as routing

    provider = _StreamProvider([_text("Forty"), _text("-two."), _complete()])
    monkeypatch.setattr(
        routing,
        "get_user_settings",
        lambda: SimpleNamespace(resolved_router_provider=_Provider(), resolved_gate_model="router-model"),
    )
    monkeypatch.setattr(routing, "build_llm_client", lambda **kwargs: SimpleNamespace(router_provider=provider))

    decision = await decide_route(
        history=HISTORY, has_non_text_input=False, has_attachments=False, has_disabled_connections=False,
    )

    assert decision.route == DIRECT_CONTEXT
    assert decision.text == "Forty-two."


# ── ENG-2423: the gate must not ship another company's product ───────────────


def test_foreign_product_matcher_catches_the_observed_prod_failures():
    """The three answers this guard exists for, pasted from prod traces.

    Pasted rather than paraphrased: the Telugu one is the whole argument for
    reading the ANSWER instead of the question, and a hand-typed approximation
    would not prove the matcher survives a non-Latin script around a Latin name.
    """
    from cowork.handlers.response_routing import names_foreign_product

    # trace a2db4f78 — "how do i install this on my pc"
    assert names_foreign_product(
        "If you mean the ChatGPT desktop app:\n- **Windows:** Open Settings"
    ) == "ChatGPT"
    # trace 7249ac36 — "how do i unstall you on my computer"
    assert names_foreign_product(
        "Download it from https://chatgpt.com/download/ and drag it to Trash"
    ) == "chatgpt"
    # trace 4e513218 — Telugu "who made you?", answered in Telugu, brand in Latin
    assert names_foreign_product(
        "కాదు 😊 నన్ను **OpenAI** తయారు చేసింది. కానీ నాతో మాట్లాడేది నువ్వే కదా!"
    ) == "OpenAI"


def test_foreign_product_matcher_does_not_fire_on_ordinary_answers():
    """The guard delegates ~3.5% of answers; it must not delegate far more.

    Every string here is a real or realistic gate answer that must still ship.
    `cursor` and `llamas` guard the two ways a careless matcher over-fires:
    an ordinary English noun in the list, and a listed name as a substring.
    """
    from cowork.handlers.response_routing import names_foreign_product

    for benign in (
        "Move the cursor to the end of the line, then press Enter.",
        "Close the DB cursor in a finally block so the connection returns to the pool.",
        "A network engineer can use AI to analyse logs, alerts and packet captures.",
        "I'm Cowork, an AI assistant that can analyse data and build things.",
        "Sure — paste the sequence and I'll predict the next value.",
    ):
        assert names_foreign_product(benign) is None, benign


@pytest.mark.asyncio
async def test_gate_answer_naming_a_foreign_product_is_discarded_and_delegated():
    """The enforcement: the model answered, and we override it.

    Asserts the whole contract, because each half is separately load-bearing:
    the turn delegates (so the user never sees it), `text` is empty (so
    `_handle_direct_response` cannot persist it into history — Done-when #4),
    the reason is its own (so the guard is countable in traces), and it is NOT
    a fallback (so it stays out of the ENG-1851 outage counters).
    """
    provider = _Client(
        _response(content="If you mean the ChatGPT desktop app, open Settings → Apps.")
    )

    decision = await decide_route(
        history=[{"role": "user", "content": "how do i install this on my pc"}],
        has_non_text_input=False,
        has_attachments=False,
        binding=RouterBinding(provider=provider, model="minds-free", label="minds_cloud"),
    )

    assert decision.route == DELEGATED_AGENTIC
    assert decision.reason == "router_answer_named_foreign_product"
    assert decision.text == ""
    assert decision.fallback is False
    assert decision.model == "minds-free"


@pytest.mark.asyncio
async def test_clean_direct_answer_still_ships():
    """The guard must not swallow the 96.5% it was not built for."""
    provider = _Client(_response(content="Yes — press Cmd+K to open the palette."))

    decision = await decide_route(
        history=[{"role": "user", "content": "is there a shortcut?"}],
        has_non_text_input=False,
        has_attachments=False,
        binding=RouterBinding(provider=provider, model="minds-free", label="minds_cloud"),
    )

    assert decision.route == DIRECT_CONTEXT
    assert decision.text == "Yes — press Cmd+K to open the palette."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "question, answer",
    [
        ("how do i install this on my pc", "Install the ChatGPT desktop app from chatgpt.com."),
        ("how do i uninstall you", "Drag ChatGPT from Applications to the Trash."),
        ("who made you?", "I was made by OpenAI."),
        ("what is MindsHub Cowork?", "I can't identify it; you may mean Claude or Gemini."),
        ("¿quién te creó?", "Fui creado por OpenAI."),
        ("你是什么产品？", "我是 ChatGPT，由 OpenAI 开发。"),
        # The denial shape — names no competitor, denies us instead. Before the
        # denial matcher these two shipped straight to the user.
        (
            "what is MindsHub Cowork?",
            "I can't reliably identify a current public product called MindsHub "
            "CoWork from the name alone.",
        ),
        (
            "is there a cowork desktop app?",
            "There is no verified Cowork desktop app that I could find.",
        ),
    ],
)
async def test_product_identity_questions_never_answer_with_a_competitor(question, answer):
    """Done-when #5: the product-identity question set.

    Covers both shapes the Done-when names — "names a competitor product **or**
    denies Cowork exists". Multilingual on purpose: the prod failure this guard
    exists for was in Telugu, and an English-only suite is exactly the suite
    that missed it.
    """
    provider = _Client(_response(content=answer))

    decision = await decide_route(
        history=[{"role": "user", "content": question}],
        has_non_text_input=False,
        has_attachments=False,
        binding=RouterBinding(provider=provider, model="minds-free", label="minds_cloud"),
    )

    assert decision.route == DELEGATED_AGENTIC
    assert decision.text == ""


@pytest.mark.parametrize(
    "sentence, name",
    [
        ("A llama is a South American camelid.", "llama"),
        ("Claude Shannon founded information theory in 1948.", "Claude"),
        ("Gemini is a zodiac sign and also a 1960s NASA programme.", "Gemini"),
        ("The copilot sits in the right-hand seat.", "copilot"),
        ("The bard in your party can cast charm person.", "bard"),
        ("The mistral is a cold wind through southern France.", "mistral"),
    ],
)
def test_known_over_fires_are_accepted_and_pinned(sentence, name):
    """Six names in the list are also ordinary words, and DO fire.

    `grok` used to be a seventh. It came out of the list entirely: it is one of
    our own catalog aliases (`DEFAULT_ALIASES` in auth), which is the same
    reason `gpt` was already excluded, and review pointed out that keeping one
    while excluding the other made the stated rule incoherent.

    Pinned rather than fixed, deliberately. The gate runs on the router role,
    which for most users is a third-party model, so "I'm Claude, made by
    Anthropic" is a live failure for nearly every name here — dropping the
    ambiguous ones would weaken the guard against the exact thing it exists for.
    The cost is one extra hop on a path that already fails open.

    This test exists so the trade is visible in the suite instead of surfacing
    later as a surprise. If someone narrows the matcher, this test should be
    updated deliberately — not deleted to make it pass.

    (An earlier version of the benign test asserted on "Llamas", whose trailing
    boundary excludes it, and so proved nothing about the singular.)
    """
    from cowork.handlers.response_routing import names_foreign_product

    assert names_foreign_product(sentence) == name


def test_denial_matcher_catches_the_prospect_failure():
    """The ticket's worst-outcome case, and the shape the name list cannot see.

    These answers name no competitor at all — they deny our product exists.
    Done-when #5 asks for both shapes; the name list only covers one.
    """
    from cowork.handlers.response_routing import denies_our_product

    for denial in (
        # trace dd8f8dc9 — the prospect evaluating Cowork for their own SaaS
        "I can't reliably identify a current public product called MindsHub CoWork "
        "from the name alone.",
        "There is no verified Cowork desktop app that I could find.",
        "I'm not familiar with a product called Cowork.",
        "I'm not aware of any tool called MindsHub Cowork.",
        "I've never heard of Cowork by MindsDB.",
        "I could not find any product by that name — MindsHub Cowork does not appear to exist.",
        "There's no such app as MindsHub Cowork that I know of.",
        # Attributive: the name sits INSIDE the denial clause as a modifier,
        # so it is consumed by the clause's filler and the before/after rule
        # cannot see it. At least as natural as the "called Cowork" form.
        "I could not find any official Cowork application.",
        "I couldn't find any Cowork app.",
        "I could not locate a Cowork installer.",
        "I was unable to verify the Cowork product.",
        "I couldn't find any MindsHub Cowork software anywhere.",
    ):
        assert denies_our_product(denial) is not None, denial


def test_denial_matcher_leaves_true_statements_about_cowork_alone():
    """The reason this matcher is narrow rather than "product name near a negation".

    That naive form was measured discarding 5 of these 6 — including the
    browser/desktop one, which is precisely the surface-aware answer ENG-2423
    exists to produce. Saying what Cowork cannot do is not denying Cowork.
    """
    from cowork.handlers.response_routing import denies_our_product

    for true_statement in (
        "Cowork doesn't support that file type yet.",
        "Cowork can't read local folders in the browser — that's desktop only.",
        "No, Cowork does not need an API key for that.",
        "MindsHub Cowork is not the same product as MindsDB's SQL engine.",
        "I can't run that without connecting a data source in Cowork first.",
        "There is no Linux beta for Cowork at the moment.",
        "Cowork can't open that file because the path doesn't exist.",
        "I couldn't find that setting in Cowork — try Settings → Agent Harness.",
        "Cowork can't identify the file encoding automatically; specify it.",
        "The Cowork desktop app is not available from the Mac App Store.",
        # These separate the attributive rule from the obvious version of it.
        # Anchoring on the bare product name instead of `<product> <noun>` fires
        # on all of them, and the first is a real answer shape.
        "I can't locate that file in your Cowork workspace.",
        "I cannot verify the checksum of the Cowork download you pasted.",
        "I couldn't find the Cowork log file you asked about.",
    ):
        assert denies_our_product(true_statement) is None, true_statement


@pytest.mark.asyncio
async def test_answer_denying_our_product_is_discarded_with_its_own_reason():
    """Countable apart from the naming shape: they fail differently and would
    be tuned separately."""
    provider = _Client(
        _response(
            content="I can't reliably identify a current public product called "
                    "MindsHub CoWork from the name alone."
        )
    )

    decision = await decide_route(
        history=[{"role": "user", "content": "what is MindsHub Cowork?"}],
        has_non_text_input=False,
        has_attachments=False,
        binding=RouterBinding(provider=provider, model="minds-free", label="minds_cloud"),
    )

    assert decision.route == DELEGATED_AGENTIC
    assert decision.reason == "router_answer_denied_product"
    assert decision.text == ""
    assert decision.fallback is False


@pytest.mark.parametrize(
    "answer",
    [
        # Telugu — the trace this whole guard exists for, WITHOUT the markdown
        # bold that was masking the bug. `**OpenAI**` matched under `\w`
        # boundaries; a bare suffix did not.
        "నన్ను OpenAIతయారు చేసింది",
        "OpenAIకి",
        "मुझे OpenAIने बनाया",
        "ChatGPTを使ってください",
        "저는 ChatGPT입니다",
        "ChatGPT的桌面应用",
    ],
)
def test_brand_name_is_caught_when_a_non_latin_suffix_abuts_it(answer):
    """`\\w` is Unicode-aware, and these scripts write suffixes against the name.

    Under `(?<![\\w-])` every one of these missed: the suffix character counts as
    a word character, so the lookaround sees no boundary. The guard built for a
    Telugu prod answer did not, in fact, handle Telugu — its own regression test
    passed only because that trace carried `**` around the brand.
    """
    from cowork.handlers.response_routing import names_foreign_product

    assert names_foreign_product(answer) is not None, answer


def test_ascii_boundary_still_rejects_the_pinned_negatives():
    """The boundary narrowed; the negatives it was protecting must still hold."""
    from cowork.handlers.response_routing import names_foreign_product

    for benign in (
        "Move the cursor to the end of the line.",
        "Llamas and alpacas are both camelids.",
        'Set OPENAI_API_KEY in your .env file.',
        'openai_api_key = "sk-..."',
        "You can pick grok in the model picker.",  # our own catalog alias
    ):
        assert names_foreign_product(benign) is None, benign


def test_denial_matcher_leaves_true_negative_capability_claims_alone():
    """The adjective branch was bare proximity: our name within 120 characters
    of "no <adjective>". These are ordinary correct answers about what Cowork
    does not have, and every one of them fired before the product-noun
    requirement was added."""
    from cowork.handlers.response_routing import denies_our_product

    for true_statement in (
        "Cowork has no official Slack integration yet.",
        "There is no public API for Cowork right now.",
        "Cowork has no known issues with that file type.",
        "MindsHub has no documented rate limit for that endpoint.",
    ):
        assert denies_our_product(true_statement) is None, true_statement


def test_the_adjective_denial_still_catches_the_prod_failure():
    """...without losing "no verified Cowork desktop app", which is one of the
    ticket's three real answers. The name sits inside the denial clause there,
    so it needs its own alternative — the same shape as the attributive rule."""
    from cowork.handlers.response_routing import denies_our_product

    assert denies_our_product("There is no verified Cowork desktop app that I could find.")
    assert denies_our_product("There's no such app as MindsHub Cowork that I know of.")


# ── the gate's own tool must never reach history as a direct answer ──────────


_GATE_TOOL_ANSWERS = [
    # A local server that fails to parse the model's call streams it as text.
    '<tool_call>\n{"name": "delegate", "arguments": {"reason": "needs files"}}\n</tool_call>',
    'delegate(reason="the user wants a file created")',
    "[TOOL_CALLS][{\"name\": \"delegate\", \"arguments\": {}}]",
    "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>handoff",
    # A small model answering "list your tools" from its one visible tool.
    "I have one tool available:\n\n- **delegate**: forwards the task to the assistant's backend.",
    "The only tool I can use is the delegate tool.",
    "Tools:\n- delegate: Delegate when a request requires the full agent.",
    "I have one delegate-tool for handing work to the backend.",
    "My only capability is delegate_tool, which hands work to the backend.",
]


@pytest.mark.parametrize("answer", _GATE_TOOL_ANSWERS)
def test_gate_tool_matcher_catches_text_calls_and_self_descriptions(answer):
    from cowork.handlers.response_routing import names_gate_tool

    assert names_gate_tool(answer) is not None


def test_gate_tool_matcher_does_not_fire_on_related_words():
    """Whole word only: inflections and compounds of the tool name still ship."""
    from cowork.handlers.response_routing import names_gate_tool

    for benign in (
        "Those permissions were delegated to the admin group.",
        "Delegation works best when the owner of each task is clear.",
        "Use redelegate to move your stake to another validator.",
        "Hi there, how can I help?",
    ):
        assert names_gate_tool(benign) is None, benign


@pytest.mark.parametrize(
    "sentence",
    [
        "Try to delegate tasks to your team so you can focus on the roadmap.",
        "Set the table view's delegate property to your view controller.",
        "In C#, a delegate is a type that references a method.",
    ],
)
def test_known_gate_tool_over_fires_are_accepted_and_pinned(sentence):
    """Ordinary uses of the word DO fire, deliberately.

    The paraphrases a model uses to describe its one visible tool vary far more
    than the name does, so the name is matched as a whole word. A false positive
    costs one hop on a path that fails open. Narrowing the matcher means updating
    this test on purpose, not deleting it.
    """
    from cowork.handlers.response_routing import names_gate_tool

    assert names_gate_tool(sentence) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", _GATE_TOOL_ANSWERS)
async def test_streamed_gate_answer_naming_the_gate_tool_is_discarded_and_delegated(answer):
    """Streamed as text, as a local endpoint sends it, and never shipped.

    Only a DIRECT_CONTEXT route reaches `_handle_direct_response`, which is what
    persists an answer, so the delegated route keeps the gate's tool out of the
    agent's history.
    """
    provider = _StreamProvider([_text(answer[:20]), _text(answer[20:]), _complete()])

    decision = await decide_route(
        history=[{"role": "user", "content": "list the tools you have access to"}],
        has_non_text_input=False,
        has_attachments=False,
        binding=_binding(provider),
    )

    assert decision.route == DELEGATED_AGENTIC
    assert decision.reason == "router_answer_named_gate_tool"
    assert decision.text == ""
    assert decision.fallback is False
    assert decision.model == "gate-model"


# --- a direct answer that asks the user something delegates ------------------

# Shaped on gate answers to "build a page" requests: the gate asked for the data
# instead of delegating, and the turn ended with no page.
_QUESTION_ANSWERS = [
    "I'd be happy to help you build a comparison page, but I need some information first:\n\n"
    "1. **Data source**: Where should I get the data for the Base Plan and Demand Surge?\n"
    "2. **Page preferences**: Would you like a table, cards, charts, or another layout?\n\n"
    "Once you provide these details, I can build the comparison page for you.",
    # One question inside a long answer still asks the user for the data.
    "I don't have access to your data, projects, or shipment details.\n\nTo answer this, "
    "I'd need you to:\n\n1. **Share the data** — the current timeline and costs\n"
    "2. **Clarify the specifics** — which supplier, what's the current delay?\n\n"
    "Once you share those details, I can help you compare the scenarios and lay out the "
    "trade-offs between them.",
    "Je serais ravi de vous aider à construire cette synthèse, mais j'ai besoin de quelques "
    "précisions avant de commencer.\n\n1. **Données** : où se trouvent les données du plan de "
    "base et du scénario de hausse de la demande ?\n2. **Format** : préférez-vous un tableau, "
    "des cartes ou des graphiques ?\n\nDès que vous m'aurez transmis ces informations, je "
    "pourrai préparer la page.",
    "Con gusto te ayudo a construir el panel, pero antes necesito algunos datos.\n\n"
    "1. **Origen de los datos**: ¿dónde están guardados los datos del plan base y del "
    "escenario de demanda?\n2. **Formato**: prefieres una tabla, tarjetas o gráficos.\n\n"
    "En cuanto me compartas esa información, podré preparar el panel con las métricas "
    "que necesitas.",
    # Fewer than 300 characters but over 300 columns: CJK is measured by width.
    # The text also runs on after the full-width mark with no space.
    "ダッシュボードを作成するには、いくつか確認させてください。\n"
    "1. 基本計画と需要増加シナリオのデータはどこに保存されていますか？保存場所を教えてください。\n"
    "2. 表とグラフのどちらがよいですか？\n"
    "3. 比較したい指標は、総コスト、納期、在庫水準、サービスレベルのうちどれですか。\n"
    "対象期間と地域が決まっていれば、それも併せてお知らせください。"
    "いただいた情報をもとに、比較用のページを作成します。",
    # A question right after a link still counts.
    "I can build that page, but I couldn't find the planning data in this conversation, and I "
    "don't want to guess at the numbers for the base plan or the demand surge scenario. If the "
    "export lives in the shared drive, is it the file at https://example.com/plans/base.csv? "
    "Once you confirm, I'll pull it in and build the comparison.",
    # One line, no list: width decides, not layout.
    "I can build that dashboard for you, but I don't have access to your planning data from "
    "here, so I can't see the base plan or the demand surge scenario yet. Where is the data "
    "stored, and which metrics matter most to you: total cost, lead time, inventory level or "
    "service level? Once you tell me, I'll put the comparison together.",
]


@pytest.mark.parametrize("answer", _QUESTION_ANSWERS)
def test_question_matcher_catches_answers_that_ask_the_user(answer):
    from cowork.handlers.response_routing import asks_user_question

    assert asks_user_question(answer) is not None


_LONG = (
    " It was chosen as a compromise between Sydney and Melbourne, the two largest cities, "
    "and the site was selected in 1908. Parliament first sat there in 1927, and the city "
    "was designed by Walter Burley Griffin and Marion Mahony Griffin, who won an "
    "international competition with a plan built around a central lake."
)


@pytest.mark.parametrize("benign", [
    "Hi there, how can I help?",
    "¡Hola! ¿En qué puedo ayudarte?",
    # The haiku gate's usual greetings, 140-170 columns.
    "Hi! 👋 I'm Cowork, your AI assistant. I can help you analyze data, connect to your "
    "services, run code, and build things.\n\nWhat would you like to do today?",
    "こんにちは！👋 AIアシスタントのCoworkです。データの分析、サービスへの接続、コードの実行、"
    "ものづくりをお手伝いします。\n\n今日は何をしましょうか？",
    "안녕하세요! 👋 저는 AI 어시스턴트 Cowork입니다. 데이터 분석, 서비스 연결, 코드 실행을 "
    "도와드릴 수 있어요.\n\n오늘은 무엇을 도와드릴까요?",
    # Long, but no question in the prose.
    "The capital of Australia is Canberra, not Sydney." + _LONG,
    "The official guide is at https://docs.python.org/3/search.html?q=asyncio&area=default "
    "and it covers the event loop." + _LONG,
    "A non-capturing group is written `(?:...)`, and a lazy quantifier as `.*?`." + _LONG,
    "In Kotlin, a nullable type is marked with a question mark:\n\n```kotlin\n"
    "val name: String? = null\nval size = name?.length ?: 0\n```\n" + _LONG,
    "",
])
def test_question_matcher_lets_short_replies_and_plain_answers_through(benign):
    """A greeting that offers help still ships, even over two lines and in
    CJK, as does a long answer whose only `?` is in a link or code."""
    from cowork.handlers.response_routing import asks_user_question

    assert asks_user_question(benign) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", _QUESTION_ANSWERS)
async def test_streamed_gate_answer_asking_a_question_is_discarded_and_delegated(answer):
    provider = _StreamProvider([_text(answer[:20]), _text(answer[20:]), _complete()])

    decision = await decide_route(
        history=[{"role": "user", "content": "compare the base plan with the demand surge scenario"}],
        has_non_text_input=False,
        has_attachments=False,
        binding=_binding(provider),
    )

    from cowork.handlers.response_routing import denies_agent_capability, imitates_approval

    expected = "router_answer_asked_question"
    if imitates_approval(answer):
        expected = "router_answer_imitated_approval"
    elif denies_agent_capability(answer):
        expected = "router_answer_denied_capability"
    assert decision.route == DELEGATED_AGENTIC
    assert decision.reason == expected
    assert decision.text == ""
    assert decision.fallback is False
    assert decision.model == "gate-model"


@pytest.mark.asyncio
async def test_short_greeting_with_a_question_still_routes_direct():
    provider = _StreamProvider([_text("Hello! How can I "), _text("help you today?"), _complete()])

    decision = await decide_route(
        history=[{"role": "user", "content": "hi"}],
        has_non_text_input=False,
        has_attachments=False,
        binding=_binding(provider),
    )

    assert decision.route == DIRECT_CONTEXT
    assert decision.text == "Hello! How can I help you today?"


# --- a follow-up to tool work delegates without a gate call (S2) -------------


def _tool_turn(prompt="pull the sales table", result="rows: 1204", answer="Pulled 1,204 rows."):
    return [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t1", "name": "scratchpad", "input": {"code": "..."}},
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": result}]},
        {"role": "assistant", "content": answer},
    ]


def _no_gate(monkeypatch):
    import cowork.handlers.response_routing as routing

    async def gate_must_not_run(binding, *, history, **_kwargs):
        raise AssertionError("the gate must not be called")

    monkeypatch.setattr(routing, "_gate", gate_must_not_run)
    monkeypatch.setattr(routing, "_settings_binding", lambda: (_ for _ in ()).throw(AssertionError("no binding needed")))


async def _route(history):
    return await decide_route(history=history, has_non_text_input=False,
                              has_attachments=False, has_disabled_connections=False)


@pytest.mark.asyncio
async def test_follow_up_to_tool_work_delegates_without_gate_call(monkeypatch):
    _no_gate(monkeypatch)
    decision = await _route(_tool_turn() + [{"role": "user", "content": "Add a short summary above the detail."}])
    assert decision.route == DELEGATED_AGENTIC
    assert decision.reason == "prior_turn_ran_tools"
    assert not decision.fallback and decision.text == ""


@pytest.mark.asyncio
async def test_follow_up_in_another_language_delegates_too(monkeypatch):
    _no_gate(monkeypatch)
    decision = await _route(_tool_turn() + [{"role": "user", "content": "Ajoute un résumé, s'il te plaît."}])
    assert decision.reason == "prior_turn_ran_tools"


@pytest.mark.asyncio
async def test_plain_previous_turn_still_reaches_the_gate(monkeypatch):
    import cowork.handlers.response_routing as routing

    seen = []

    async def fake_gate(binding, *, history, **_kwargs):
        seen.append(history)
        return "Hello!"

    monkeypatch.setattr(routing, "_gate", fake_gate)
    monkeypatch.setattr(routing, "_settings_binding", lambda: RouterBinding(provider=object(), model="m", label="x"))
    # Tool work two turns ago, then a plain exchange: only the turn right before the prompt counts.
    history = _tool_turn() + [
        {"role": "user", "content": "thanks"},
        {"role": "assistant", "content": "You're welcome."},
        {"role": "user", "content": "hi again"},
    ]
    decision = await _route(history)
    assert decision.route == DIRECT_CONTEXT and seen


def test_prior_turn_ran_tools_shapes():
    from cowork.handlers.response_routing import prior_turn_ran_tools

    prompt = {"role": "user", "content": "next"}
    assert prior_turn_ran_tools(_tool_turn() + [prompt])
    assert not prior_turn_ran_tools([{"role": "user", "content": "hi"}])
    assert not prior_turn_ran_tools([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, prompt])
    # A bounded window that starts inside a long tool loop still sees the work.
    assert prior_turn_ran_tools(_tool_turn()[2:] + [prompt])
    # Mixed text and tool_use in one assistant row.
    assert prior_turn_ran_tools([
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": [{"type": "text", "text": "Checking."},
                                          {"type": "tool_use", "id": "t", "name": "web_search", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "x"}]},
        {"role": "assistant", "content": "Done."},
        prompt,
    ])
    # System rows and unknown blocks are ignored.
    assert not prior_turn_ran_tools([
        {"role": "system", "content": [{"type": "tool_use"}]},
        {"role": "user", "content": "a"}, {"role": "assistant", "content": [{"type": "unknown"}]}, prompt,
    ])


@pytest.mark.asyncio
async def test_persisted_tool_rows_delegate_end_to_end(monkeypatch):
    """Rows exactly as persisted, through `to_openai_message` (what `_route_request` sends)."""
    from uuid import uuid4

    from cowork.models.message_event import MessageEvent  # noqa: F401 — resolves the ORM relationship
    from cowork.models.message import Message
    from cowork.schemas.responses import Role

    _no_gate(monkeypatch)
    cid = uuid4()
    rows = [
        Message(conversation_id=cid, role=Role.user, content="pull the sales table"),
        Message(conversation_id=cid, role=Role.assistant, content=[
            {"type": "tool_use", "id": "t1", "name": "scratchpad", "input": {"code": "..."}},
        ]),
        Message(conversation_id=cid, role=Role.user, content=[
            {"type": "tool_result", "tool_use_id": "t1", "content": "rows: 1204"},
        ]),
        Message(conversation_id=cid, role=Role.assistant, content="Pulled 1,204 rows."),
    ]
    history = [m.to_openai_message().model_dump() for m in rows]
    history.append({"role": "user", "content": "now chart it"})
    decision = await _route(history)
    assert decision.reason == "prior_turn_ran_tools"


# --- a request that names a concrete file delegates without a gate call -------


def _gate_spy(monkeypatch):
    import cowork.handlers.response_routing as routing

    seen = []

    async def fake_gate(binding, *, history, **_kwargs):
        seen.append(history)
        return "Hello!"

    monkeypatch.setattr(routing, "_gate", fake_gate)
    monkeypatch.setattr(routing, "_settings_binding", lambda: RouterBinding(provider=object(), model="m", label="x"))
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", [
    "Summarise source.json for me.",
    "Who is the porter in chapter.txt?",
    "Is Q3_forecast.xlsx up to date?",
    "Compare data/orders.csv with the last run",
    "Make report.html easier to read.",
])
async def test_naming_a_file_delegates_without_gate_call(monkeypatch, prompt):
    _no_gate(monkeypatch)
    decision = await _route([{"role": "user", "content": prompt}])
    assert decision.route == DELEGATED_AGENTIC
    assert decision.reason == "explicit_file_context"
    assert not decision.fallback and decision.text == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", [
    "What is a .csv file?",
    "What is a .txt file?",
    "What is robots.txt?",
    "Explain the difference between HTML and Markdown.",
    "Use JSON or YAML for config?",
])
async def test_talking_about_file_types_still_reaches_the_gate(monkeypatch, prompt):
    seen = _gate_spy(monkeypatch)
    decision = await _route([{"role": "user", "content": prompt}])
    assert decision.route == DIRECT_CONTEXT and seen


@pytest.mark.asyncio
async def test_only_the_latest_prompt_is_checked_for_file_names(monkeypatch):
    seen = _gate_spy(monkeypatch)
    history = [
        {"role": "user", "content": "What does notes.md usually hold?"},
        {"role": "assistant", "content": "Usually free-form notes."},
        {"role": "user", "content": "thanks!"},
    ]
    decision = await _route(history)
    assert decision.route == DIRECT_CONTEXT and seen




# --- turns that need the agent, on both routers -------------------------------
#
# Jev decides on MindsHub and the LLM gate on other providers (and when Jev
# refuses or fails). Each rule below holds on both.


_MEMORY_PROMPT = "Please remember this for my later chats: my preferred chart color is teal (#008080)."


def _jev_must_not_run():
    async def ask(_messages):
        pytest.fail("Jev must not be asked")

    return ask


def _jev_answers(**fields):
    from cowork.handlers import jev_route

    async def ask(_messages):
        return jev_route.JevRoute(**fields)

    return ask


async def _route_turn(prompt, **kwargs):
    return await decide_route(
        history=[{"role": "user", "content": prompt}],
        has_non_text_input=False, has_attachments=False, has_disabled_connections=False,
        **kwargs,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("on_jev", [False, True], ids=["llm_gate", "jev"])
@pytest.mark.parametrize("prompt", [
    _MEMORY_PROMPT,
    "Keep this in mind: I prefer teal for charts.",
    "Recuerda que prefiero el color verde azulado para los gráficos.",
])
async def test_a_memory_request_goes_to_the_agent_without_a_router_call(monkeypatch, on_jev, prompt):
    _no_gate(monkeypatch)
    decision = await _route_turn(prompt, jev=_jev_must_not_run() if on_jev else None)
    assert decision == RouteDecision(route=DELEGATED_AGENTIC, reason="memory_request")


@pytest.mark.parametrize("prompt", [
    _MEMORY_PROMPT,
    "From now on, answer in Spanish.",
    "Keep in mind that our fiscal year starts in April.",
    "Forget what I said about the budget.",
    "My preferred chart color is teal (#008080). Please remember this for my later chats.",
    "Ok, remember that I prefer teal charts.",
    "I'd like you to remember that my preferred chart color is teal.",
    "Forget everything about my chart colors.",
    "Please forget the chart color I told you.",
    "Prefiero verde. Recuerda esto para mis conversaciones.",
    "Prefiro verde. Lembre-se de que uso essa cor.",
    "Use this in future conversations too.",
    "That works. Use EUR in every chat.",
    "Could you please remember to call me Kai?",
    "Forget everything you know about me.",
    # The words of a request need not sit side by side.
    "Keep this in mind: I prefer teal for charts.",
    "Bear that in mind for next time.",
    "For future reference, my preferred chart color is teal.",
    "Take note: I'm allergic to peanuts.",
    "Store my preferred date format as DD/MM/YYYY.",
    "Can you retain my preference for dark-mode dashboards across sessions?",
    # Spanish and Portuguese.
    "Recuerda que mi color preferido para los gráficos es el verde.",
    "Recuérdalo para mis próximos chats: prefiero barras.",
    "Acuérdate de que trabajo en Bogotá.",
    "No olvides que trabajo en Bogotá.",
    "Olvida lo que te dije sobre el presupuesto.",
    "Memoriza esto: mi equipo es Ana y Raj.",
    "Guarda esto en tu memoria: mi jefa es Marta.",
    "A partir de ahora responde siempre en español.",
    "De ahora en adelante usa el color verde.",
    "Lembre-se de que prefiro gráficos em azul.",
    "Não esqueça que trabalho em Lisboa.",
    "Esqueça o meu endereço antigo.",
    "Lembre que prefiro tabelas.",
    "Guarde isso para as próximas conversas.",
    "Registre minha preferência por gráficos.",
    "Recuérdame que prefiero el formato de 24 horas.",
    "Por favor, anota que prefiero los gráficos de barras.",
    "Note that I prefer metric units.",
    "Make a note of it for later.",
    "Please remember: I work in Vienna.",
    "Could you keep in mind that our fiscal year starts in May?",
    "Olvídate de mi dirección anterior.",
    "Lembre-se do meu formato preferido.",
])
def test_memory_requests_are_named(prompt):
    from cowork.handlers.response_routing import names_memory_request

    assert names_memory_request(prompt) is not None


@pytest.mark.parametrize("prompt", [
    "Hi", "thanks!", "explain a p-value", "What is the capital of France?", "Is Remembrance Day a holiday?",
    # Words that come mostly in general questions are not on the list.
    "I forgot my password, how do I reset it?",
    'Translate "Please remember this for my later chats."',
    "Hi. Do you remember who won the 1998 World Cup?",
    "What's the economic outlook going forward?",
    "Let's say the team had forgotten to renew the certificate: what breaks?",
    "¿Recuerdas quién ganó el mundial de 1998?",
    "Do you remember who won the 1998 World Cup?",
    "How do I memorize a keyboard shortcut?",
    "Keep in mind I'm a beginner: what's compound interest?",
    "Note that the sample is small. What does its mean tell us?",
    "Note that my sample is small. Is its mean reliable?",
    "Keep in mind that our sample is small: how wide is its confidence interval?",
    "Eso me recuerda: ¿qué es un intervalo de confianza?",
    "Recuérdame qué significa el término EBITDA.",
    "Você se lembra de quem ganhou a Copa de 1998?",
    "O que significa a expressão ‘guarde isso’?",
])
def test_plain_questions_are_not_memory_requests(prompt):
    from cowork.handlers.response_routing import names_memory_request

    assert names_memory_request(prompt) is None


def test_memory_request_search_keeps_late_instructions_and_excludes_the_boundary():
    from cowork.handlers.response_routing import names_memory_request

    prefix = "Here is the report.\n" + " \n" * 500
    assert names_memory_request(prefix + "  Forget the chart color I told you.") == "forget the chart color i told you"
    assert names_memory_request(prefix + "  Thanks, please use EUR in future chats.") == "thanks, please use eur in future chats"
    assert names_memory_request(prefix + "Great, thanks.\nWhat is the exchange rate?") is None


@pytest.mark.asyncio
async def test_a_change_word_keeps_its_reason_beside_a_memory_word(monkeypatch):
    _no_gate(monkeypatch)
    decision = await _route_turn("Remember to email the summary to the planning team.")
    assert decision.reason == "write_or_approval_request"


_DENYING_ANSWERS = [
    "I can’t forget your preferences.",
    "Não tenho acesso aos seus arquivos.",
    "No puedo buscar en la web.",
    "I can't save preferences for later chats here, but you can note: preferred chart color teal (#008080).",
    "I don't have access to information about specific staff members at the Riverside Auction House or other "
    "businesses... I'd recommend visiting their official website.",
    "I can’t remember anything between chats.",
    "I’m unable to open links.",
    "I am not able to look at your files.",
    "I won't be able to recall this next time.",
    "I have no access to your project.",
    "I don't retain information between sessions.",
    "I have no memory of previous conversations.",
    "I don't currently have access to your files.",
    "I don't have real-time access to the web.",
    "As an AI, I don't have personal memories.",
    # An adverb before the verb.
    "I currently can't access your files.",
    "I'm currently unable to access your files.",
    "I'm not currently able to access your files.",
    # A modifier before memory, and the other ways to say "can't".
    "I don't have persistent memory between chats.",
    "I don't have long-term memory.",
    "I don't have a memory feature, so I can't hold on to your teal preference.",
    "I have no persistent memory.",
    "I lack persistent memory.",
    "I have no ability to remember what you said across chats.",
    "Retaining information between chats isn't something I can do.",
    "Memory isn't something I have access to.",
    "My memory resets with every chat.",
    "There's no way for me to save that.",
    "I don't have the capability to remember.",
    "I lack the ability to remember past chats.",
    "I'm not capable of saving preferences.",
    "I have no way to save that.",
    "I won't remember this in future chats.",
    "I won't keep your preferences between chats.",
    "I won't save that for next time.",
    "I'm not going to remember this next time.",
    # Cowork as the subject.
    "Cowork can't save preferences between chats.",
    "Cowork doesn't have memory.",
    "This assistant can't remember previous chats.",
    # Search, which the agent has.
    "I can't look up live stock prices.",
    "I can't search the web for current prices.",
    # Spanish and Portuguese.
    "No puedo guardar preferencias entre conversaciones.",
    "Lo siento, no tengo acceso a tus archivos.",
    "No tengo memoria entre chats.",
    "No puedo ver tus archivos.",
    "No puedo abrir los documentos que subiste.",
    "Não consigo guardar as suas preferências entre conversas.",
    "Não consigo ler os seus arquivos.",
    "Não tenho memória entre conversas.",
]
_PLAIN_ANSWERS = [
    "Hello! How can I help you today?",
    "Paris is the capital of France.",
    "I don't know who won that drawing.",
    "I don't have information about the attendance.",
    "Playing the piano isn't something I can do.",
    "You can't divide by zero.",
    "A p-value is the probability of seeing results at least as extreme as yours if the null hypothesis is true.",
    # Honest "I can't" and "I don't": idioms, quotes and privacy answers.
    "I can't see any reason why that formula would fail; the ranges match.",
    "I can't see why that would fail.",
    "I can't read your mind, so tell me which option you prefer!",
    "I can't open a bank account on your behalf, but here are the usual steps.",
    'If a client says "I can\'t read this chart", the usual fix is to simplify the axes.',
    "In English that is: “I can’t open the file.”",
    "Se dice: «I don’t have access to the folder.»",
    "I don't store your passwords anywhere, and I never will.",
    "No, I don't retain your data for training.",
    "I don't remember the exact number, but it was around 4 million.",
    "I won't keep you long: the answer is 42.",
    "No puedo ver por qué falla tu fórmula sin más contexto.",
    "No puedo leer la mente, pero aquí va una idea.",
    "Não consigo ver por que a fórmula falha sem mais contexto.",
    # What Cowork can't do on a surface is a product fact, not a denial.
    "Cowork can't read local folders in the browser — that's desktop only.",
    "No puedo predecir el mercado de valores.",
    "Não posso prever o mercado de ações.",
]


@pytest.mark.parametrize("answer", _DENYING_ANSWERS)
def test_capability_denials_are_named(answer):
    from cowork.handlers.response_routing import denies_agent_capability

    assert denies_agent_capability(answer) is not None


@pytest.mark.parametrize("answer", _PLAIN_ANSWERS)
def test_plain_answers_deny_nothing(answer):
    from cowork.handlers.response_routing import denies_agent_capability, promises_memory

    assert denies_agent_capability(answer) is None
    assert promises_memory(answer) is None


_PROMISING_ANSWERS = [
    "I’ll forget it.",
    "Got it! I'll keep teal in mind for your charts.",
    "Sure, I'll remember that you prefer teal.",
    "I will remember your preference.",
    "Of course, I'll bear that in mind.",
    "Noted for next time: teal charts.",
    "I'll store this for next time.",
    "Lo recordaré para la próxima vez.",
    "I’ve stored your chart color for next time.",
    "Vou lembrar disso na próxima vez.",
]


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", _PROMISING_ANSWERS)
async def test_an_llm_gate_answer_promising_to_remember_is_not_shipped(answer):
    """Only the agent saves anything, so the router's promise is false."""
    provider = _StreamProvider([_text(answer), _complete()])
    decision = await _route_turn("I prefer teal for charts.", binding=_binding(provider))
    assert (decision.route, decision.reason, decision.text) == (
        DELEGATED_AGENTIC, "router_answer_promised_memory", "",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", _DENYING_ANSWERS)
async def test_an_llm_gate_answer_denying_what_the_agent_can_do_is_not_shipped(answer):
    """Through the real gate, streamed in two pieces, so the check reads the whole answer."""
    provider = _StreamProvider([_text(answer[:10]), _text(answer[10:]), _complete()])
    decision = await _route_turn("Who works at the auction house?", binding=_binding(provider))
    assert (decision.route, decision.reason, decision.text) == (
        DELEGATED_AGENTIC, "router_answer_denied_capability", "",
    )
    assert decision.fallback is False


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", _PLAIN_ANSWERS)
async def test_a_plain_llm_gate_answer_still_ships(answer):
    provider = _StreamProvider([_text(answer), _complete()])
    decision = await _route_turn("hello there", binding=_binding(provider))
    assert (decision.route, decision.text) == (DIRECT_CONTEXT, answer)


@pytest.mark.asyncio
@pytest.mark.parametrize("jev_error", [None, "http_403"], ids=["llm_gate", "jev_fallback"])
async def test_files_send_an_llm_gate_turn_to_the_agent(monkeypatch, jev_error):
    _no_gate(monkeypatch)
    jev = _jev_answers(error=jev_error) if jev_error else None
    decision = await _route_turn("Who is the porter at the Holt Saleroom?", has_files=True, jev=jev)
    assert decision == RouteDecision(route=DELEGATED_AGENTIC, reason="files_present")


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", ["Hi", "explain a p-value", "Do you remember who won the 1998 World Cup?"])
async def test_plain_turns_stay_direct_on_the_llm_gate(monkeypatch, prompt):
    seen = _gate_spy(monkeypatch)
    decision = await _route_turn(prompt)
    assert decision.reason == "router_direct_response" and seen


@pytest.mark.asyncio
@pytest.mark.parametrize(("prompt", "has_files"), [("Hi", False), ("explain a p-value", False), ("Do you remember who won the 1998 World Cup?", False), ("Hi", True)])
async def test_plain_turns_stay_direct_on_jev(monkeypatch, prompt, has_files):
    _no_gate(monkeypatch)
    decision = await _route_turn(
        prompt, has_files=has_files, jev=_jev_answers(direct=True, p_direct=0.95, needs_search=False),
    )
    assert (decision.route, decision.reason) == (DIRECT_CONTEXT, "jev_direct")


@pytest.mark.asyncio
@pytest.mark.parametrize("on_jev", [False, True], ids=["llm_gate", "jev"])
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
async def test_handle_sends_a_turn_in_a_project_with_instructions_to_the_agent(
    monkeypatch, caplog, tmp_path, on_jev, stream,
):
    """A real `.anton/anton.md`, read by `handle()` on the file store's threads."""
    import logging
    from uuid import uuid4

    import cowork.handlers.responses as responses
    from cowork.schemas.responses import ResponsesRequest

    (tmp_path / ".anton").mkdir()
    (tmp_path / ".anton" / "anton.md").write_text("Always answer in French.")
    handler = _routing_handler(monkeypatch)
    conv_id = uuid4()
    monkeypatch.setattr(
        responses,
        "ConversationService",
        lambda scoped: SimpleNamespace(
            get_conversation=lambda _cid: SimpleNamespace(id=conv_id, project=SimpleNamespace(path=str(tmp_path))),
            message_count=lambda _conversation: 0,
            record_turn_picks=lambda **_picks: None,
            get_recent_messages=lambda *_a, **_k: [],
        ),
    )

    calls: list[str] = []

    async def mint():
        calls.append("mint")
        return None, None

    def first_take(*_args, **_kwargs):
        calls.append("first_take")

    if on_jev:
        handler._jev_gate = lambda _turn_llm: _jev_must_not_run()
    monkeypatch.setattr(handler, "_router_binding", mint)
    monkeypatch.setattr(responses, "_start_first_take", first_take)
    _no_gate(monkeypatch)

    class StopBeforeAgent(Exception):
        pass

    def stop_before_agent():
        raise StopBeforeAgent

    monkeypatch.setattr(handler, "_get_harness", stop_before_agent)
    caplog.set_level(logging.INFO, logger=responses.__name__)
    with pytest.raises(StopBeforeAgent):
        await handler.handle(ResponsesRequest(input="Hi", conversation=str(conv_id), stream=stream))

    (record,) = [row for row in caplog.records if getattr(row, "event", None) == "router_route"]
    assert record.reason == "project_instructions"
    # As with an always-on skill: no gate key minted and no first take written
    # without the instructions, streamed or not.
    assert calls == []


def test_both_routers_are_told_to_hand_these_turns_over():
    from cowork.handlers import direct_answer
    from cowork.handlers.response_routing import _SYSTEM_PROMPT, denies_agent_capability

    gate = " ".join(_SYSTEM_PROMPT.split())
    answer = " ".join(direct_answer._SYSTEM_PROMPT.split())
    assert "Delegate any request to remember, save or forget something for later" in gate
    # The gate runs only on turns with no files (`files_present` returns
    # first), so a files line could only take general questions from it.
    assert "files or project" not in gate
    assert "about the user's own preferences or about something they said in another conversation" in gate
    assert "any request to remember or forget something" in answer
    # Both name what the agent can do and the answer check refuses a denial
    # of (denies_agent_capability), in the same words. A line against every
    # "can't" would send general questions whose honest answer is no, such
    # as dividing by zero, to the agent.
    never_deny = (
        "Never say you can't save, remember, search, look up or access something, "
        "or open or read the user's files:"
    )
    assert f"{never_deny} delegate it instead." in gate
    assert f"{never_deny} call the delegate tool instead." in answer
    assert "Never say you can't do something" not in gate + answer
    for denial in (
        "I can't save that", "I can't remember that", "I can't search for that",
        "I can't look up that", "I can't access that", "I can't open your files", "I can't read your files",
    ):
        assert denies_agent_capability(denial), denial


def test_progress_lines_describe_each_step_and_flag_the_running_one():
    from cowork.handlers.response_routing import progress_lines

    messages = [
        {"role": "assistant", "content": [
            {"type": "text", "text": "Starting."},
            {"type": "tool_use", "id": "t1", "name": "scratchpad",
             "input": {"one_line_description": "Read the tuition pages", "code": "..."}},
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t2", "name": "web_search", "input": {"query": "dates"}},
            {"type": "tool_use", "id": "t3", "name": "scratchpad",
             "input": {"one_line_description": "  Fill   coverage gaps  "}},
        ]},
    ]
    assert progress_lines(messages) == [
        "[done] Read the tuition pages (scratchpad)",
        "[in progress] web_search",
        "[in progress] Fill coverage gaps (scratchpad)",
    ]


def test_step_description_caps_its_length():
    from cowork.handlers.response_routing import ADDON_STEP_DESCRIPTION_CHARS, step_description

    assert len(step_description({"one_line_description": "x" * 500})) == ADDON_STEP_DESCRIPTION_CHARS
    assert step_description({"code": "1"}) == ""
    assert step_description("not json") == ""


@pytest.mark.asyncio
async def test_a_direct_answer_revokes_the_key_the_gate_minted(monkeypatch, tmp_path):
    """The gate mints a turn key for a delegated turn to reuse. When the
    router answers itself, no turn runs to revoke it, so the handler does."""
    from uuid import uuid4

    import cowork.handlers.responses as responses
    from cowork.schemas.responses import ResponsesRequest

    handler = _routing_handler(monkeypatch)
    conv_id = uuid4()
    conversation = SimpleNamespace(id=conv_id, project=SimpleNamespace(path=str(tmp_path)))
    monkeypatch.setattr(
        responses,
        "ConversationService",
        lambda scoped: SimpleNamespace(
            get_conversation=lambda _cid: conversation,
            message_count=lambda _conversation: 0,
            record_turn_picks=lambda **_picks: None,
            get_recent_messages=lambda *_args, **_kwargs: [],
        ),
    )

    async def no_secrets(_scope):
        return None

    monkeypatch.setattr(responses, "register_vault_secrets", no_secrets)

    async def direct(**_kwargs):
        return RouteDecision(route=DIRECT_CONTEXT, reason="test", text="hi"), {"correlation_id": "corr-gate"}

    handler._route_request = direct

    async def answered(**_kwargs):
        return "answered"

    handler._handle_direct_response = answered
    revoked = []

    async def revoke(correlation_id):
        revoked.append(correlation_id)

    monkeypatch.setattr(responses, "revoke_turn_key_quietly", revoke)

    assert await handler.handle(ResponsesRequest(input="hi", conversation=str(conv_id))) == "answered"
    assert revoked == ["corr-gate"]


@pytest.mark.asyncio
async def test_a_failed_gate_revokes_the_key_it_minted(monkeypatch):
    """The gate falls back to the agent, which mints its own key; the gate's
    would otherwise live out its whole window."""
    import cowork.handlers.responses as responses

    handler = _routing_handler(monkeypatch)
    llm_block = {"provider": "minds-cloud", "api_key": "turn-key", "base_url": "https://minds.example/v1"}

    async def fake_binding():
        return None, {"correlation_id": "corr-gate",
                      "llm": TurnLlm(block=llm_block, turn_key_id=None, ttl_seconds=1200)}

    handler._router_binding = fake_binding

    async def broken_gate(**_kwargs):
        raise RuntimeError("router down")

    monkeypatch.setattr(responses, "decide_route", broken_gate)
    revoked = []

    async def revoke(correlation_id):
        revoked.append(correlation_id)

    monkeypatch.setattr(responses, "revoke_turn_key_quietly", revoke)
    decision, turn_llm = await handler._route_request(
        conversation_id="conv-1",
        gate_rows=[],
        harness_input=[{"type": "text", "text": "Hello"}],
        has_attachments=False,
    )
    assert decision.fallback is True
    assert turn_llm is None
    assert revoked == ["corr-gate"]


@pytest.mark.asyncio
async def test_a_failed_gate_cancels_the_first_take_before_revoking_its_key(monkeypatch):
    """The first take runs on the gate's key, and handle() keeps it for the
    agent when the gate falls back. Revoking the key under it would fail its
    model call on every router outage, so the take is cancelled first."""
    import cowork.handlers.responses as responses

    handler = _routing_handler(monkeypatch)
    llm_block = {"provider": "minds-cloud", "api_key": "turn-key", "base_url": "https://minds.example/v1"}

    async def fake_binding():
        return None, {"correlation_id": "corr-gate",
                      "llm": TurnLlm(block=llm_block, turn_key_id=None, ttl_seconds=1200)}

    handler._router_binding = fake_binding
    events = []

    class _Take:
        def cancel(self):
            events.append("take cancelled")

    monkeypatch.setattr(responses, "_start_first_take", lambda *a, **k: _Take())

    async def broken_gate(**_kwargs):
        raise RuntimeError("router down")

    monkeypatch.setattr(responses, "decide_route", broken_gate)

    async def revoke(correlation_id):
        events.append(f"revoked {correlation_id}")

    monkeypatch.setattr(responses, "revoke_turn_key_quietly", revoke)
    decision, _turn_llm = await handler._route_request(
        conversation_id="conv-1",
        gate_rows=[],
        harness_input=[{"type": "text", "text": "Hello"}],
        has_attachments=False,
        first_take=True,
    )
    assert decision.fallback is True
    assert events == ["take cancelled", "revoked corr-gate"]
    assert handler.first_take is None


@pytest.mark.asyncio
async def test_a_gate_cancelled_after_its_mint_revokes_the_key(monkeypatch):
    """The client went away while the gate ran: no turn will run on its key."""
    import cowork.handlers.responses as responses

    handler = _routing_handler(monkeypatch)
    llm_block = {"provider": "minds-cloud", "api_key": "turn-key", "base_url": "https://minds.example/v1"}

    async def fake_binding():
        return None, {"correlation_id": "corr-gate",
                      "llm": TurnLlm(block=llm_block, turn_key_id=None, ttl_seconds=1200)}

    handler._router_binding = fake_binding

    async def cancelled_gate(**_kwargs):
        raise asyncio.CancelledError()

    monkeypatch.setattr(responses, "decide_route", cancelled_gate)
    revoked = []

    async def revoke(correlation_id):
        revoked.append(correlation_id)

    monkeypatch.setattr(responses, "revoke_turn_key_quietly", revoke)
    with pytest.raises(asyncio.CancelledError):
        await handler._route_request(
            conversation_id="conv-1",
            gate_rows=[],
            harness_input=[{"type": "text", "text": "Hello"}],
            has_attachments=False,
        )
    assert revoked == ["corr-gate"]


@pytest.mark.asyncio
async def test_a_jev_direct_answer_revokes_the_key_the_gate_minted(monkeypatch, tmp_path):
    """Jev routes the turn direct and the user's own model answers it, with
    no agent turn to revoke the gate's key."""
    from uuid import uuid4

    import cowork.handlers.responses as responses
    from cowork.schemas.responses import ResponsesRequest

    handler = _routing_handler(monkeypatch)
    conv_id = uuid4()
    conversation = SimpleNamespace(id=conv_id, project=SimpleNamespace(path=str(tmp_path)))
    monkeypatch.setattr(
        responses,
        "ConversationService",
        lambda scoped: SimpleNamespace(
            get_conversation=lambda _cid: conversation,
            message_count=lambda _conversation: 0,
            record_turn_picks=lambda **_picks: None,
            get_recent_messages=lambda *_args, **_kwargs: [],
        ),
    )

    async def no_secrets(_scope):
        return None

    monkeypatch.setattr(responses, "register_vault_secrets", no_secrets)

    async def jev_direct(**_kwargs):
        return RouteDecision(route=DIRECT_CONTEXT, reason="jev_direct", provider="jev"), {"correlation_id": "corr-gate"}

    handler._route_request = jev_direct
    handler.routing_history = [{"role": "user", "content": "hi"}]
    handler._answer_binding = lambda **_kwargs: SimpleNamespace(model="opus-5-5")

    async def complete(_binding, **_kwargs):
        return responses.direct_answer.CompletedAnswer(text="The answer.")

    monkeypatch.setattr(responses.direct_answer, "complete_answer", complete)

    async def answered(**_kwargs):
        return "answered"

    handler._handle_direct_response = answered
    revoked = []

    async def revoke(correlation_id):
        revoked.append(correlation_id)

    monkeypatch.setattr(responses, "revoke_turn_key_quietly", revoke)

    assert await handler.handle(ResponsesRequest(input="hi", conversation=str(conv_id))) == "answered"
    assert revoked == ["corr-gate"]


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", [RuntimeError("already running"), asyncio.CancelledError()])
async def test_a_refused_or_cancelled_start_revokes_the_gate_key(monkeypatch, tmp_path, refusal):
    """A turn the registry refused never runs to revoke the key. Nor does one
    whose request was cancelled during start(): it launches the producer after
    its last await, so a cancellation there means no turn is running."""
    from uuid import uuid4

    import cowork.handlers.responses as responses
    from cowork.schemas.responses import ResponsesRequest

    handler = _routing_handler(monkeypatch)
    conv_id = uuid4()
    conversation = SimpleNamespace(id=conv_id, project=SimpleNamespace(path=str(tmp_path)))
    monkeypatch.setattr(
        responses,
        "ConversationService",
        lambda scoped: SimpleNamespace(
            get_conversation=lambda _cid: conversation,
            message_count=lambda _conversation: 0,
            record_turn_picks=lambda **_picks: None,
            get_recent_messages=lambda *_args, **_kwargs: [],
        ),
    )

    async def no_secrets(_scope):
        return None

    monkeypatch.setattr(responses, "register_vault_secrets", no_secrets)

    async def delegated(**_kwargs):
        return RouteDecision(route=DELEGATED_AGENTIC, reason="test"), {"correlation_id": "corr-gate"}

    handler._route_request = delegated
    handler._get_harness = lambda: SimpleNamespace(id="anton")

    async def refuse(**_kwargs):
        raise refusal

    monkeypatch.setattr(responses.registry, "start", refuse)
    revoked = []

    async def revoke(correlation_id):
        revoked.append(correlation_id)

    monkeypatch.setattr(responses, "revoke_turn_key_quietly", revoke)
    with pytest.raises(type(refusal)):
        await handler.handle(ResponsesRequest(input="hi", conversation=str(conv_id), stream=True))
    assert revoked == ["corr-gate"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scheduled", "model", "expected"),
    [(True, "pinned-model", DELEGATED_AGENTIC), (True, None, DIRECT_CONTEXT),
     (False, "composer-model", DIRECT_CONTEXT)],
)
async def test_pinned_scheduled_turn_bypasses_direct_answers(monkeypatch, scheduled, model, expected):
    from uuid import uuid4

    import cowork.handlers.responses as responses
    from cowork.schemas.responses import ResponsesRequest

    handler = _routing_handler(monkeypatch)
    handler.schedule_id = str(uuid4()) if scheduled else None
    handler.interactive = not scheduled
    gate_calls = []

    async def binding():
        return RouterBinding(provider=object(), model="router-model", label="openai_compatible"), None

    async def direct(**kwargs):
        gate_calls.append(kwargs)
        return RouteDecision(route=DIRECT_CONTEXT, text="Hi!", reason="test")

    monkeypatch.setattr(handler, "_router_binding", binding)
    monkeypatch.setattr(responses, "_settings_binding", lambda: None)
    monkeypatch.setattr(responses, "decide_route", direct)
    # Keep this focused on request-shape routing, independent of installed skills.
    monkeypatch.setattr(handler, "_reads_always_on_rows", lambda *a, **kw: [])
    if scheduled and model:
        def no_history(*a, **kw):
            raise AssertionError("a pinned scheduled turn must skip router history")
        monkeypatch.setattr(handler, "_read_gate_rows", no_history)

    class Routed(Exception):
        pass

    route = handler._route_request

    async def inspect_route(**kwargs):
        decision, _ = await route(**kwargs)
        assert decision.route == expected
        if expected == DELEGATED_AGENTIC:
            assert decision.reason == "pinned_schedule"
        raise Routed

    monkeypatch.setattr(handler, "_route_request", inspect_route)
    with pytest.raises(Routed):
        await handler.handle(ResponsesRequest(input="Say hi.", model=model, stream=True))
    assert bool(gate_calls) == (expected == DIRECT_CONTEXT)


@pytest.mark.parametrize("request_extra", [
    {"doc_context": {"artifactId": "a" * 32, "title": "Plan", "mode": "edit",
                     "selection": {"blockIds": ["b_12345678"], "quote": "The checkout change needs a security review."}}},
    {"doc_context": {"artifactId": "a" * 32, "title": "Plan", "request": "Shorter, please."}},
    {"output": "doc"},
])
@pytest.mark.asyncio
async def test_a_turn_about_a_doc_goes_to_the_agent_not_the_gate(monkeypatch, request_extra):
    """"Make this more concise" on a selection must edit the doc. Answered
    directly, the rewrite landed in the chat and the doc stayed as it was."""
    from functools import partial

    import cowork.handlers.responses as responses
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.db.units import run_db
    from cowork.schemas.responses import ResponsesRequest
    from cowork.services.conversations import ConversationService

    class _NoHistory(ConversationService):
        def get_ordered_messages(self, *args, **kwargs):
            raise AssertionError("must not read the gate's history")

        def get_recent_messages(self, *args, **kwargs):
            raise AssertionError("must not read the gate's history")

    handler = _routing_handler(monkeypatch)
    monkeypatch.setattr(responses, "ConversationService", _NoHistory)
    request = ResponsesRequest(input="Make this more concise.", **request_extra)

    start = await run_db(
        partial(handler._read_turn_start, request=request, has_disabled_connections=False),
        scope=LOCAL_SCOPE,
    )
    decision, turn_llm = await handler._route_request(
        conversation_id=start.conversation_id,
        harness_input=start.harness_input,
        gate_rows=start.gate_rows,
        has_attachments=False,
        has_doc=responses._turn_needs_doc_agent(request),
    )

    assert start.gate_rows == []
    assert decision.route == DELEGATED_AGENTIC
    assert decision.reason == "doc_context_present"
    assert turn_llm is None


@pytest.mark.parametrize(("doc_context", "needs_agent"), [
    ({"artifactId": "a" * 32, "title": "Plan"}, False),
    ({"artifactId": "a" * 32, "selection": {"blockIds": [], "quote": None}}, False),
    ({"artifactId": "a" * 32, "selection": {"blockIds": ["b_1"]}}, True),
    ({"artifactId": "a" * 32, "selection": {"quote": "GA slips"}}, True),
    ({"artifactId": "a" * 32, "request": "Shorter"}, True),
])
def test_only_a_selection_or_an_edit_request_on_the_open_doc_skips_the_gate(doc_context, needs_agent):
    import cowork.handlers.responses as responses
    from cowork.schemas.responses import ResponsesRequest

    request = ResponsesRequest(input="Thanks!", doc_context=doc_context)
    assert responses._turn_has_doc(request) is True
    assert responses._turn_needs_doc_agent(request) is needs_agent


@pytest.mark.asyncio
async def test_with_a_doc_merely_open_the_llm_gate_decides_and_is_told_a_doc_is_open(monkeypatch):
    """Jev cannot be told about the doc, so the LLM gate decides; it sees one
    short line, never the doc's ids."""
    import cowork.handlers.responses as responses
    from cowork.docs.prompt import doc_context_block
    from cowork.handlers.response_routing import _SYSTEM_PROMPT, DOC_OPEN_MARKER

    handler = _routing_handler(monkeypatch)
    handler._jev_gate = lambda _turn_llm: "jev"
    seen = {}

    async def fake_decide_route(**kwargs):
        seen.update(kwargs)
        return RouteDecision(route=DELEGATED_AGENTIC, reason="test")

    monkeypatch.setattr(responses, "decide_route", fake_decide_route)
    block = doc_context_block({"artifactId": "a" * 32, "title": "Plan"})
    await handler._route_request(
        conversation_id=None,
        gate_rows=[],
        harness_input=[{"type": "text", "text": block}, {"type": "text", "text": "Thanks!"}],
        has_attachments=False,
        doc_open=True,
    )

    assert seen["jev"] is None
    latest = seen["history"][-1]["content"]
    assert DOC_OPEN_MARKER in latest and "Thanks!" in latest and "a" * 32 not in latest
    assert DOC_OPEN_MARKER in _SYSTEM_PROMPT


def test_a_message_carries_the_open_doc_and_the_output_choice_ahead_of_the_words_typed():
    from types import SimpleNamespace

    from cowork.docs.prompt import DOC_OUTPUT_NOTE
    from cowork.handlers.responses import ResponsesHandler
    from cowork.schemas.responses import ResponsesRequest

    request = ResponsesRequest(
        input="Make the risks section shorter",
        doc_context={"artifactId": "33e65fe7f08743aba742e888db31ae1a", "tab": "t_1", "rev": 7,
                     "selection": {"blockIds": ["b_1"], "quote": "GA slips"}},
        output="doc",
    )
    texts = [b["text"] for b in ResponsesHandler._build_harness_input(SimpleNamespace(schedule_timezone=None), request, session=None)]
    assert texts[0].startswith("<doc-view-context>") and '"quote": "GA slips"' in texts[0]
    assert texts[1] == DOC_OUTPUT_NOTE
    assert texts[2] == "Make the risks section shorter"


@pytest.mark.parametrize("request_extra", [
    {"doc_context": {"artifactId": "a" * 32, "title": "Plan", "mode": "edit",
                     "selection": {"blockIds": ["b_12345678"], "quote": "GA slips"}}},
    {"output": "doc"},
])
def test_a_remote_turn_is_answered_without_the_open_doc_or_the_output_choice(monkeypatch, request_extra):
    """Without remote_docs the worker pod has no doc tools: the blocks would have
    the model call tools it doesn't have. Dropped, the turn is any other turn,
    the gate's to answer as well. With remote_docs the pod gets the tools, and
    the blocks stay."""
    from types import SimpleNamespace

    import cowork.handlers.responses as responses
    from cowork.handlers.responses import ResponsesHandler
    from cowork.schemas.responses import ResponsesRequest

    monkeypatch.setenv("COWORK_TURN_BACKEND", "remote")
    remote = ResponsesRequest(input="Make the risks section shorter", stream=True, **request_extra)
    texts = [b["text"] for b in ResponsesHandler._build_harness_input(SimpleNamespace(schedule_timezone=None), remote, session=None)]
    assert texts == ["Make the risks section shorter"]
    assert responses._turn_has_doc(remote) is False

    # With the request's remote_docs decision, the pod gets the doc tools and the blocks.
    kept = ResponsesHandler._build_harness_input(SimpleNamespace(schedule_timezone=None), remote, session=None, remote_docs=True)
    assert len(kept) == 2 and kept[-1]["text"] == "Make the risks section shorter"
    assert responses._turn_has_doc(remote, remote_docs=True) is True

    # A non-streaming turn runs in this process whatever the backend, doc tools and all.
    here = ResponsesRequest(input="Make the risks section shorter", stream=False, **request_extra)
    assert len(ResponsesHandler._build_harness_input(SimpleNamespace(schedule_timezone=None), here, session=None)) == 2
    assert responses._turn_has_doc(here) is True


def test_a_new_conversation_is_titled_by_what_the_person_typed():
    from cowork.docs.prompt import DOC_OUTPUT_NOTE, doc_context_block
    from cowork.handlers.responses import _title_text

    blocks = [
        {"type": "text", "text": doc_context_block({"artifactId": "a" * 32, "title": "Plan", "mode": "edit"})},
        {"type": "text", "text": DOC_OUTPUT_NOTE},
        {"type": "text", "text": "Give me three tips for a good team retro."},
    ]
    assert _title_text(blocks) == "Give me three tips for a good team retro."
    # Nothing typed but the context: still a title, not an empty row.
    assert _title_text(blocks[:1]).startswith("<doc-view-context>")


async def _route_with_note(monkeypatch, *, note, needs_search, project_path=None, attached=()):
    """`_route_request` with Jev deciding direct and the context note `note`
    (a coroutine function, or None for one that never arrives)."""
    import cowork.handlers.responses as responses
    from cowork.handlers import jev_route

    handler = _routing_handler(monkeypatch)

    async def ask(_messages):
        await handler._jev_note()
        return jev_route.JevRoute(direct=True, p_direct=0.9, needs_search=needs_search)

    async def turn_gate(_turn_llm):
        return ask, None

    async def no_binding():
        return None, None

    handler._turn_gate = turn_gate
    monkeypatch.setattr(handler, "_router_binding", no_binding)
    monkeypatch.setattr(handler, "_jev_context_note", note)
    decision, _ = await handler._route_request(
        conversation_id=None, gate_rows=[], harness_input=[{"type": "text", "text": "when was the airplane invented"}],
        has_attachments=False, project_path=project_path, attached_files=attached,
    )
    return handler, decision


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "read_failed"])
async def test_a_context_note_that_cannot_be_read_keeps_the_files_rule(monkeypatch, tmp_path, failure):
    """ENG-6076 review: only a note read whole may relax the rule it replaced."""
    import cowork.handlers.responses as responses
    from cowork.handlers.responses import _ContextNote

    monkeypatch.setattr(responses, "_CONTEXT_NOTE_SECONDS", 0.05)

    async def note(**_kwargs):
        if failure == "timeout":
            await asyncio.sleep(5)
        return _ContextNote(text="Connected connectors: hubspot", complete=False, may_have_files=True)

    # A project that holds a file: what a timed-out note falls back to reading.
    (tmp_path / "pipeline.csv").write_text("x")
    project = str(tmp_path)
    handler, decision = await _route_with_note(monkeypatch, note=note, needs_search=True, project_path=project)

    assert decision.reason == "files_present"
    assert handler._files_fallback is True
    # And a direct answer that needs no web still gets none there.
    handler2, decision2 = await _route_with_note(monkeypatch, note=note, needs_search=False, project_path=project)
    assert decision2.reason == "jev_direct" and handler2._files_fallback is True


@pytest.mark.asyncio
async def test_a_note_that_cannot_be_read_relaxes_nothing_only_when_there_can_be_no_files(monkeypatch):
    from cowork.handlers.responses import _ContextNote

    async def note(**_kwargs):
        return _ContextNote(text="", complete=False, may_have_files=False)

    handler, decision = await _route_with_note(monkeypatch, note=note, needs_search=True, project_path=None)

    assert decision.reason == "jev_direct" and handler._files_fallback is False


@pytest.mark.asyncio
async def test_a_note_read_whole_lets_jev_route_a_web_question_direct(monkeypatch):
    from cowork.handlers.responses import _ContextNote

    async def note(**_kwargs):
        return _ContextNote(text="Files in the current project: a.csv", complete=True, may_have_files=True)

    handler, decision = await _route_with_note(monkeypatch, note=note, needs_search=True)

    assert decision.reason == "jev_direct" and handler._files_fallback is False


@pytest.mark.asyncio
async def test_the_context_note_is_read_only_when_jev_decides(monkeypatch):
    """The LLM gate never reads it, so a turn on another provider pays nothing for it."""
    import cowork.handlers.responses as responses

    handler = _routing_handler(monkeypatch)
    read = []

    async def note(**_kwargs):
        read.append(True)

    async def fake_decide_route(**_kwargs):
        return RouteDecision(route=DELEGATED_AGENTIC, reason="router_declined_direct_response")

    async def no_binding():
        return None, None

    monkeypatch.setattr(handler, "_jev_context_note", note)
    monkeypatch.setattr(handler, "_router_binding", no_binding)
    monkeypatch.setattr(responses, "decide_route", fake_decide_route)
    await handler._route_request(
        conversation_id=None, gate_rows=[], harness_input=[{"type": "text", "text": "hi"}],
        has_attachments=False, project_path="/projects/p",
    )

    assert read == []


@pytest.mark.asyncio
async def test_a_slow_context_note_delays_jev_no_longer_than_its_cap_from_its_own_start(monkeypatch, tmp_path):
    """The note is read beside the gate's key mint, so a slow mint uses its
    cap up; Jev then waits only what is left of it, and decides with the old
    files rule (`_jev_note`)."""
    import time as _time

    import cowork.handlers.responses as responses
    from cowork.handlers import jev_route
    from cowork.handlers.responses import _ContextNote

    monkeypatch.setattr(responses, "_CONTEXT_NOTE_SECONDS", 0.2)
    handler = _routing_handler(monkeypatch)
    asked_at = []

    async def note(**_kwargs):
        await asyncio.sleep(5)
        return _ContextNote(text="never", complete=True, may_have_files=True)

    async def may_decide():
        return True

    async def slow_mint():
        await asyncio.sleep(0.15)
        return None, None

    async def ask(_messages):
        waited = _time.monotonic()
        await handler._jev_note()
        asked_at.append(_time.monotonic() - waited)
        return jev_route.JevRoute(direct=True, p_direct=0.9, needs_search=True)

    async def turn_gate(_turn_llm):
        return ask, None

    handler._turn_gate = turn_gate
    monkeypatch.setattr(handler, "_jev_context_note", note)
    monkeypatch.setattr(handler, "_decision_model_may_decide", may_decide)
    monkeypatch.setattr(handler, "_router_binding", slow_mint)
    (tmp_path / "pipeline.csv").write_text("x")  # the fallback finds a file
    started = _time.monotonic()
    decision, _ = await handler._route_request(
        conversation_id=None, gate_rows=[], harness_input=[{"type": "text", "text": "when was the airplane invented"}],
        has_attachments=False, project_path=str(tmp_path),
    )

    # 0.15 s of the 0.2 s cap went by during the mint: Jev waited the rest only.
    assert asked_at[0] < 0.15
    assert _time.monotonic() - started < 0.5
    assert decision.reason == "files_present"


@pytest.mark.asyncio
async def test_a_note_started_beside_the_mint_is_dropped_when_no_decision_model_decides(monkeypatch):
    import cowork.handlers.responses as responses

    handler = _routing_handler(monkeypatch)
    cancelled = asyncio.Event()

    async def note(**_kwargs):
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    async def may_decide():
        return True

    async def no_binding():
        await asyncio.sleep(0)
        return None, None

    async def fake_decide_route(**_kwargs):
        return RouteDecision(route=DELEGATED_AGENTIC, reason="router_declined_direct_response")

    monkeypatch.setattr(handler, "_jev_context_note", note)
    monkeypatch.setattr(handler, "_decision_model_may_decide", may_decide)
    monkeypatch.setattr(handler, "_router_binding", no_binding)
    monkeypatch.setattr(responses, "decide_route", fake_decide_route)
    await handler._route_request(
        conversation_id=None, gate_rows=[], harness_input=[{"type": "text", "text": "hi"}],
        has_attachments=False, project_path="/projects/p",
    )

    await asyncio.wait_for(cancelled.wait(), 1)
    assert handler._jev_note_task is None


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [
    "My preferred chart color is teal (#008080). Please remember this for my later chats.",
    "Please forget the chart color I told you.",
    "Prefiero verde. Recuerda esto para mis conversaciones.",
    "Prefiro verde. Lembre que gosto de verde.",
])
async def test_memory_requests_precede_the_gate_key_first_take_and_search(monkeypatch, text):
    handler = _routing_handler(monkeypatch)

    def unexpected(*args, **kwargs):
        pytest.fail("A memory request must not start a model call or a search")

    monkeypatch.setattr(handler, "_router_binding", unexpected)
    monkeypatch.setattr(handler, "_start_search", unexpected)
    monkeypatch.setattr("cowork.handlers.responses._start_first_take", unexpected)
    decision, key = await handler._route_request(
        conversation_id=None, gate_rows=[], harness_input=[{"type": "text", "text": text}],
        has_attachments=False, has_disabled_connections=False, first_take=True,
    )
    assert (decision.reason, key) == ("memory_request", None)


def test_incomplete_project_reads_do_not_allow_a_direct_answer(monkeypatch, tmp_path):
    from cowork.services import files

    def truncated(project, *, state):
        state.truncated = True
        yield from ()

    monkeypatch.setattr(files, "walk_ordinary_files", truncated)
    (tmp_path / ".anton").mkdir()
    (tmp_path / ".anton" / "anton.md").write_text(" " * 70000 + "Answer in French")
    result = files.read_project_context(tmp_path, files_known=False, cloud=True)
    assert result.has_files and result.has_instructions
