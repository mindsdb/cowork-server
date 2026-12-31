"""The Jev route gate and the direct answer it routes to.

Jev decides (jev_route), the user's own model answers (direct_answer), and the
streamed producer (ResponsesHandler._produce_answer) saves and frames the turn
or hands it to the agent. The decision's wording and threshold are measured by
scripts/eval_jev_route; these tests pin the wiring around them.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from cowork.common.settings.user_settings import Provider, WebSearchProvider
from cowork.common.structured_logging import make_formatter
from cowork.handlers import direct_answer, jev_route
from cowork.handlers.response_routing import (
    DELEGATED_AGENTIC,
    DIRECT_CONTEXT,
    RouteDecision,
    RouterBinding,
    decide_route,
)
from cowork.handlers.responses import ResponsesHandler
from cowork.services.mindshub_teams import ZdrState
from cowork.streaming.registry import TurnLifecycle
from cowork.turnqueue.producer import TurnLlm
from tests._logging_assertions import assert_log_fields


def _gate_minted(base_url: str) -> dict:
    """The turn context the routing gate hands on: the key it minted, at ``base_url``."""
    return {"llm": TurnLlm(block={"base_url": base_url, "api_key": "turn"}, turn_key_id=None, ttl_seconds=1200)}


_TOOL_ROWS = [
    {"role": "user", "content": "Build me a dashboard of our 2025 sales."},
    {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "query_datasource", "input": {}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "revenue=4812330"}]},
    {"role": "assistant", "content": "Your dashboard is ready. Total revenue was $4.81M."},
]
_RECALL = [*_TOOL_ROWS, {"role": "user", "content": "what were those headline numbers again?"}]


def _route_kwargs(history, **overrides):
    return {
        "history": history,
        "has_non_text_input": False,
        "has_attachments": False,
        **overrides,
    }


def _jev(result: jev_route.JevRoute, seen: list | None = None):
    async def ask(messages):
        if seen is not None:
            seen.append(messages)
        return result
    return ask


# ── decide_route with Jev ──────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_jev_routes_a_recall_after_tool_work_direct():
    """The target case: the previous turn ran tools, but the numbers are in
    its visible reply. The structural rule that sent every such follow-up to
    the agent is the LLM gate's; with Jev, Jev decides from the markers."""
    seen = []
    decision = await decide_route(**_route_kwargs(
        _RECALL, jev=_jev(jev_route.JevRoute(direct=True, p_direct=0.99, model="jev-1.13.0"), seen),
    ))

    assert decision == RouteDecision(
        route=DIRECT_CONTEXT, reason="jev_direct", provider="jev", model="jev-1.13.0", p_direct=0.99,
    )
    # No answer text: the user's model writes it afterwards.
    assert decision.text == ""
    # Jev saw the tool markers, not the tool output.
    assert "[ran tool: query_datasource]" in seen[0][1]["content"]
    assert "revenue=4812330" not in json.dumps(seen[0])


@pytest.mark.asyncio
async def test_jev_needs_agent_delegates_without_a_fallback_flag():
    decision = await decide_route(**_route_kwargs(
        _RECALL, jev=_jev(jev_route.JevRoute(direct=False, p_direct=0.02, model="jev-1.13.0")),
    ))

    assert (decision.route, decision.reason, decision.fallback, decision.p_direct) == (
        DELEGATED_AGENTIC, "jev_needs_agent", False, 0.02,
    )


@pytest.mark.asyncio
async def test_a_jev_timeout_delegates_without_asking_the_llm_gate():
    """The gate's time is spent: asking the LLM gate would only start the agent later."""
    decision = await decide_route(**_route_kwargs(
        _GREETING, jev=_jev(jev_route.JevRoute(error="timeout")),
        binding_factory=lambda: pytest.fail("LLM gate asked"),
    ))

    assert (decision.route, decision.reason, decision.fallback) == (DELEGATED_AGENTIC, "jev_timeout", True)


_GREETING = [{"role": "user", "content": "hi there"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", ["http_403", "http_402", "http_500", "transport_error", "malformed_response"])
async def test_a_refused_or_failed_jev_falls_back_to_the_llm_gate(monkeypatch, error):
    """Jev bills like any MindsHub model: a spent allowance or a restriction on
    the organization is a refusal, and the LLM gate decides instead, so the
    turn keeps its direct answer rather than running the agent."""
    from cowork.handlers import response_routing

    asked = []

    async def fake_gate(binding, *, history, **_kwargs):
        asked.append((binding.model, history))
        return "Hello! How can I help?"

    monkeypatch.setattr(response_routing, "_gate", fake_gate)
    binding = RouterBinding(provider=object(), model="mindshub_air", label="minds-cloud")

    decision = await decide_route(**_route_kwargs(
        _GREETING, jev=_jev(jev_route.JevRoute(error=error)), binding=binding,
    ))

    assert (decision.route, decision.reason, decision.text) == (
        DIRECT_CONTEXT, "router_direct_response", "Hello! How can I help?",
    )
    assert decision.model == "mindshub_air"
    assert [model for model, _history in asked] == ["mindshub_air"]


@pytest.mark.asyncio
async def test_a_failed_jev_skips_the_llm_gate_when_it_may_not_fall_back():
    """Under ZDR the LLM gate's MindsHub model is refused: the turn goes to the agent."""
    decision = await decide_route(**_route_kwargs(
        _GREETING, jev=_jev(jev_route.JevRoute(error="http_500")),
        binding_factory=lambda: pytest.fail("LLM gate asked"),
        jev_may_fall_back=_says(False),
    ))

    assert (decision.route, decision.reason, decision.fallback) == (DELEGATED_AGENTIC, "jev_http_500", True)


@pytest.mark.asyncio
async def test_a_decided_jev_never_asks_whether_it_may_fall_back():
    decision = await decide_route(**_route_kwargs(
        _GREETING, jev=_jev(jev_route.JevRoute(direct=True, p_direct=0.9)),
        jev_may_fall_back=lambda: pytest.fail("asked whether it may fall back"),
    ))

    assert decision.reason == "jev_direct"


def _says(value):
    async def answer():
        return value
    return answer


@pytest.mark.asyncio
async def test_the_llm_gate_fallback_keeps_the_prior_tools_rule():
    """The LLM gate was measured with the structural rule, so its fallback
    keeps it: a follow-up to tool work runs the agent."""
    decision = await decide_route(**_route_kwargs(
        _RECALL, jev=_jev(jev_route.JevRoute(error="http_403")),
        binding_factory=lambda: pytest.fail("LLM gate asked"),
    ))

    assert decision.reason == "prior_turn_ran_tools"


@pytest.mark.asyncio
async def test_jev_passes_on_whether_the_answer_needs_a_web_search():
    decision = await decide_route(**_route_kwargs(
        _GREETING, jev=_jev(jev_route.JevRoute(direct=True, p_direct=0.9, needs_search=False)),
    ))

    assert decision.needs_search is False


@pytest.mark.asyncio
async def test_code_checks_still_delegate_before_jev_is_asked():
    seen = []
    ask = _jev(jev_route.JevRoute(direct=True, p_direct=1.0), seen)

    file_turn = await decide_route(**_route_kwargs([{"role": "user", "content": "what's in q3.xlsx?"}], jev=ask))
    attachment_turn = await decide_route(**_route_kwargs(_RECALL, jev=ask, has_attachments=True))

    assert file_turn.reason == "explicit_file_context"
    assert attachment_turn.reason == "attachments_present"
    assert seen == []


@pytest.mark.asyncio
async def test_the_llm_gate_keeps_the_prior_tools_rule():
    """Without Jev (providers other than MindsHub), a follow-up to tool work
    still delegates before any model is asked."""
    decision = await decide_route(**_route_kwargs(_RECALL, binding_factory=lambda: pytest.fail("gate asked")))

    assert decision.reason == "prior_turn_ran_tools"


# ── ResponsesHandler._jev_gate ─────────────────────────────────────────────


def _settings(*, planning=Provider.MINDS_CLOUD, enabled=True, model="opus-5-5", own=None, router=None):
    from pydantic import SecretStr

    own = own or {}
    return SimpleNamespace(
        resolved_planning_provider=planning,
        resolved_router_provider=router or planning,
        jev_decisions_enabled=enabled,
        minds_url="https://api.mindshub.ai",
        resolved_planning_model=model,
        decision_model_url=own.get("url", ""),
        decision_model_api_key=SecretStr(own["key"]) if own.get("key") else None,
        decision_model=own.get("model", "jev"),
        # Where searches run when unset: MindsHub on MindsHub, else none.
        resolved_web_search_provider=WebSearchProvider.MINDSHUB if planning is Provider.MINDS_CLOUD else WebSearchProvider.NONE,
        web_search_api_key=None, web_search_base_url="",
    )


def _gate(monkeypatch, settings, *, stored_key=None):
    import cowork.handlers.responses as responses

    monkeypatch.setattr(responses, "get_user_settings", lambda *_a, **_k: settings)
    monkeypatch.setattr(responses, "inference_api_key_str", lambda *_a, **_k: stored_key or "")
    return ResponsesHandler()


async def _asked(monkeypatch, handler, turn_llm=None):
    """The decide() arguments the gate's callable passes, or None when there is no callable."""
    seen = {}

    async def fake_decide(**kwargs):
        seen.update(kwargs)
        return jev_route.JevRoute(direct=True, p_direct=0.9)

    monkeypatch.setattr(jev_route, "decide", fake_decide)
    ask = handler._jev_gate(turn_llm)
    if not callable(ask):
        return ask
    await ask([{"role": "user", "content": "hi"}])
    return seen


def test_jev_gate_leaves_other_providers_on_the_llm_gate(monkeypatch):
    handler = _gate(monkeypatch, _settings(planning=Provider.ANTHROPIC), stored_key="k")

    assert handler._jev_gate(None) is None


def test_jev_gate_is_off_when_the_organization_opted_out(monkeypatch):
    handler = _gate(monkeypatch, _settings(enabled=False), stored_key="k")

    assert handler._jev_gate(_gate_minted("https://x/v1")) == "off"


def test_jev_gate_without_a_key_falls_back_to_the_llm_gate(monkeypatch):
    handler = _gate(monkeypatch, _settings(), stored_key=None)

    assert handler._jev_gate(None) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("turn_llm", "stored_key", "target"), [
    # A remote turn asks on the key the gate minted for it.
    (_gate_minted("https://minds.example/v1"), "stored",
     jev_route.JevTarget(url="https://minds.example/v1/decisions", api_key="turn", mindshub_gateway=True)),
    # The desktop asks on the stored key, at the chat base URL.
    (None, "stored", jev_route.JevTarget(url="https://api.mindshub.ai/v1/decisions", api_key="stored", mindshub_gateway=True)),
])
async def test_jev_gate_asks_on_the_turns_key(monkeypatch, turn_llm, stored_key, target):
    seen = await _asked(monkeypatch, _gate(monkeypatch, _settings(), stored_key=stored_key), turn_llm)

    assert seen["target"] == target
    assert (seen["model"], seen["timeout_seconds"], seen["min_p_direct"]) == ("jev", 3.0, 0.5)


# ── ResponsesHandler._turn_gate (ZDR) ──────────────────────────────────────

_OWN = {"url": "https://own.example/decide", "key": "own-key"}


def _zdr(monkeypatch, on: bool) -> list[str]:
    """ZDR's answer for every caller; returns the bearers it was asked with."""
    import cowork.handlers.responses as responses

    asked = []

    async def zdr_state(*, bearer_token, org_id, user_id):
        asked.append(bearer_token)
        return ZdrState.ON if on else ZdrState.OFF

    monkeypatch.setattr(responses.mindshub_zdr, "zdr_state", zdr_state)
    return asked


@pytest.mark.asyncio
@pytest.mark.parametrize(("on", "gated"), [(True, False), (False, True)])
async def test_turn_gate_skips_jev_under_zdr(monkeypatch, on, gated):
    handler = _gate(monkeypatch, _settings(), stored_key="k")
    asked = _zdr(monkeypatch, on)

    jev, may_fall_back = await handler._turn_gate(None)

    assert callable(jev) is gated
    assert (jev == "zdr_on") is on
    assert may_fall_back is None
    assert asked == ["k"]


@pytest.mark.asyncio
@pytest.mark.parametrize("settings", [_settings(planning=Provider.ANTHROPIC), _settings(enabled=False)])
async def test_turn_gate_reads_no_zdr_for_the_llm_gate_or_jev_off(monkeypatch, settings):
    handler = _gate(monkeypatch, settings, stored_key="k")
    asked = _zdr(monkeypatch, True)

    jev, _may_fall_back = await handler._turn_gate(None)

    assert jev in (None, "off")
    assert asked == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("on", "expected"), [(True, "zdr_on"), (False, None)])
async def test_turn_gate_skips_the_llm_gate_on_mindshub_under_zdr(monkeypatch, on, expected):
    # Turns answer elsewhere but the LLM gate's model is on MindsHub, which ZDR refuses.
    handler = _gate(monkeypatch, _settings(planning=Provider.ANTHROPIC, router=Provider.MINDS_CLOUD), stored_key="k")
    asked = _zdr(monkeypatch, on)

    jev, may_fall_back = await handler._turn_gate(None)

    assert (jev, may_fall_back) == (expected, None)
    assert asked == ["k"]


@pytest.mark.asyncio
@pytest.mark.parametrize("on", [True, False])
async def test_turn_gate_keeps_the_orgs_own_model_but_not_the_llm_fallback_under_zdr(monkeypatch, on):
    handler = _gate(monkeypatch, _settings(own=_OWN), stored_key="k")
    asked = _zdr(monkeypatch, on)

    jev, may_fall_back = await handler._turn_gate(None)

    assert callable(jev)
    # Read only when the decision fails, so a working own model costs no auth call.
    assert asked == []
    assert await may_fall_back() is not on


@pytest.mark.asyncio
async def test_turn_gate_lets_the_own_model_fall_back_off_mindshub(monkeypatch):
    handler = _gate(monkeypatch, _settings(own=_OWN, router=Provider.ANTHROPIC), stored_key="k")
    _zdr(monkeypatch, True)

    jev, may_fall_back = await handler._turn_gate(None)

    assert callable(jev) and may_fall_back is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("org_mode", "bearer", "turn_llm", "expected"), [
    # The web asks as the caller.
    (True, "caller-jwt", _gate_minted("https://minds.example/v1"), "caller-jwt"),
    # A turn with no caller present (a scheduled run) asks on its minted key.
    (True, "", _gate_minted("https://minds.example/v1"), "turn"),
    # The desktop asks on its MindsHub key; the loopback bearer is never sent.
    (False, "loopback-token", None, "stored"),
])
async def test_zdr_on_asks_with_the_callers_credential(monkeypatch, org_mode, bearer, turn_llm, expected):
    from cowork.db.scoped import TenantScope

    handler = _gate(monkeypatch, _settings(), stored_key="stored")
    handler.scope = TenantScope(org_mode=org_mode, org_id="o" if org_mode else None)
    handler.mindshub_bearer = bearer
    asked = _zdr(monkeypatch, False)

    assert await handler.zdr_on(turn_llm) is False
    assert asked == [expected]


def _background_turn(monkeypatch, *, zdr: bool):
    """A hosted turn with no caller token, such as a scheduled run, and the bearers ZDR was read with."""
    from cowork.db.scoped import TenantScope

    handler = _gate(monkeypatch, _settings())
    handler.harness_name = "anton"
    handler.scope = TenantScope(org_mode=True, org_id="o")
    handler.mindshub_bearer = ""
    return handler, _zdr(monkeypatch, zdr)


@pytest.mark.asyncio
@pytest.mark.parametrize(("zdr", "reason"), [(False, "jev_direct"), (True, "zdr_on")])
async def test_a_background_turn_is_routed_on_the_key_the_gate_minted(monkeypatch, zdr, reason):
    handler, asked = _background_turn(monkeypatch, zdr=zdr)
    minted = _gate_minted("https://minds.example/v1")

    async def router_binding():
        return None, minted

    async def decide(**_kwargs):
        return jev_route.JevRoute(direct=True, p_direct=0.9)

    handler._router_binding = router_binding
    monkeypatch.setattr(jev_route, "decide", decide)
    decision, turn_llm = await handler._route_request(
        conversation_id=None,
        gate_rows=[],
        harness_input=[{"type": "text", "text": "hi"}],
        has_attachments=False,
    )

    assert (decision.reason, decision.fallback) == (reason, False)
    # The turn reuses the key: a failed gate would have revoked it.
    assert turn_llm is minted
    assert asked == ["turn"]


@pytest.mark.asyncio
async def test_a_background_turns_quiet_zdr_read_uses_the_minted_key(monkeypatch):
    handler, asked = _background_turn(monkeypatch, zdr=True)

    assert await handler._zdr_state_quietly(_gate_minted("https://minds.example/v1")) is ZdrState.ON
    assert asked == ["turn"]


def _turn_gate(jev, may_fall_back=None):
    async def turn_gate(_turn_llm):
        return jev, may_fall_back
    return turn_gate


@pytest.mark.asyncio
async def test_route_request_under_zdr_runs_the_agent_without_a_gate(monkeypatch):
    import cowork.handlers.responses as responses

    handler = ResponsesHandler()
    handler.harness_name = "anton"
    handler._turn_gate = _turn_gate("zdr_on")

    async def no_gate(**_kwargs):
        pytest.fail("the gate must not run under ZDR")

    monkeypatch.setattr(responses, "decide_route", no_gate)
    decision, _turn_llm = await handler._route_request(
        conversation_id=None,
        gate_rows=[],
        harness_input=[{"type": "text", "text": "hi"}],
        has_attachments=False,
    )

    assert (decision.route, decision.reason) == (DELEGATED_AGENTIC, "zdr_on")


@pytest.mark.asyncio
async def test_route_request_with_jev_off_runs_the_agent_without_a_gate(monkeypatch):
    import cowork.handlers.responses as responses

    handler = ResponsesHandler()
    handler.harness_name = "anton"
    handler._turn_gate = _turn_gate("off")

    async def no_gate(**_kwargs):
        pytest.fail("the gate must not run when Jev is off")

    monkeypatch.setattr(responses, "decide_route", no_gate)
    decision, _turn_llm = await handler._route_request(
        conversation_id=None,
        gate_rows=[],
        harness_input=[{"type": "text", "text": "hi"}],
        has_attachments=False,
    )

    assert (decision.route, decision.reason) == (DELEGATED_AGENTIC, "jev_disabled")


@pytest.mark.asyncio
async def test_route_request_hands_the_jev_gate_to_decide_route(monkeypatch):
    import cowork.handlers.responses as responses

    handler = ResponsesHandler()
    handler.harness_name = "anton"
    ask = _jev(jev_route.JevRoute(direct=True, p_direct=0.9))
    may_fall_back = _says(False)
    handler._turn_gate = _turn_gate(ask, may_fall_back)
    seen = {}

    async def fake_decide_route(**kwargs):
        seen.update(kwargs)
        return RouteDecision(route=DIRECT_CONTEXT, reason="jev_direct", provider="jev", p_direct=0.9)

    monkeypatch.setattr(responses, "decide_route", fake_decide_route)
    decision, _turn_llm = await handler._route_request(
        conversation_id=None,
        gate_rows=[],
        harness_input=[{"type": "text", "text": "hi"}],
        has_attachments=False,
    )

    assert seen["jev"] is ask
    assert seen["jev_may_fall_back"] is may_fall_back
    assert decision.reason == "jev_direct"


@pytest.mark.asyncio
@pytest.mark.parametrize("may_fall_back", [False, True])
async def test_a_doc_open_turn_skips_the_llm_gate_when_it_may_not_fall_back(monkeypatch, may_fall_back):
    """A doc-open turn goes to the LLM gate instead of the org's own model; under ZDR
    that gate's MindsHub model is refused, so the agent decides."""
    import cowork.handlers.responses as responses

    handler = ResponsesHandler()
    handler.harness_name = "anton"
    asked = []

    async def fall_back():
        asked.append(True)
        return may_fall_back

    handler._turn_gate = _turn_gate(_jev(jev_route.JevRoute(direct=True, p_direct=0.9)), fall_back)
    seen = {}

    async def fake_decide_route(**kwargs):
        seen.update(kwargs)
        return RouteDecision(route=DIRECT_CONTEXT, reason="llm_direct")

    monkeypatch.setattr(responses, "decide_route", fake_decide_route)
    decision, _turn_llm = await handler._route_request(
        conversation_id=None,
        gate_rows=[],
        harness_input=[{"type": "text", "text": "hi"}],
        has_attachments=False,
        doc_open=True,
    )

    assert asked == [True]
    if may_fall_back:
        assert seen["jev"] is None
        assert decision.reason == "llm_direct"
    else:
        assert seen == {}
        assert (decision.route, decision.reason) == (DELEGATED_AGENTIC, "zdr_on")


# ── direct_answer ──────────────────────────────────────────────────────────


class _Provider:
    """A streaming provider scripted with anton stream events, or a delay."""

    def __init__(self, events=(), *, delay=0.0, raise_after=None):
        self.events = list(events)
        self.delay = delay
        self.raise_after = raise_after
        self.calls = []
        self.closed = False

    def native_web_tools(self):
        return {"web_search", "web_fetch"}

    def stream(self, **kwargs):
        self.calls.append(kwargs)
        return self._events()

    async def _events(self):
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            for i, event in enumerate(self.events):
                if self.raise_after is not None and i == self.raise_after:
                    raise RuntimeError("stream broke")
                yield event
        finally:
            self.closed = True


def _text(text):
    from anton.core.llm.provider import StreamTextDelta

    return StreamTextDelta(text=text)


def _complete(tool_calls=(), stop_reason="end_turn", model=None):
    from anton.core.llm.provider import StreamComplete

    return StreamComplete(response=SimpleNamespace(
        content="", tool_calls=list(tool_calls), stop_reason=stop_reason, model=model,
    ))


def _tool_start():
    from anton.core.llm.provider import StreamToolUseStart

    return StreamToolUseStart(id="t1", name="delegate")


def _binding(provider, model="opus-5-5"):
    return RouterBinding(provider=provider, model=model, label="minds_cloud")


@pytest.mark.asyncio
async def test_start_answer_releases_checked_text_in_provider_order():
    provider = _Provider([_text("Revenue was "), _text("$4.81M."), _complete()])

    answer = await direct_answer.start_answer(_binding(provider), history=_RECALL)

    assert provider.closed
    assert answer.first_text == "Revenue was "
    assert [t async for t in answer.rest()] == ["$4.81M."]
    call = provider.calls[0]
    assert call["model"] == "opus-5-5"
    assert [t["name"] for t in call["tools"]] == ["delegate"]
    # Web search runs on the gateway, so the model can answer current facts.
    assert call["native_web_tools"] == {"web_search", "web_fetch"}
    assert "opus-5-5" in call["system"]
    # No effort picked: the provider's default.
    assert call["reasoning_effort"] is None


@pytest.mark.asyncio
async def test_start_answer_runs_at_the_composers_reasoning_effort():
    """The effort the user picked reaches their model, which also keeps
    MindsHub from classifying an Air pick a second time."""
    provider = _Provider([_text("Hi."), _complete()])
    binding = RouterBinding(provider=provider, model="mindshub_air", label="minds_cloud", reasoning_effort="low")

    await direct_answer.start_answer(binding, history=_RECALL)

    assert provider.calls[0]["reasoning_effort"] == "low"


@pytest.mark.asyncio
async def test_start_answer_in_the_apps_language_still_delegates_saying_why():
    """The app's language reaches the answer's system prompt, and
    an answer that hands the turn over still says why (Delegated)."""
    from anton.core.llm.provider import StreamToolUseStart

    from cowork.common.ui_locale import reply_language_line

    provider = _Provider([StreamToolUseStart(id="t", name="delegate"), _complete()])

    answer = await direct_answer.start_answer(_binding(provider), history=_RECALL, ui_locale="es")

    assert answer == direct_answer.Delegated("tool_call")
    assert provider.calls[0]["system"].endswith(reply_language_line("es"))


@pytest.mark.asyncio
async def test_start_answer_delegates_on_a_tool_call():
    from anton.core.llm.provider import StreamToolUseStart

    provider = _Provider([StreamToolUseStart(id="t", name="delegate"), _complete()])

    assert await direct_answer.start_answer(_binding(provider), history=_RECALL) == direct_answer.Delegated("tool_call")
    assert provider.closed


@pytest.mark.asyncio
@pytest.mark.parametrize(("events", "why"), [
    ([_complete(tool_calls=[SimpleNamespace(name="delegate")])], "tool_call"),
    ([_text("   "), _complete()], "empty"),
    ([_text("Only a partial sentence")], "cut_off"),
    ([], "empty"),
])
async def test_start_answer_delegates_without_a_complete_text_answer(events, why):
    assert await direct_answer.start_answer(_binding(_Provider(events)), history=_RECALL) == direct_answer.Delegated(why)


@pytest.mark.asyncio
async def test_start_answer_delegates_on_a_failure_before_text():
    provider = _Provider([_text("never")], raise_after=0)

    assert await direct_answer.start_answer(_binding(provider), history=_RECALL) == direct_answer.Delegated("failed")


@pytest.mark.asyncio
async def test_start_answer_delegates_when_the_first_event_is_late(monkeypatch):
    monkeypatch.setattr(direct_answer, "_FIRST_EVENT_SECONDS", 0.01)
    provider = _Provider([_text("late")], delay=0.5)

    assert await direct_answer.start_answer(_binding(provider), history=_RECALL) == direct_answer.Delegated("timeout")
    assert provider.closed


@pytest.mark.asyncio
async def test_start_answer_waits_less_when_jev_expects_no_web_search(monkeypatch, owned_logger):
    """A wrong direct route reaches the agent sooner when no search runs
    before the first text; web search stays available either way."""
    import logging

    monkeypatch.setattr(direct_answer, "_FIRST_EVENT_SECONDS", 5.0)
    monkeypatch.setattr(direct_answer, "_FIRST_EVENT_NO_SEARCH_SECONDS", 0.01)
    late = _Provider([_text("late")], delay=0.5)
    logged = owned_logger(direct_answer.__name__, level=logging.WARNING)

    assert await direct_answer.start_answer(
        _binding(late), history=_RECALL, needs_search=False,
    ) == direct_answer.Delegated("timeout")
    assert late.calls[0]["native_web_tools"] == {"web_search", "web_fetch"}
    # As the hosted JSON log prints it: the timeout line names its budget.
    assert_log_fields(
        logged.output(), event="direct_answer_timeout", timeout_seconds=0.01, needs_search=False,
    )

    searching = _Provider([_text("Sunny, 21C."), _complete()], delay=0.05)
    answer = await direct_answer.start_answer(_binding(searching), history=_RECALL, needs_search=True)
    assert answer.first_text == "Sunny, 21C."


@dataclass
class _WebToolsDropped:
    tools: frozenset[str]


@pytest.fixture
def web_tools_dropped(monkeypatch):
    """Anton's event for web tools the gateway dropped, which the locked anton may predate."""
    from anton.core.llm import provider

    monkeypatch.setattr(provider, "StreamWebToolsDropped", _WebToolsDropped, raising=False)
    return lambda *tools: _WebToolsDropped(tools=frozenset(tools))


@pytest.mark.asyncio
async def test_start_answer_delegates_when_the_search_it_needs_was_dropped(web_tools_dropped):
    provider = _Provider([web_tools_dropped("web_search"), _text("From memory."), _complete()])

    assert await direct_answer.start_answer(_binding(provider), history=_RECALL, needs_search=True) == direct_answer.Delegated("search_dropped")
    assert provider.closed and len(provider.calls) == 1


@pytest.mark.asyncio
async def test_start_answer_asks_again_without_a_dropped_search_it_does_not_need(web_tools_dropped):
    """The second prompt no longer promises a search, so current facts delegate."""
    provider = _Provider([web_tools_dropped("web_search", "web_fetch"), _text("$4.81M."), _complete()])

    answer = await direct_answer.start_answer(_binding(provider), history=_RECALL, needs_search=False)

    assert answer.first_text == "$4.81M."
    first, second = provider.calls
    assert first["native_web_tools"] == {"web_search", "web_fetch"}
    assert second["native_web_tools"] == {"web_fetch"}
    assert direct_answer._WEB_ON in first["system"]
    assert direct_answer._WEB_OFF in second["system"]


@pytest.mark.asyncio
async def test_start_answer_ignores_a_dropped_fetch_alone(web_tools_dropped):
    provider = _Provider([web_tools_dropped("web_fetch"), _text("$4.81M."), _complete()])

    answer = await direct_answer.start_answer(_binding(provider), history=_RECALL)

    assert answer.first_text == "$4.81M." and len(provider.calls) == 1


def test_first_event_budget_is_shorter_without_a_search():
    assert direct_answer.first_event_seconds(needs_search=False) < direct_answer.first_event_seconds(needs_search=True)


@pytest.mark.asyncio
async def test_the_answer_sees_more_history_than_the_gate():
    """A long reply the gate would cut at 1,500 chars reaches the answer whole:
    recalling it is what the direct path is for."""
    long_reply = "Headline numbers. " + "detail " * 400 + "Churn was 3.1%."
    history = [
        {"role": "user", "content": "analyse it"},
        {"role": "assistant", "content": long_reply},
        {"role": "user", "content": "what was churn again?"},
    ]
    provider = _Provider([_text("3.1%"), _complete()])

    await direct_answer.start_answer(_binding(provider), history=history)

    assert provider.calls[0]["messages"][1]["content"] == long_reply.strip()


@pytest.mark.asyncio
async def test_complete_answer_joins_the_text_or_delegates():
    assert await direct_answer.complete_answer(
        _binding(_Provider([_text("Hi "), _text("there."), _complete(model="claude-opus-5-5")])), history=_RECALL,
    ) == direct_answer.CompletedAnswer(text="Hi there.", served_model="claude-opus-5-5")
    # A failure part way, with nothing saved yet, still delegates.
    assert await direct_answer.complete_answer(
        _binding(_Provider([_text("Hi "), _text("there.")], raise_after=1)), history=_RECALL,
    ) == direct_answer.Delegated("failed")


def test_system_prompt_carries_the_product_facts_without_recall_skill():
    """The direct model has no skills, so the product facts the agent would
    recall come inline, and the line telling it to recall them does not."""
    prompt = direct_answer.system_prompt(model="opus-5-5")

    assert "COWORK — PRODUCT FACTS" in prompt
    assert "recall_skill" not in prompt
    assert "Serving model: opus-5-5" in prompt


def test_system_prompt_keeps_greetings_off_the_delegate_tool():
    """With the line telling it never to deny a capability and to
    call the delegate tool instead, mindshub_air called the tool on about half
    of plain greetings ("Hi", "Hello!"), each a 12 to 16 s agent turn. One line
    telling it to answer a greeting itself brought that back to staging's
    rate, and requests to save something or read a file still delegate, a
    greeting in front included. Both lines stay."""
    prompt = " ".join(direct_answer.system_prompt(model="mindshub_air").split())

    assert "Reply to a greeting or small talk yourself, briefly." in prompt
    assert (
        "Never say you can't save, remember, search, look up or access something, "
        "or open or read the user's files: call the delegate tool instead."
    ) in prompt


# ── ResponsesHandler._answer_binding ───────────────────────────────────────


def test_answer_binding_uses_the_composer_pick_on_the_minted_key(monkeypatch):
    from anton.core.llm.openai import OpenAIProvider

    handler = _gate(monkeypatch, _settings(model="sonnet-5-5"))
    binding = handler._answer_binding(
        model="opus-5-5", reasoning_effort="high",
        turn_llm=_gate_minted("https://minds.example/v1"),
    )

    assert binding.model == "opus-5-5"
    assert binding.reasoning_effort == "high"
    assert isinstance(binding.provider, OpenAIProvider)
    assert binding.provider.native_web_tools() == {"web_search", "web_fetch"}


@pytest.mark.parametrize(("pick", "answering", "saved_model", "expected"), [
    (None, None, "sonnet-5-5", "low"),
    ("sonnet-5-5", "sonnet-5-5", "sonnet-5-5", "low"),
    (None, "opus-5-5", "sonnet-5-5", None),
])
def test_answer_binding_on_the_minted_key_takes_the_saved_planning_effort(
    monkeypatch, pick, answering, saved_model, expected,
):
    """As a web turn does: the saved effort applies only while the saved
    planning model is the one answering."""
    settings = _settings(model=answering or saved_model)
    settings.planning_model = saved_model
    settings.planning_reasoning_effort = "low"
    handler = _gate(monkeypatch, settings)
    binding = handler._answer_binding(
        model=pick, turn_llm=_gate_minted("https://minds.example/v1"),
    )

    assert binding.reasoning_effort == expected


def test_answer_binding_keeps_the_composer_pick_over_the_saved_effort(monkeypatch):
    settings = _settings(model="sonnet-5-5")
    settings.planning_model = "sonnet-5-5"
    settings.planning_reasoning_effort = "low"
    handler = _gate(monkeypatch, settings)
    binding = handler._answer_binding(
        model=None, reasoning_effort="high", turn_llm=_gate_minted("https://minds.example/v1"),
    )

    assert binding.reasoning_effort == "high"


@pytest.mark.parametrize(("pick", "saved", "expected"), [
    ("max", "low", "low"),
    ("max", None, None),
    ("high", "low", "high"),
])
def test_answer_binding_on_the_minted_key_checks_the_pick_before_the_saved_effort(
    monkeypatch, pick, saved, expected,
):
    """The order a web turn uses: a pick the model offers, else the saved
    effort it offers, else its default. A stale Max doesn't skip past Low."""
    import cowork.turnqueue.producer as prod
    from cowork.db.scoped import TenantScope

    monkeypatch.setattr(
        prod, "advertised_levels", lambda model, _catalog: ["low", "high"] if model == "sonnet-5-5" else None,
    )
    monkeypatch.setattr(prod, "cached_org_model_catalog", lambda **_kw: object())
    settings = _settings(model="sonnet-5-5")
    settings.planning_model = "sonnet-5-5"
    settings.planning_reasoning_effort = saved
    handler = _gate(monkeypatch, settings)
    handler.scope = TenantScope(org_mode=True, org_id="o1", user_id="u1")
    binding = handler._answer_binding(
        model=None, reasoning_effort=pick, turn_llm=_gate_minted("https://minds.example/v1"),
    )

    assert binding.reasoning_effort == expected


def test_answer_binding_falls_back_to_the_planning_model_on_stored_settings(monkeypatch):
    import cowork.handlers.responses as responses

    handler = _gate(monkeypatch, _settings(model="sonnet-5-5"))
    planning = object()
    seen = {}

    def fake_client(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(planning_provider=planning)

    monkeypatch.setattr(responses, "build_llm_client", fake_client)
    binding = handler._answer_binding(model=None, turn_llm=None)

    assert (binding.model, binding.provider, seen["model_override"]) == ("sonnet-5-5", planning, None)


# ── ResponsesHandler._produce_answer, against the test database ────────────


class _Buffer:
    def __init__(self):
        self.frames: list[str] = []
        self.status = None

    @property
    def is_closed(self):
        return self.status is not None

    async def append(self, _kind, data):
        self.frames.append(data["sse"])

    async def close(self, status):
        if self.status is None:
            self.status = status


def _events(buffer):
    return [frame.split("\n", 1)[0].removeprefix("event: ") for frame in buffer.frames]


def _payload(frame):
    return json.loads(frame.split("data: ", 1)[1].strip())


async def _conversation():
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.db.units import run_db
    from cowork.services.conversations import ConversationService
    from cowork.services.projects import GENERAL_PROJECT_ID

    def seed(session):
        return ConversationService(session).create_conversation("topic", project_id=GENERAL_PROJECT_ID).id

    return await run_db(seed, scope=LOCAL_SCOPE)


async def _rows(conversation_id):
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.db.units import run_db
    from cowork.services.conversations import ConversationService

    def read(session):
        messages = ConversationService(session).get_ordered_messages(conversation_id, include_pending=True)
        return [(m.role, m.content, m.pending, m.harness) for m in messages]

    return await run_db(read, scope=LOCAL_SCOPE)


async def _answer_events(conversation_id):
    """The saved events of the conversation's answer, in order."""
    from cowork.models.message_event import MessageEvent
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.db.units import run_db
    from cowork.services.conversations import ConversationService

    def read(session):
        messages = ConversationService(session).get_ordered_messages(conversation_id, include_pending=True)
        answer = next(m for m in messages if m.role == "assistant")
        rows = session.exec(session.select(MessageEvent).where(MessageEvent.message_id == answer.id)).all()
        return [r.event_data for r in sorted(rows, key=lambda r: r.sequence_number)]

    return await run_db(read, scope=LOCAL_SCOPE)


async def _answer(chunks, *, raise_after=None, delay=0.0, served=None):
    async def events():
        for i, chunk in enumerate(chunks):
            if delay:
                await asyncio.sleep(delay)
            if raise_after is not None and i == raise_after:
                raise RuntimeError("stream broke")
            yield chunk

    stream = events()
    first = await anext(stream)
    return SimpleNamespace(first_text=first, rest=lambda: stream, close=stream.aclose, served_model=served)


async def _produce(
    monkeypatch, conversation_id, answer, *, delegate=None, lifecycle=None, started=None, first_take=None,
    gate_key=None, model="opus-5-5",
):
    from cowork.streaming.registry import TurnLifecycle

    lifecycle = lifecycle or TurnLifecycle()

    async def fake_start(_binding, *, history, needs_search=True, ui_locale=None, sources=None, has_files=False, unattended=False):
        if started is not None:
            # An answer that has not started yet: wait to be stopped.
            started.set()
            await asyncio.Event().wait()
        return answer

    monkeypatch.setattr(direct_answer, "start_answer", fake_start)
    handler = ResponsesHandler()
    handler.harness_name = "anton"
    buffer = _Buffer()
    coro = handler._produce_answer(
        lifecycle=lifecycle,
        conv_id=conversation_id,
        original_content="what were those headline numbers again?",
        question="what were those headline numbers again?",
        route=RouteDecision(route=DIRECT_CONTEXT, reason="jev_direct", provider="jev", p_direct=0.99),
        binding=_binding(_Provider(), model=model),
        history=_RECALL,
        trace_metadata={},
        buffer=buffer,
        delegate=delegate or (lambda _why: pytest.fail("must not delegate")),
        first_take=first_take,
        gate_key=gate_key,
    )
    return handler, buffer, coro


@pytest.mark.asyncio
async def test_produce_answer_streams_then_saves_the_turn(monkeypatch):
    conversation_id = await _conversation()
    answer = await _answer(["Revenue was ", "$4.81M, ", "up 14.2%."])
    _handler, buffer, coro = await _produce(monkeypatch, conversation_id, answer)

    await coro

    assert _events(buffer) == [
        "response.created",
        "response.output_text.delta",
        "response.output_text.delta",
        "response.output_text.delta",
        "response.memory_read",
        "response.figure_sources",
        "response.completed",
    ]
    assert buffer.status == "completed"
    created = _payload(buffer.frames[0])
    assert (created["harness"], created["response"]["model"]) == ("cowork-direct", "opus-5-5")
    deltas = [_payload(f) for f in buffer.frames if f.startswith("event: response.output_text.delta")]
    assert "".join(d["delta"] for d in deltas) == "Revenue was $4.81M, up 14.2%."
    assert {d["response_route_reason"] for d in deltas} == {"jev_direct"}
    completed = _payload(buffer.frames[-1])
    assert completed["assistant_message_id"]
    # The question and the answer land together, the question no longer pending.
    assert await _rows(conversation_id) == [
        ("user", "what were those headline numbers again?", False, None),
        ("assistant", "Revenue was $4.81M, up 14.2%.", False, "cowork-direct"),
    ]
    assert created["user_message_id"]


@pytest.mark.asyncio
async def test_a_direct_answer_on_a_router_names_the_model_that_wrote_it(monkeypatch):
    """ENG-5543: Auto's direct answers get the same label as its agent turns."""
    conversation_id = await _conversation()
    answer = await _answer(["Paris."], served="claude-sonnet-5-5")
    handler, buffer, coro = await _produce(monkeypatch, conversation_id, answer, model="auto")
    async def routers():
        return frozenset({"auto"})

    handler._router_ids = routers

    await coro

    names = _events(buffer)
    assert names.index("response.served_models") < names.index("response.completed")
    served = _payload(buffer.frames[names.index("response.served_models")])
    assert (served["model"], served["served"], served["also"]) == ("auto", "claude-sonnet-5-5", [])
    saved = [event["type"] for event in await _answer_events(conversation_id)]
    assert "response.served_models" in saved, "saved, so a reload keeps the label"


@pytest.mark.asyncio
async def test_moderated_direct_answer_finishes_and_releases_its_resources(monkeypatch):
    from unittest.mock import AsyncMock
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.handlers import responses
    from cowork.services import content_safety

    monkeypatch.setenv("COWORK_CONTENT_SAFETY_REQUIRED", "true")
    check = AsyncMock()
    revoke = AsyncMock()
    monkeypatch.setattr(content_safety, "check_content", check)
    monkeypatch.setattr(responses, "revoke_turn_key_quietly", revoke)
    conversation_id = await _conversation()
    answer = await _answer(["First ", "second."])
    close = AsyncMock(wraps=answer.close)
    monkeypatch.setattr(answer, "close", close)
    _, buffer, produce = await _produce(
        monkeypatch, conversation_id, answer, gate_key={"correlation_id": "corr-gate"},
    )

    await produce

    check.assert_awaited_once_with("First second.", purpose="output", scope=LOCAL_SCOPE)
    deltas = [_payload(f)["delta"] for f in buffer.frames if f.startswith("event: response.output_text.delta")]
    assert deltas == ["First second."]
    assert buffer.status == "completed"
    close.assert_awaited_once_with()
    revoke.assert_awaited_once_with("corr-gate")


@pytest.mark.asyncio
@pytest.mark.parametrize("delegates", [False, True, "fails"])
async def test_produce_answer_revokes_the_gate_key_unless_the_agent_takes_the_turn(monkeypatch, delegates):
    """An answered turn runs no agent turn to revoke the gate's key; a
    delegated one runs on that key, and the agent's producer revokes it. A
    hand-off that fails before the agent's turn ends runs nothing on it."""
    import cowork.handlers.responses as responses

    conversation_id = await _conversation()
    revoked = []

    async def revoke(correlation_id):
        revoked.append(correlation_id)

    monkeypatch.setattr(responses, "revoke_turn_key_quietly", revoke)
    buffers = []

    async def delegate(_why):
        if delegates == "fails":
            raise RuntimeError("harness no longer resolves")
        await buffers[0].close("completed")

    answer = direct_answer.Delegated("tool_call") if delegates else await _answer(["Revenue was ", "$4.81M."])
    _handler, buffer, coro = await _produce(
        monkeypatch, conversation_id, answer, delegate=delegate if delegates else None,
        gate_key={"correlation_id": "corr-gate"},
    )
    buffers.append(buffer)

    await coro

    assert revoked == ([] if delegates is True else ["corr-gate"])


@pytest.mark.asyncio
async def test_produce_answer_writes_in_the_apps_language(monkeypatch):
    """The streamed direct answer gets the app's language, as the
    gate and the first take do."""
    conversation_id = await _conversation()
    answer = await _answer(["Hola."])
    handler, _buffer, coro = await _produce(monkeypatch, conversation_id, answer)
    handler.ui_locale = "es"
    fake_start = direct_answer.start_answer
    seen = []

    async def recording_start(binding, **kwargs):
        seen.append(kwargs.get("ui_locale"))
        return await fake_start(binding, **kwargs)

    monkeypatch.setattr(direct_answer, "start_answer", recording_start)

    await coro

    assert seen == ["es"]


@pytest.mark.asyncio
async def test_produce_answer_hands_a_delegated_turn_to_the_agent(monkeypatch):
    conversation_id = await _conversation()
    delegated = []
    buffers = []

    async def delegate(why):
        # The agent's producer ends the turn and closes the buffer.
        delegated.append(why)
        await buffers[0].close("completed")

    lifecycle = TurnLifecycle()
    _handler, buffer, coro = await _produce(
        monkeypatch, conversation_id, direct_answer.Delegated("tool_call"), delegate=delegate, lifecycle=lifecycle,
    )
    buffers.append(buffer)

    await coro

    assert delegated == ["tool_call"]
    # Nothing shown by the direct answer; the question was saved pending
    # before the answer started, and the agent's producer is handed that row.
    assert buffer.frames == []
    rows = await _rows(conversation_id)
    assert rows == [("user", "what were those headline numbers again?", True, None)]
    assert lifecycle.saved_question is True
    assert lifecycle.question_id is not None


@pytest.mark.asyncio
async def test_a_delegated_direct_answer_says_why_at_warning(monkeypatch, caplog):
    """Hosted logs drop INFO, so the WARNING line carries the reason: a denial
    drop counts apart from a timeout or a tool call."""
    import logging

    from cowork.handlers import responses

    conversation_id = await _conversation()
    buffers = []
    handed = []

    async def delegate(why):
        handed.append(why)
        await buffers[0].close("completed")

    caplog.set_level(logging.WARNING, logger=responses.__name__)
    _handler, buffer, coro = await _produce(
        monkeypatch, conversation_id, direct_answer.Delegated("router_answer_denied_capability"), delegate=delegate,
    )
    buffers.append(buffer)

    await coro

    (record,) = [
        row for row in caplog.records
        if row.name == responses.logger.name and getattr(row, "event", None) == "direct_answer_delegated"
    ]
    assert record.levelno == logging.WARNING
    # As the hosted JSON log prints it: the formatter keeps only its
    # allowlisted fields.
    line = json.loads(make_formatter().format(record))
    assert (line["event"], line["why"]) == ("direct_answer_delegated", "router_answer_denied_capability")
    assert handed == ["router_answer_denied_capability"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("delegation", "why"), [
    (direct_answer.Delegated("router_answer_denied_capability"), "router_answer_denied_capability"),
    (None, "no_answer_model"),
])
async def test_a_delegated_direct_answer_carries_why_in_the_agents_trace_metadata(
    monkeypatch, tmp_path, delegation, why,
):
    """A turn that does not stream: the agent's run is traced with the reason."""
    from uuid import uuid4

    from cowork.handlers import responses
    from cowork.schemas.responses import ResponsesRequest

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
    monkeypatch.setattr(responses, "_conversation_for_harness", lambda _session, *, conversation_id: None)

    async def ask(_messages):
        return jev_route.JevRoute(direct=True, p_direct=0.9, needs_search=False)

    async def no_router_binding():
        return None, None

    async def complete_answer(_binding, *, history, needs_search=True, has_files=False, sources=None, unattended=False):
        return delegation

    class StopBeforeAgent(Exception):
        pass

    traced = {}

    def stream_response(**kwargs):
        traced.update(kwargs["trace_metadata"])
        raise StopBeforeAgent

    handler = ResponsesHandler()
    handler.harness_name = "anton"
    handler._jev_gate = lambda _turn_llm, settings=None: ask
    handler._answer_binding = lambda **_kwargs: None if delegation is None else _binding(_Provider())
    monkeypatch.setattr(handler, "_router_binding", no_router_binding)
    monkeypatch.setattr(handler, "_get_harness", lambda: SimpleNamespace(stream_response=stream_response))
    monkeypatch.setattr(direct_answer, "complete_answer", complete_answer)

    with pytest.raises(StopBeforeAgent):
        await handler.handle(ResponsesRequest(input="hello there", conversation=str(conv_id), stream=False))

    assert traced["response_route_reason"] == "direct_answer_delegated"
    assert traced["direct_answer_why"] == why


@pytest.mark.asyncio
async def test_produce_answer_saves_the_partial_answer_on_stop(monkeypatch):
    conversation_id = await _conversation()
    answer = await _answer(["Revenue was ", "$4.81M", " and more"], delay=0.05)
    _handler, buffer, coro = await _produce(monkeypatch, conversation_id, answer)

    task = asyncio.create_task(coro)
    while not any(f.startswith("event: response.output_text.delta") for f in buffer.frames):
        await asyncio.sleep(0.01)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert buffer.status == "cancelled"
    rows = await _rows(conversation_id)
    assert rows[0][2] is False  # the question rejoined history
    assert rows[1][0] == "assistant" and rows[1][1].startswith("Revenue was")
    # The saved answer ends on the Stop, so a reload shows it as stopped (ENG-4345).
    events = await _answer_events(conversation_id)
    assert events[-1]["type"] == "response.cancelled"
    assert isinstance(events[-1]["at_ms"], int)


@pytest.mark.asyncio
async def test_produce_answer_reports_a_failure_part_way_and_keeps_the_text(monkeypatch):
    conversation_id = await _conversation()
    answer = await _answer(["Revenue was ", "$4.81M", " broken"], raise_after=2)
    _handler, buffer, coro = await _produce(monkeypatch, conversation_id, answer)

    await coro

    assert buffer.status == "error"
    assert _events(buffer)[-1] == "response.failed"
    # The turn's correlation id is the reference a user can quote.
    assert _payload(buffer.frames[-1])["request_id"]
    rows = await _rows(conversation_id)
    assert [r[2] for r in rows] == [False, False]
    assert rows[1][1] == "Revenue was $4.81M"


# ── the opt-out reaches anton's completion check ───────────────────────────


@pytest.mark.parametrize(("enabled", "verifier_jev"), [(False, "off"), (True, "on")])
def test_jev_opt_out_turns_off_antons_completion_check(enabled, verifier_jev):
    from anton.config.settings import AntonSettings

    from cowork.common.settings.user_settings import UserSettings
    from cowork.harnesses.anton_harness.harness import _overlay_user_settings

    anton = AntonSettings(_env_file=None)
    applied = _overlay_user_settings(anton, UserSettings.model_validate({"jev_decisions_enabled": enabled}))

    assert anton.verifier_jev == verifier_jev
    assert ("verifier_jev" in applied) is (not enabled)


def test_zdr_turns_off_antons_completion_check_whatever_the_switch():
    # Under ZDR MindsHub refuses Jev, so an org that left the switch on still sends it nothing.
    from anton.config.settings import AntonSettings

    from cowork.common.settings.user_settings import UserSettings
    from cowork.harnesses.anton_harness.harness import _overlay_user_settings

    anton = AntonSettings(_env_file=None)
    applied = _overlay_user_settings(anton, UserSettings.model_validate({"jev_decisions_enabled": True}), zdr=ZdrState.UNKNOWN)

    assert anton.verifier_jev == "off"
    assert "verifier_jev" in applied


@pytest.mark.asyncio
async def test_an_in_process_turn_asks_zdr_with_the_stored_key(monkeypatch):
    from cowork.harnesses.anton_harness import harness
    from cowork.services import mindshub_zdr

    asked = {}

    async def zdr_state_for(**kwargs):
        asked.update(kwargs)
        return ZdrState.ON

    monkeypatch.setattr(mindshub_zdr, "zdr_state_for", zdr_state_for)
    user = object()

    assert await harness._turn_zdr_state(user) is ZdrState.ON
    assert asked["settings"] is user
    assert "org_bearer" not in asked and "turn_key" not in asked


@pytest.mark.asyncio
async def test_an_in_process_turns_failed_zdr_read_is_unknown(monkeypatch):
    # Unknown, not on: the browser still treats it as on, web search doesn't.
    from cowork.harnesses.anton_harness import harness
    from cowork.services import mindshub_zdr

    async def zdr_state_for(**kwargs):
        raise RuntimeError("auth down")

    monkeypatch.setattr(mindshub_zdr, "zdr_state_for", zdr_state_for)

    assert await harness._turn_zdr_state(object()) is ZdrState.UNKNOWN
    assert await harness._turn_zdr_on(object()) is True


@pytest.mark.parametrize(("enabled", "classify_jev"), [(False, "off"), (True, "on")])
def test_jev_classify_opt_out_reaches_anton(enabled, classify_jev):
    """A settings object with the field stands in for an anton that has it;
    the pinned anton may predate it."""
    from types import SimpleNamespace

    from cowork.common.settings.user_settings import UserSettings
    from cowork.harnesses.anton_harness.harness import _overlay_user_settings

    anton = SimpleNamespace(classify_jev="on", verifier_jev="on")
    applied = _overlay_user_settings(anton, UserSettings.model_validate({"jev_classify_enabled": enabled}))

    assert anton.classify_jev == classify_jev
    assert ("classify_jev" in applied) is (not enabled)
    assert anton.verifier_jev == "on"


def test_zdr_turns_off_classify_whatever_the_switch():
    from types import SimpleNamespace

    from cowork.common.settings.user_settings import UserSettings
    from cowork.harnesses.anton_harness.harness import _overlay_user_settings

    anton = SimpleNamespace(classify_jev="on", verifier_jev="on")
    applied = _overlay_user_settings(anton, UserSettings.model_validate({"jev_classify_enabled": True}), zdr=ZdrState.UNKNOWN)

    assert anton.classify_jev == "off"
    assert "classify_jev" in applied


@pytest.mark.parametrize(("zdr", "coding", "web_search"), [
    (ZdrState.ON, "minds_cloud", "off"),
    (ZdrState.OFF, "minds_cloud", "on"),
    # A failed read keeps web search: only a known ZDR turns it off.
    (ZdrState.UNKNOWN, "minds_cloud", "on"),
    # BYOK coding: MindsHub's ZDR doesn't drop that provider's web search.
    (ZdrState.ON, "anthropic", "on"),
])
def test_zdr_turns_off_the_scratchpads_web_search(zdr, coding, web_search):
    from types import SimpleNamespace

    from cowork.common.settings.user_settings import UserSettings
    from cowork.harnesses.anton_harness.harness import _overlay_user_settings

    anton = SimpleNamespace(scratchpad_web_search="on", classify_jev="on", verifier_jev="on")
    user = UserSettings.model_validate({"coding_provider": coding, "minds_cloud_api_key": "k"})
    applied = _overlay_user_settings(anton, user, zdr=zdr)

    assert anton.scratchpad_web_search == web_search
    assert ("scratchpad_web_search" in applied) is (web_search == "off")


def test_an_anton_without_the_web_search_switch_is_left_alone():
    from types import SimpleNamespace

    from cowork.common.settings.user_settings import UserSettings
    from cowork.harnesses.anton_harness.harness import _overlay_user_settings

    anton = SimpleNamespace(classify_jev="on", verifier_jev="on")
    user = UserSettings.model_validate({"coding_provider": "minds_cloud", "minds_cloud_api_key": "k"})
    applied = _overlay_user_settings(anton, user, zdr=ZdrState.ON)

    assert not hasattr(anton, "scratchpad_web_search")
    assert "scratchpad_web_search" not in applied


def test_an_anton_without_classify_is_left_alone():
    from types import SimpleNamespace

    from cowork.common.settings.user_settings import UserSettings
    from cowork.harnesses.anton_harness.harness import _overlay_user_settings

    anton = SimpleNamespace(verifier_jev="on")
    applied = _overlay_user_settings(anton, UserSettings.model_validate({"jev_classify_enabled": False}))

    assert not hasattr(anton, "classify_jev")
    assert "classify_jev" not in applied


def test_route_state_puts_the_latest_message_apart():
    messages = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]

    assert jev_route.route_state(messages) == {"latest_user_message": "c", "earlier_conversation": messages[:2]}



@pytest.mark.asyncio
async def test_jev_gate_unwraps_the_real_stored_minds_key(monkeypatch):
    """Through the real UserSettings and key helper: the key is a SecretStr,
    and the header must carry its value, never its masked form."""
    import cowork.handlers.responses as responses
    from cowork.common.settings.user_settings import UserSettings

    settings = UserSettings.model_validate({"planning_provider": "minds_cloud", "minds_api_key": "stored-key-123"})
    monkeypatch.setattr(responses, "get_user_settings", lambda *_a, **_k: settings)

    seen = await _asked(monkeypatch, ResponsesHandler())

    assert seen["target"].api_key == "stored-key-123"


@pytest.mark.asyncio
@pytest.mark.parametrize(("planning", "enabled"), [
    (Provider.ANTHROPIC, True),  # brought their own inference keys
    (Provider.MINDS_CLOUD, False),  # MindsHub, with Jev there turned off
])
async def test_an_own_decision_model_routes_any_provider(monkeypatch, planning, enabled):
    own = {"url": " https://api.typesafe.ai/v1/systemone ", "key": "own-key", "model": "jev-latest"}
    handler = _gate(monkeypatch, _settings(planning=planning, enabled=enabled, own=own), stored_key="minds")

    seen = await _asked(monkeypatch, handler, _gate_minted("https://minds/v1"))

    # Posted to as given: hosts serve the same body at different paths.
    assert seen["target"] == jev_route.JevTarget(url="https://api.typesafe.ai/v1/systemone", api_key="own-key")
    assert seen["model"] == "jev-latest"


@pytest.mark.asyncio
async def test_an_own_decision_model_needs_both_url_and_key(monkeypatch):
    handler = _gate(monkeypatch, _settings(planning=Provider.ANTHROPIC, own={"url": "https://d.example/v1"}))

    assert await _asked(monkeypatch, handler) is None


def test_answer_binding_runs_on_the_users_own_provider(monkeypatch):
    """A turn routed direct on someone's own keys answers on those keys, never
    on a MindsHub key the gate happened to mint."""
    import cowork.handlers.responses as responses

    handler = _gate(monkeypatch, _settings(planning=Provider.ANTHROPIC, model="claude-opus-5-5"))
    planning = object()
    monkeypatch.setattr(responses, "build_llm_client", lambda **_k: SimpleNamespace(planning_provider=planning))

    binding = handler._answer_binding(
        model=None, turn_llm=_gate_minted("https://minds.example/v1"),
    )

    assert (binding.provider, binding.model, binding.label) == (planning, "claude-opus-5-5", "anthropic")


def test_decision_model_key_is_an_admin_owned_secret():
    from cowork.common.settings.user_settings import UserSettings, setting_is_org_scoped

    assert UserSettings.field_is_sensitive("decision_model_api_key")
    for key in ("decision_model_api_key", "decision_model_url", "decision_model", "jev_decisions_enabled"):
        assert setting_is_org_scoped(key), key


@pytest.mark.asyncio
async def test_produce_answer_ended_by_a_shutdown_reads_as_interrupted(monkeypatch):
    """A turn the server ended is not the user's Stop: it says so, carries its
    request id, and keeps what was written."""
    from cowork.streaming.registry import RunIdentity, TurnLifecycle

    conversation_id = await _conversation()
    answer = await _answer(["Revenue was ", "$4.81M", " and more"], delay=0.05)
    lifecycle = TurnLifecycle(identity=RunIdentity(correlation_id="corr-direct"))
    _handler, buffer, coro = await _produce(monkeypatch, conversation_id, answer, lifecycle=lifecycle)

    task = asyncio.create_task(coro)
    while not any(f.startswith("event: response.output_text.delta") for f in buffer.frames):
        await asyncio.sleep(0.01)
    lifecycle.shutting_down = True
    lifecycle.shutdown_frame_deadline = asyncio.get_running_loop().time() + 5
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert buffer.status == "interrupted"
    failed = _payload(buffer.frames[-1])
    assert _events(buffer)[-1] == "response.failed"
    assert failed["request_id"] == "corr-direct"
    rows = await _rows(conversation_id)
    assert rows[1][1].startswith("Revenue was")
    assert failed.get("assistant_message_id")


@pytest.mark.asyncio
async def test_start_answer_closes_the_model_call_on_stop():
    provider = _Provider([_text("late")], delay=10)

    task = asyncio.create_task(direct_answer.start_answer(_binding(provider), history=_RECALL))
    while not provider.calls:
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.01)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert task.cancelled()
    assert provider.closed


async def _stopped_before_text(monkeypatch, lifecycle=None):
    """Stop a direct turn while its answer has not started."""
    conversation_id = await _conversation()
    started = asyncio.Event()
    _handler, buffer, coro = await _produce(
        monkeypatch, conversation_id, None, lifecycle=lifecycle, started=started,
    )
    task = asyncio.create_task(coro)
    await started.wait()
    return conversation_id, buffer, task


@pytest.mark.asyncio
async def test_produce_answer_keeps_the_question_on_a_stop_before_text(monkeypatch):
    conversation_id, buffer, task = await _stopped_before_text(monkeypatch)

    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    # The stream ends, and the question stays in the conversation, with no
    # answer, as an agent turn stopped before its first output does.
    assert buffer.status == "cancelled"
    assert await _rows(conversation_id) == [("user", "what were those headline numbers again?", False, None)]


@pytest.mark.asyncio
async def test_produce_answer_ended_by_a_shutdown_before_text_reads_as_interrupted(monkeypatch):
    from cowork.streaming.registry import RunIdentity, TurnLifecycle

    lifecycle = TurnLifecycle(identity=RunIdentity(correlation_id="corr-direct"))
    conversation_id, buffer, task = await _stopped_before_text(monkeypatch, lifecycle)

    lifecycle.shutting_down = True
    lifecycle.shutdown_frame_deadline = asyncio.get_running_loop().time() + 5
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert buffer.status == "interrupted"
    assert _events(buffer) == ["response.failed"]
    assert _payload(buffer.frames[-1])["request_id"] == "corr-direct"
    assert await _rows(conversation_id) == [("user", "what were those headline numbers again?", False, None)]


@pytest.mark.asyncio
async def test_produce_answer_leaves_a_stop_after_delegation_to_the_agent(monkeypatch):
    """Once delegated, the agent's producer owns the turn: a Stop there must
    not save the question a second time."""
    conversation_id = await _conversation()
    running = asyncio.Event()
    buffers = []

    async def delegate(_why):
        running.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await buffers[0].close("cancelled")

    _handler, buffer, coro = await _produce(
        monkeypatch, conversation_id, direct_answer.Delegated("tool_call"), delegate=delegate,
    )
    buffers.append(buffer)
    task = asyncio.create_task(coro)
    await running.wait()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert buffer.status == "cancelled"
    assert buffer.frames == []
    # Saved once, before delegation; the agent's producer finalizes it.
    assert len(await _rows(conversation_id)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("history", "after_router_answer", "reason"), [
    ([{"role": "user", "content": "Create two records and confirm on a card first"}], False,
     "write_or_approval_request"),
    ([{"role": "user", "content": "yes"}], False, "write_or_approval_request"),
    # A direct answer that offered an action, and a short reply to one that asked.
    ([{"role": "user", "content": "how should I show revenue?"},
      {"role": "assistant", "content": "A bar chart. Want me to build one from your data?"},
      {"role": "user", "content": "go for it, thanks"}], True, "follow_up_to_router_answer"),
    ([{"role": "user", "content": "hola"}, {"role": "assistant", "content": "¿Procedo? Responde sí o no"},
      {"role": "user", "content": "sí"}], True, "follow_up_to_router_answer"),
])
async def test_write_approval_and_direct_follow_ups_reach_the_agent_before_jev(history, after_router_answer, reason):
    """ENG-3896's checks hold with Jev too: only the agent shows the real
    approval card, so Jev is never asked about these turns."""
    seen = []
    decision = await decide_route(**_route_kwargs(
        history, after_router_answer=after_router_answer,
        jev=_jev(jev_route.JevRoute(direct=True, p_direct=1.0), seen),
    ))

    assert (decision.route, decision.reason) == (DELEGATED_AGENTIC, reason)
    assert seen == []


@pytest.mark.asyncio
@pytest.mark.parametrize("history", [
    [{"role": "user", "content": "when was the airplane invented"},
     {"role": "assistant", "content": "The Wright brothers flew first on December 17, 1903."},
     {"role": "user", "content": "and who flew first in Europe?"}],
    # A greeting's "How can I help?" asks nothing a real question answers.
    [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello! How can I help you today?"},
     {"role": "user", "content": "What is the capital of Spain?"}],
])
async def test_jev_routes_a_follow_up_to_a_direct_answer_again(history):
    """ENG-6076: a conversation that started direct can stay direct."""
    seen = []
    decision = await decide_route(**_route_kwargs(
        history, after_router_answer=True, jev=_jev(jev_route.JevRoute(direct=True, p_direct=0.9), seen),
    ))

    assert (decision.route, decision.reason) == (DIRECT_CONTEXT, "jev_direct")
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_without_jev_every_follow_up_to_a_direct_answer_still_goes_to_the_agent():
    """The LLM gate decides and answers in one call, so its rule stays."""
    decision = await decide_route(**_route_kwargs(
        [{"role": "user", "content": "when was the airplane invented"},
         {"role": "assistant", "content": "On December 17, 1903."},
         {"role": "user", "content": "and who flew first in Europe?"}],
        after_router_answer=True,
    ))

    assert (decision.route, decision.reason) == (DELEGATED_AGENTIC, "follow_up_to_router_answer")


def test_jev_reads_the_context_note_beside_the_conversation():
    state = jev_route.route_state([{"role": "user", "content": "hi"}], "Files in the current project: a.csv")

    assert state == {
        "latest_user_message": "hi", "earlier_conversation": [], "context": "Files in the current project: a.csv",
    }
    assert "context" not in jev_route.route_state([{"role": "user", "content": "hi"}])
    assert "'context'" in jev_route.ROUTE_QUESTION["instructions"]


@pytest.mark.asyncio
async def test_the_question_is_saved_before_the_answer_starts(monkeypatch):
    """A crash while the answer waits for its first text cannot lose the
    question: it is saved pending first, as on the agent's producers."""
    conversation_id = await _conversation()
    started = asyncio.Event()
    _handler, _buffer, coro = await _produce(monkeypatch, conversation_id, None, started=started)
    task = asyncio.create_task(coro)
    await started.wait()

    assert await _rows(conversation_id) == [("user", "what were those headline numbers again?", True, None)]
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_delegated_turns_producers_reuse_the_saved_question():
    """Both agent producers' first units take the row the direct producer
    saved, so a delegated turn has its question once."""
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.db.units import run_db
    from cowork.handlers.responses import _save_remote_question, _start_turn
    from cowork.streaming.registry import TurnLifecycle
    from datetime import datetime, timezone
    from functools import partial

    conversation_id = await _conversation()
    lifecycle = TurnLifecycle()
    first = await run_db(partial(
        _start_turn, lifecycle=lifecycle, conversation_id=conversation_id,
        content="what were those headline numbers again?", sent_at=datetime.now(timezone.utc),
    ), scope=LOCAL_SCOPE)
    again = await run_db(partial(
        _start_turn, lifecycle=lifecycle, conversation_id=conversation_id,
        content="what were those headline numbers again?", sent_at=datetime.now(timezone.utc),
    ), scope=LOCAL_SCOPE)
    remote = await run_db(partial(
        _save_remote_question, lifecycle=lifecycle, conversation_id=conversation_id,
        content="what were those headline numbers again?",
    ), scope=LOCAL_SCOPE)

    assert first.question_id == again.question_id == remote == lifecycle.question_id
    assert len(await _rows(conversation_id)) == 1


# ── the checked answer ───────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_complete_candidates_are_bounded_even_with_a_single_large_delta(monkeypatch):
    monkeypatch.setattr(direct_answer, "_MAX_ANSWER_CHARS", 15)
    for chunks in (["a" * 16], ["a" * 8, "b" * 8]):
        provider = _Provider([*map(_text, chunks), _complete()])
        assert await direct_answer.start_answer(_binding(provider), history=_RECALL) == direct_answer.Delegated("too_long")
        assert provider.closed

    provider = _Provider([_text("a" * 15), _complete()])
    assert await direct_answer.complete_answer(_binding(provider), history=_RECALL) == direct_answer.CompletedAnswer(text="a" * 15)


@pytest.mark.asyncio
async def test_the_whole_candidate_has_a_deadline_even_when_text_keeps_arriving(monkeypatch):
    monkeypatch.setattr(direct_answer, "_TOTAL_SECONDS", 0.03)

    class Trickle(_Provider):
        async def _events(self):
            try:
                while True:
                    yield _text("word ")
                    await asyncio.sleep(0.005)
            finally:
                self.closed = True

    provider = Trickle()
    assert await direct_answer.start_answer(_binding(provider), history=_RECALL) == direct_answer.Delegated("timeout")
    assert provider.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", [[_tool_start()], [_complete(tool_calls=[{"name": "delegate"}])]])
async def test_a_preamble_then_delegate_never_reaches_the_user(ending):
    """A preamble preceding delegation never reaches the user."""
    provider = _Provider([_text("Let me pull that from your data."), *ending])

    assert await direct_answer.start_answer(_binding(provider), history=_RECALL) == direct_answer.Delegated("tool_call")
    assert provider.closed


@pytest.mark.asyncio
@pytest.mark.parametrize(("text", "why"), [
    ("Done! I've created both records for you.", "router_answer_imitated_approval"),
    ("Shall I proceed? Please answer yes or no.", "router_answer_imitated_approval"),
    ("You can install the ChatGPT desktop app from openai.com.", "router_answer_named_foreign_product"),
    ("Got it! I'll keep teal in mind for your charts.", "router_answer_promised_memory"),
])
async def test_an_answer_the_gate_would_reject_delegates(text, why):
    """The LLM gate's own checks (`answer_rejection`) hold on the direct answer."""
    provider = _Provider([_text(text), _complete()])

    assert await direct_answer.start_answer(_binding(provider), history=_RECALL) == direct_answer.Delegated(why)


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [
    "I can't save preferences for later chats here, but you can note: preferred chart color teal (#008080).",
    "I don't have access to information about specific staff members at the Riverside Auction House or other "
    "businesses... I'd recommend visiting their official website.",
])
async def test_an_answer_that_denies_what_the_agent_can_do_delegates(caplog, text):
    """The agent would have done it, so the turn goes to the agent and nothing is shown."""
    import logging

    provider = _Provider([_text(text), _complete()])
    caplog.set_level(logging.INFO, logger=direct_answer.__name__)

    assert await direct_answer.start_answer(
        _binding(provider), history=_RECALL,
    ) == direct_answer.Delegated("router_answer_denied_capability")
    assert [row.why for row in caplog.records if hasattr(row, "why")] == ["router_answer_denied_capability"]
    assert provider.closed


@pytest.mark.asyncio
async def test_a_cut_off_answer_delegates():
    provider = _Provider([_text("Revenue was"), _complete(stop_reason="max_tokens")])

    assert await direct_answer.start_answer(_binding(provider), history=_RECALL) == direct_answer.Delegated("cut_off")


@pytest.mark.asyncio
async def test_a_late_failure_before_release_delegates():
    provider = _Provider([_text("Revenue was positive. " * 50), _complete()], raise_after=1)
    assert await direct_answer.start_answer(_binding(provider), history=_RECALL) == direct_answer.Delegated("failed")
    assert provider.closed


@pytest.mark.asyncio
async def test_thinking_before_the_reply_earns_the_longer_wait(monkeypatch):
    """A picked effort thinks before it writes: that is work, not a stall."""
    from anton.core.llm.provider import StreamReasoningDelta

    monkeypatch.setattr(direct_answer, "_FIRST_EVENT_NO_SEARCH_SECONDS", 0.05)
    monkeypatch.setattr(direct_answer, "_FIRST_EVENT_SECONDS", 5.0)

    class _Thinking(_Provider):
        async def _events(self):
            try:
                yield StreamReasoningDelta(text="thinking")
                await asyncio.sleep(0.1)
                yield _text("Hi.")
                yield _complete()
            finally:
                self.closed = True

    answer = await direct_answer.start_answer(_binding(_Thinking()), history=_RECALL, needs_search=False)

    assert answer.first_text == "Hi."


@pytest.mark.asyncio
async def test_the_answer_gets_room_to_think_at_a_picked_effort():
    provider = _Provider([_text("Hi."), _complete()])

    await direct_answer.start_answer(_binding(provider), history=_RECALL)

    assert provider.calls[0]["max_tokens"] >= 16_384


@pytest.mark.asyncio
async def test_switched_off_web_tools_never_reach_the_direct_answer():
    provider = _Provider([_text("Hi."), _complete()])
    binding = RouterBinding(provider=provider, model="opus-5-5", label="minds_cloud", web_tools=frozenset())

    await direct_answer.start_answer(binding, history=_RECALL)

    call = provider.calls[0]
    assert call["native_web_tools"] is None
    assert "cannot search the web" in call["system"]


@pytest.mark.parametrize(("env", "allowed"), [
    ({}, {"web_search", "web_fetch"}),
    ({"ANTON_WEB_SEARCH_ENABLED": "false"}, {"web_fetch"}),
    ({"ANTON_WEB_FETCH_ENABLED": "0"}, {"web_search"}),
    ({"ANTON_INTERNET_RESEARCH_ENABLED": "off"}, set()),
])
def test_the_direct_answer_honors_the_servers_web_tool_switches(monkeypatch, env, allowed):
    from cowork.handlers.responses import _allowed_web_tools

    for name in ("ANTON_WEB_SEARCH_ENABLED", "ANTON_WEB_FETCH_ENABLED", "ANTON_INTERNET_RESEARCH_ENABLED"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    assert _allowed_web_tools(Provider.MINDS_CLOUD) == allowed


def test_the_direct_answer_on_mindshub_has_no_web_tools_under_zdr(monkeypatch):
    from cowork.handlers.responses import _allowed_web_tools

    for name in ("ANTON_WEB_SEARCH_ENABLED", "ANTON_WEB_FETCH_ENABLED", "ANTON_INTERNET_RESEARCH_ENABLED"):
        monkeypatch.delenv(name, raising=False)

    assert _allowed_web_tools(Provider.MINDS_CLOUD, zdr_on=True) == frozenset()
    assert _allowed_web_tools(Provider.ANTHROPIC, zdr_on=True) == {"web_search", "web_fetch"}


@pytest.mark.asyncio
async def test_jev_reads_long_replies_whole_within_its_budget():
    """The target case: headline numbers stated past the gate's 1,500 chars
    reach Jev, so it can see they are in visible text."""
    from cowork.handlers import response_routing

    long_reply = "Your dashboard is ready. " + "Detail. " * 300 + "Total revenue was $4.81M."
    history = [
        {"role": "user", "content": "Build me a dashboard."},
        {"role": "assistant", "content": long_reply},
        {"role": "user", "content": "what were those headline numbers again?"},
    ]
    seen = []
    await decide_route(**_route_kwargs(history, jev=_jev(jev_route.JevRoute(direct=True, p_direct=0.99), seen)))

    assert "$4.81M" in seen[0][1]["content"]

    # A conversation past the budget drops its oldest messages, never the latest.
    many = [{"role": r, "content": "x" * 9_000} for r in ("user", "assistant") * 10]
    many.append({"role": "user", "content": "and now?"})
    seen.clear()
    await decide_route(**_route_kwargs(many, jev=_jev(jev_route.JevRoute(direct=True, p_direct=0.99), seen)))

    assert sum(len(m["content"]) for m in seen[0]) <= response_routing.JEV_HISTORY_CHARS
    assert seen[0][-1]["content"] == "and now?"
    assert seen[0][0]["role"] == "user"


class _Take:
    def __init__(self):
        self.cancelled = False

    def cancel(self):
        self.cancelled = True


@pytest.mark.asyncio
async def test_a_failed_hand_off_still_ends_the_turn(monkeypatch):
    """Delegation that raises before the agent's producer runs (a harness
    that no longer resolves) must not leave the client's stream open, or
    the question pending."""
    conversation_id = await _conversation()
    take = _Take()

    async def delegate(_why):
        raise RuntimeError("no such harness")

    _handler, buffer, coro = await _produce(
        monkeypatch, conversation_id, direct_answer.Delegated("tool_call"), delegate=delegate, first_take=take,
    )

    await coro

    assert _events(buffer) == ["response.failed"]
    assert buffer.status == "error"
    assert await _rows(conversation_id) == [("user", "what were those headline numbers again?", False, None)]
    assert take.cancelled


@pytest.mark.asyncio
async def test_the_first_take_goes_to_the_agent_on_delegation(monkeypatch):
    conversation_id = await _conversation()
    take = _Take()
    buffers = []

    async def delegate(_why):
        await buffers[0].close("completed")

    _handler, buffer, coro = await _produce(
        monkeypatch, conversation_id, direct_answer.Delegated("tool_call"), delegate=delegate, first_take=take,
    )
    buffers.append(buffer)
    await coro

    # Left running: the agent's producer shows it, then ends it.
    assert take.cancelled is False


@pytest.mark.asyncio
async def test_the_first_take_ends_once_the_answer_is_shown(monkeypatch):
    conversation_id = await _conversation()
    take = _Take()
    answer = await _answer(["Revenue was ", "$4.81M."])
    _handler, buffer, coro = await _produce(monkeypatch, conversation_id, answer, first_take=take)

    await coro

    assert take.cancelled
    assert buffer.status == "completed"


@pytest.mark.asyncio
async def test_a_streamed_answers_sequence_numbers_have_no_gap(monkeypatch):
    conversation_id = await _conversation()
    answer = await _answer(["Revenue was ", "$4.81M."])
    _handler, buffer, coro = await _produce(monkeypatch, conversation_id, answer)

    await coro

    numbers = [_payload(frame)["sequence_number"] for frame in buffer.frames]
    assert numbers == list(range(1, len(numbers) + 1))


@pytest.mark.asyncio
@pytest.mark.parametrize(("question", "reply"), [
    ("which model are you?", "I'm Cowork, running on Claude Opus 5.5 by Anthropic."),
    ("what's the difference between ChatGPT and Gemini?", "ChatGPT is OpenAI's assistant; Gemini is Google's."),
])
async def test_the_direct_answer_may_name_its_own_model_and_products_the_user_named(question, reply):
    provider = _Provider([_text(reply), _complete()])

    answer = await direct_answer.start_answer(
        _binding(provider), history=[{"role": "user", "content": question}],
    )

    assert isinstance(answer, direct_answer.DirectAnswer) and answer.first_text == reply


@pytest.mark.parametrize(("model", "allowed"), [
    ("opus-5-5", {"claude", "anthropic"}),
    ("claude-sonnet-5-5", {"claude", "anthropic"}),
    ("gpt-5.1", {"openai", "chatgpt"}),
    ("openai/o3", {"openai", "chatgpt"}),
    # MindsHub's own aliases name no vendor.
    ("gpt-terra", set()),
    ("muse-spark", set()),
    ("gemini-3-pro", {"gemini", "bard"}),
])
def test_allowed_products_follow_the_serving_models_vendor(model, allowed):
    assert direct_answer.allowed_products(model=model, history=[]) == allowed


def test_allowed_products_read_only_the_users_messages():
    history = [
        {"role": "assistant", "content": "Unlike ChatGPT, I can run code."},
        {"role": "user", "content": [{"type": "text", "text": "and Perplexity?"}]},
    ]

    assert direct_answer.allowed_products(model="muse-spark", history=history) == {"perplexity"}


@pytest.mark.asyncio
@pytest.mark.parametrize("split", [0, 3, 6, 8, 17])
@pytest.mark.parametrize("prefix", ["", "Revenue was positive. " * 14, "Revenue was positive. " * 60])
async def test_a_denial_anywhere_in_a_candidate_delegates_before_release(prefix, split):
    denial = "I can't save preferences for future chats."
    provider = _Provider([_text(prefix + denial[:split]), _text(denial[split:]), _complete()])

    assert await direct_answer.start_answer(_binding(provider), history=_RECALL) == direct_answer.Delegated(
        "router_answer_denied_capability"
    )
    assert provider.closed


@pytest.mark.asyncio
@pytest.mark.parametrize(("prompt", "answer", "needs_files"), [
    ("Who is the porter at the Holt Saleroom?", "I don't know who the porter at the Holt Saleroom is.", True),
    ("Who is the porter at the Holt Saleroom?", "I don’t have information about the porter.", True),
    ("Who is the porter?", "I'm not sure who the porter at the Holt Saleroom is.", True),
    ("Who is the porter?", "I couldn't find the porter's name.", True),
    ("Who is the porter?", "There is no public record of the porter.", True),
    ("Who is the porter?", "No public information is available about the porter.", True),
    ("¿Quién es el portero?", "No sé quién es el portero.", True),
    ("Quem é o porteiro?", "Não sei quem é o porteiro.", True),
    ("Hello!", "Hi! How can I help?", False),
])
@pytest.mark.parametrize("stream", [False, True])
async def test_a_direct_answer_with_missing_information_checks_the_project_files(prompt, answer, needs_files, stream):
    question = [{"role": "user", "content": prompt}]

    async def ask(_messages):
        return jev_route.JevRoute(direct=True, p_direct=0.9, needs_search=False)

    for has_files in (False, True):
        route = await decide_route(
            history=question, has_non_text_input=False, has_attachments=False, has_disabled_connections=False,
            has_files=has_files, jev=ask,
        )
        assert route.route == DIRECT_CONTEXT
        provider = _Provider([_text(answer), _complete()])
        read = direct_answer.start_answer if stream else direct_answer.complete_answer
        reply = await read(_binding(provider), history=question, has_files=route.has_files)
        if has_files and needs_files:
            assert reply == direct_answer.Delegated("files_present")
        else:
            assert (reply.first_text if stream else reply.text) == answer


@pytest.mark.asyncio
@pytest.mark.parametrize(("ending", "why"), [
    ([_text("More."), _tool_start()], "tool_call"),
    ([_text(" Lo recordaré "), _text("para la próxima vez."), _complete()], "router_answer_promised_memory"),
    ([_text(" Vou lembrar "), _text("disso."), _complete()], "router_answer_promised_memory"),
    ([_text("More."), _complete(stop_reason="max_tokens")], "cut_off"),
    ([_text(" Install the ChatGPT app."), _complete()], "router_answer_named_foreign_product"),
])
@pytest.mark.parametrize("read", [direct_answer.start_answer, direct_answer.complete_answer])
async def test_a_late_tool_call_cut_off_or_rejected_passage_delegates(read, ending, why):
    provider = _Provider([_text("Revenue was positive. " * 60), *ending])
    assert await read(_binding(provider), history=_RECALL) == direct_answer.Delegated(why)
    assert provider.closed


@pytest.mark.asyncio
async def test_the_remote_turns_zdr_read_never_fails_the_turn(monkeypatch):
    # No credential: left to the producer. A failing read: None, not an exception.
    from cowork.db.scoped import TenantScope

    handler = ResponsesHandler()
    handler.scope = TenantScope(org_mode=True, org_id="o", user_id="u")
    handler.mindshub_bearer = ""
    assert await handler._zdr_state_quietly(None) is None

    async def broken(*_args, **_kwargs):
        raise RuntimeError("auth down")

    monkeypatch.setattr(handler, "zdr_state", broken)
    handler.mindshub_bearer = "jwt"
    assert await handler._zdr_state_quietly(None) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("on", "tools"), [(True, frozenset()), (False, {"web_search", "web_fetch"})])
async def test_a_desktop_direct_answer_reads_zdr_with_the_stored_key(monkeypatch, on, tools):
    # The desktop has no caller bearer or minted key, so it asks on its stored MindsHub key.
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.handlers.responses import _allowed_web_tools

    handler = _gate(monkeypatch, _settings(), stored_key="stored")
    handler.scope = LOCAL_SCOPE
    asked = _zdr(monkeypatch, on)

    state = await handler._direct_answer_zdr()

    assert asked == ["stored"]
    assert _allowed_web_tools(Provider.MINDS_CLOUD, zdr_on=state is ZdrState.ON) == tools


@pytest.mark.asyncio
async def test_a_direct_answer_off_mindshub_reads_no_zdr(monkeypatch):
    from cowork.db.scoped import LOCAL_SCOPE

    handler = _gate(monkeypatch, _settings(planning=Provider.ANTHROPIC), stored_key="stored")
    handler.scope = LOCAL_SCOPE
    asked = _zdr(monkeypatch, True)

    assert await handler._direct_answer_zdr() is None
    assert asked == []


@pytest.mark.asyncio
async def test_a_direct_answer_reuses_the_turns_zdr_read(monkeypatch):
    handler = _gate(monkeypatch, _settings(), stored_key="stored")
    handler.turn_zdr = ZdrState.OFF
    asked = _zdr(monkeypatch, True)

    assert await handler._direct_answer_zdr() is ZdrState.OFF
    assert asked == []


def _pin_desktop(monkeypatch, *, token="session-jwt", key="mdb_turn_a"):
    """A desktop that sent its mounted organization and holds a turn key for it."""
    from datetime import datetime, timedelta, timezone

    from cowork.common.settings import runtime_credential

    monkeypatch.setattr(runtime_credential, "_minds_credential", token)
    monkeypatch.setattr(runtime_credential, "_organization_id", "org-a")
    monkeypatch.setattr(
        runtime_credential,
        "_inference_key",
        runtime_credential.InferenceKey(
            value=key,
            organization_id="org-a",
            instance_id="desktop-1",
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=30),
        ),
    )


@pytest.mark.asyncio
async def test_a_pinned_desktops_jev_gate_bills_its_turn_key(monkeypatch):
    """After a web org switch the session token names the other organization,
    so the decision must go out on the key pinned to the desktop's own."""
    import cowork.handlers.responses as responses
    from cowork.common.settings.user_settings import UserSettings

    _pin_desktop(monkeypatch)
    settings = UserSettings.model_validate({"planning_provider": "minds_cloud", "minds_api_key": "session-jwt"})
    monkeypatch.setattr(responses, "get_user_settings", lambda *_a, **_k: settings)

    seen = await _asked(monkeypatch, ResponsesHandler())

    assert seen["target"].api_key == "mdb_turn_a"


@pytest.mark.asyncio
@pytest.mark.parametrize(("answer", "reply", "reason"), [
    ("Paris. Let me know if you'd like me to build a chart of it.", "sure, go ahead please", "follow_up_to_router_answer"),
    ("Claro. Si quieres, preparo un resumen.", "sí, hazlo", "follow_up_to_router_answer"),
    ("Gern. Soll ich eine Tabelle erstellen.", "ja bitte", "follow_up_to_router_answer"),
    # A real question after the offer is Jev's to route.
    ("Paris. Let me know if you'd like more.", "and what is the capital of Spain then, by the way?", "jev_direct"),
])
async def test_a_short_reply_to_an_offer_without_a_question_mark_goes_to_the_agent(answer, reply, reason):
    decision = await decide_route(**_route_kwargs(
        [{"role": "user", "content": "capital of France"}, {"role": "assistant", "content": answer},
         {"role": "user", "content": reply}],
        after_router_answer=True, jev=_jev(jev_route.JevRoute(direct=True, p_direct=0.9)),
    ))

    assert decision.reason == reason


@pytest.mark.asyncio
async def test_a_stalled_close_cannot_hold_the_direct_answer(monkeypatch, caplog):
    class Stalled:
        async def aclose(self):
            await asyncio.Event().wait()

    monkeypatch.setattr(direct_answer, "_CLOSE_SECONDS", 0.01)
    await asyncio.wait_for(direct_answer._close_answer(Stalled()), timeout=1)
    assert any(getattr(record, "phase", None) == "close" for record in caplog.records)
