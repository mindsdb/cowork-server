"""POST /voice/consult (ENG-5748): the stuck step loop asks the person's own
agent model for a plan, then for help with a screenshot; ``next`` is always
a voice_step call over the observed table."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from cowork.server import create_app
from cowork.services import voice_consult, voice_memory

CONTRACT = Path(__file__).parent / "fixtures" / "computer_contract"
OBSERVE = json.loads((CONTRACT / "observe-elements-only.json").read_text())
PNG = "data:image/png;base64,iVBORw0KGgo="


class FakeLLM:
    """anton's LLMClient as consult uses it: ``code`` for plan, ``plan`` for help."""

    def __init__(self, content="", calls=(), delay=0.0, error=None):
        self.content, self.calls, self.delay, self.error = content, list(calls), delay, error
        self.seen: list[tuple[str, dict]] = []

    async def _answer(self, role, **kwargs):
        self.seen.append((role, kwargs))
        await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return SimpleNamespace(content=self.content, tool_calls=self.calls, model="the-persons-model")

    async def code(self, **kwargs):
        return await self._answer("code", **kwargs)

    async def plan(self, **kwargs):
        return await self._answer("plan", **kwargs)


def _call(tool, **arguments):
    return SimpleNamespace(id="t1", name=tool, input=arguments)


@pytest.fixture
def llm(monkeypatch):
    from cowork.services import quick_edit

    holder = SimpleNamespace(llm=FakeLLM(), closed=0)

    async def resolve_backend(scope, *args, **kwargs):
        async def close():
            holder.closed += 1

        return SimpleNamespace(llm=holder.llm, close=close)

    monkeypatch.setattr(quick_edit, "resolve_backend", resolve_backend)
    monkeypatch.setattr(voice_memory, "gate_for", lambda scope: voice_memory.Gate())
    return holder


@pytest.fixture(autouse=True)
def no_zdr(monkeypatch):
    from cowork.api.v1.endpoints import voice as voice_ep
    from cowork.services.mindshub_zdr import ZdrState

    async def off(request, scope):
        return ZdrState.OFF

    monkeypatch.setattr(voice_ep, "_zdr_state", off)


@pytest.fixture(autouse=True)
def computer_on(monkeypatch):
    """Computer control is on unless a test sets ``state.usable`` False."""
    from types import SimpleNamespace

    from cowork.api.v1.endpoints import voice as voice_ep

    state = SimpleNamespace(usable=True)

    async def usable(scope, zdr):
        return state.usable

    monkeypatch.setattr(voice_ep, "_computer_usable", usable)
    return state


async def _consult(body):
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.post("/api/v1/voice/consult", headers={"X-MindsHub-Authorization": "Bearer t"}, json=body)


def _body(mode="plan", **extra):
    return {"mode": mode, "objective": "Turn on Mute in Sound", "app": "System Settings",
            "last_steps": ["1. click \"Search\": ok"], "observe": OBSERVE, **extra}


async def test_a_plan_with_a_checked_next_step(llm):
    llm.llm = FakeLLM(
        content='```json\n{"plan": ["Open Sound", "Tick Mute"], "confident": true, "where": "The Sound row is on the left."}\n```',
        calls=[_call("click", target="c2")],
    )
    answered = await _consult(_body())

    assert answered.status_code == 200, answered.text
    got = answered.json()
    assert got["plan"] == ["Open Sound", "Tick Mute"]
    assert got["next"] == {"name": "click", "arguments": {"target": "c2"}}
    # Its act, as /decide gives a decided step's: the client runs it the same way.
    assert got["act"] == {"frame_seq": OBSERVE["frame"]["seq"], "table_id": OBSERVE["elements"]["table_id"],
                          "commands": [{"op": "el_press", "n": 2}]}
    assert got["confident"] is True and got["where"] == "The Sound row is on the left."
    assert got["id"].startswith("consult_")
    [(role, asked)] = llm.llm.seen
    assert role == "code" and asked["max_tokens"] == voice_consult.MAX_TOKENS
    assert {t["name"] for t in asked["tools"]} >= {"click", "press_key", "scroll", "done", "ask_person"}
    text = asked["messages"][0]["content"][0]["text"]
    assert "Objective: Turn on Mute in Sound" in text and "- c2: " in text
    assert llm.closed == 1
    assert answered.headers["X-Consult-Model"] == "the-persons-model"


@pytest.mark.parametrize("call", [
    _call("click", target="c999"),          # not in the table
    _call("press_key", key="cmd+q"),        # not one of the keys
    _call("open_app", name="Zoom"),         # not a step tool
    _call("type", target="c1", input="q"),  # no inputs, so no typing
])
async def test_a_next_step_outside_the_table_or_the_tools_is_dropped(llm, call):
    llm.llm = FakeLLM(content='{"plan": [], "confident": true}', calls=[call])
    got = (await _consult(_body())).json()
    assert got["next"] is None and got["confident"] is False


async def test_help_sends_the_screenshot_to_the_agent_model(llm):
    llm.llm = FakeLLM(content='{"plan": ["Click Mute"], "confident": false, "where": "A dialog covers the window."}')
    got = (await _consult(_body("help", images=[PNG, "https://example.com/x.png"]))).json()

    assert got == {"id": got["id"], "plan": ["Click Mute"], "next": None, "act": None, "confident": False,
                   "where": "A dialog covers the window."}
    [(role, asked)] = llm.llm.seen
    assert role == "plan"
    [_text, image] = asked["messages"][0]["content"]
    assert image == {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
    assert "screenshot" in asked["system"]


async def test_plan_mode_never_sends_images(llm):
    llm.llm = FakeLLM(content='{"plan": ["x"], "confident": true}')
    await _consult(_body("plan", images=[PNG]))
    [(_role, asked)] = llm.llm.seen
    assert len(asked["messages"][0]["content"]) == 1 and "screenshot" not in asked["system"]


async def test_a_slow_or_failing_model_is_not_confident(llm, monkeypatch):
    monkeypatch.setattr(voice_consult, "TIMEOUT_S", 0.05)
    monkeypatch.setattr(voice_consult, "HELP_TIMEOUT_S", 0.05)
    llm.llm = FakeLLM(content='{"plan": ["x"], "confident": true}', delay=1)
    slow = (await _consult(_body())).json()
    assert slow["confident"] is False and slow["plan"] == [] and slow["next"] is None

    llm.llm = FakeLLM(error=RuntimeError("boom"))
    failed = (await _consult(_body())).json()
    assert failed["confident"] is False and failed["next"] is None


async def test_an_unreadable_observe_answer_is_a_400(llm):
    answered = await _consult(_body(observe={"elements": "nope"}))
    assert answered.status_code == 400
    assert answered.json()["detail"]["code"] == "bad_state"


async def test_the_frame_picture_never_rides_in_observe(llm):
    llm.llm = FakeLLM(content='{"plan": [], "confident": false}')
    observe = {**OBSERVE, "frame": {**(OBSERVE.get("frame") or {}), "jpeg_b64": "AAAA" * 10}}
    await _consult(_body(observe=observe))
    [(_role, asked)] = llm.llm.seen
    assert "AAAA" not in json.dumps(asked)


async def test_lessons_and_past_actions_that_share_words_go_in_the_prompt(llm, monkeypatch, tmp_path):
    from anton.core.memory.hippocampus import Hippocampus

    Hippocampus(tmp_path).encode_lesson("In System Settings, Mute is under Sound, at the bottom.", topic="voice")
    Hippocampus(tmp_path).encode_lesson("Slack's huddle button is at the top right of a channel.", topic="voice")
    monkeypatch.setattr(voice_memory, "gate_for", lambda scope: voice_memory.Gate(recall=True, record=True, learn=True))
    monkeypatch.setattr(voice_memory, "memory_root", lambda scope: tmp_path)
    llm.llm = FakeLLM(content='{"plan": [], "confident": false}')

    await _consult(_body())

    [(_role, asked)] = llm.llm.seen
    text = asked["messages"][0]["content"][0]["text"]
    assert "Mute is under Sound" in text and "huddle" not in text


async def test_a_fix_that_worked_is_a_lesson_candidate_for_its_own_person(llm, monkeypatch):
    llm.llm = FakeLLM(content='{"plan": ["Open Sound", "Tick Mute"], "confident": true}', calls=[_call("click", target="c2")])
    consulted = (await _consult(_body())).json()

    seen: list = []
    monkeypatch.setattr(voice_memory, "learn_from", lambda scope, access, action, write: seen.append(action))

    async def access_for(scope, **kwargs):
        from cowork.handlers import jev_route
        from cowork.services import tool_router

        return tool_router.Access(target=jev_route.JevTarget.mindshub("https://api.mindshub.ai/v1", "t"), model="d1.3")

    from cowork.services import tool_router

    monkeypatch.setattr(tool_router, "access_for", access_for)
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        done = await client.post("/api/v1/voice/consult/outcome", headers={"X-MindsHub-Authorization": "Bearer t"},
                                 json={"id": consulted["id"], "worked": True})
        again = await client.post("/api/v1/voice/consult/outcome", headers={"X-MindsHub-Authorization": "Bearer t"},
                                  json={"id": consulted["id"], "worked": True})

    assert done.status_code == 204 and again.status_code == 204
    [action] = seen
    assert action.arguments == {"goal": "Turn on Mute in Sound", "app": "System Settings"}
    assert action.result == 'The steps were stuck; this worked: Open Sound; Tick Mute; then click {"target": "c2"}'


async def test_turning_a_fix_into_a_lesson_needs_the_window_proof(handoff_held, monkeypatch):
    """A lesson reaches later voice prompts, so agent code holding the bearer
    token alone can't write one."""
    from tests._launch_handoff import PROOF, TOKEN

    seen: list = []
    monkeypatch.setattr(voice_memory, "learn_from", lambda *a: seen.append(a))
    transport = httpx.ASGITransport(app=create_app(), client=("127.0.0.1", 50000))
    bearer = {"Authorization": f"Bearer {TOKEN}", "X-MindsHub-Authorization": "Bearer t"}
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        refused = await client.post("/api/v1/voice/consult/outcome", headers=bearer, json={"id": "x", "worked": True})
        allowed = await client.post(
            "/api/v1/voice/consult/outcome", headers={**bearer, "X-Cowork-Window-Proof": PROOF},
            json={"id": "x", "worked": True},
        )
    assert refused.status_code == 403 and refused.json()["detail"] == "window_proof_required"
    assert allowed.status_code == 204 and seen == []  # an unknown id: nothing to learn


async def test_consult_reads_nothing_without_computer_control(llm, computer_on):
    computer_on.usable = False
    llm.llm = FakeLLM(content='{"plan": ["x"], "confident": true}')
    refused = await _consult(_body("help", images=[PNG]))
    assert refused.status_code == 403 and refused.json()["detail"]["code"] == "computer_unavailable"
    assert llm.llm.seen == []


async def test_a_stuck_help_takes_three_pictures_and_says_why(llm):
    """ENG-5822: the client's reason and context lines go in as data; up to
    three pictures, the window now first; help waits HELP_TIMEOUT_S."""
    llm.llm = FakeLLM(content='{"plan": ["Tick Mute"], "confident": true}', calls=[_call("click", target="c2")])
    stuck = "no confident step 3 times\nbefore: Chrome > Signup form\n\nrunning: Terminal, Slack"
    got = (await _consult(_body("help", images=[PNG, PNG, PNG], stuck=stuck))).json()
    assert got["next"] == {"name": "click", "arguments": {"target": "c2"}} and got["act"]["commands"][0]["op"] == "el_press"
    [(role, asked)] = llm.llm.seen
    text, *images = asked["messages"][0]["content"]
    assert role == "plan" and len(images) == 3 and "screenshots of the window (the first is now)" in asked["system"]
    assert ("Why the steps are stuck, and what else the app knows:\n- no confident step 3 times\n"
            "- before: Chrome > Signup form\n- running: Terminal, Slack") in text["text"]
    assert "typing it there is the next step: not done" in asked["system"]
    assert voice_consult.HELP_TIMEOUT_S > voice_consult.TIMEOUT_S
    assert (await _consult(_body("help", images=[PNG] * 4))).status_code == 422
    assert (await _consult(_body("help", stuck="x" * 2001))).status_code == 422



async def test_a_bare_tool_call_is_confident_and_empty_fields_are_listed(llm):
    """A model that answers with only the call is sure of it; the prompt
    names the empty text fields a named input could fill."""
    llm.llm = FakeLLM(content="", calls=[_call("click", target="c2")])
    got = (await _consult(_body("help", inputs=["query"]))).json()
    assert got["confident"] is True and got["next"] == {"name": "click", "arguments": {"target": "c2"}}
    [(_role, asked)] = llm.llm.seen
    empty = voice_consult.empty_fields(OBSERVE)
    text = asked["messages"][0]["content"][0]["text"]
    assert (f"Empty text fields: {', '.join(empty)}" in text) if empty else ("Empty text fields" not in text)
    assert voice_consult.empty_fields({"elements": {"items": [
        {"n": 1, "role": "textfield", "name": "Full name", "value": ""},
        {"n": 2, "role": "textfield", "name": "Email", "value": "x@example.com"},
        {"n": 3, "role": "textfield", "name": "Off", "value": "", "enabled": False},
        {"n": 4, "role": "securetextfield", "name": "Password", "value": ""},
        {"n": 5, "role": "button", "name": "Go"},
    ]}}) == ["c1 'Full name'"]
