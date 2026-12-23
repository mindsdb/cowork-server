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


# ── step mode (ENG-5822): one consult of the person's planning model for a stuck step ──

@pytest.fixture
def step_mode(monkeypatch, llm):
    """Voice v2 on the desktop, and a person whose selected planning model is set."""
    from cowork.api.v1.endpoints import voice as voice_ep
    from cowork.services import computer, quick_edit

    state = SimpleNamespace(planning="the-planning-model", resolved=0, enabled=True)
    monkeypatch.setattr(voice_ep, "get_app_settings", lambda: SimpleNamespace(voice_v2_enabled=state.enabled))
    monkeypatch.setattr(computer, "on_desktop", lambda: True)

    async def settings(scope):
        return SimpleNamespace(resolved_planning_model=state.planning)

    resolve = quick_edit.resolve_backend

    async def counted(scope, *args, **kwargs):
        state.resolved += 1
        return await resolve(scope, *args, **kwargs)

    monkeypatch.setattr(quick_edit, "load_user_settings", settings)
    monkeypatch.setattr(quick_edit, "resolve_backend", counted)
    voice_consult._step_asked.clear()
    return state


SLACK = {"front_app": "Slack", "front_window": "acme-team - Slack",
         "screen_names": ["acmehub-payments", "acmehub-design", "general", "Send"],
         "memory": {"last_place": {"app": "Slack"}}}


def _step_body(say="open acme payments", tried=None, **extra):
    return {"kind": "step", "say": say, "context": extra.pop("context", SLACK),
            "tried": tried or {"macro": "open_place", "params": {"name": "acme payments"}},
            "check": {"ok": False, "line": "Still in general.", "checked": "place"},
            "error": None, "instruction": extra.pop("instruction", "i-1"), **extra}


async def test_a_stuck_step_gets_one_recovery_step_in_the_screens_spelling(step_mode, llm):
    llm.llm = FakeLLM(calls=[_call("click", label="Acmehub-Payments", of="row")])
    answered = await _consult(_step_body())

    assert answered.status_code == 200, answered.text
    got = answered.json()
    assert got["pick"]["macro"] == "click" and got["pick"]["params"] == {"label": "acmehub-payments", "of": "row"}
    assert got["pick"]["place"] == {"app": "Slack"}
    assert got["model"] == "the-persons-model" and got["id"].startswith("consult_") and "cant" not in got
    assert answered.headers["X-Consult-Model"] == "the-persons-model" and "X-Consult-Ms" in answered.headers
    [(role, asked)] = llm.llm.seen
    assert role == "plan"  # the planning role: the person's selected planning model
    names = {t["name"] for t in asked["tools"]}
    assert {"click", "ask"} <= names and not names & {"anton", "refuse", "confirm", "yes", "none"}
    said = json.loads(asked["messages"][0]["content"][0]["text"])
    assert said["tried"] == {"macro": "open_place", "params": {"name": "acme payments"}}
    assert said["check"] == {"ok": False, "line": "Still in general.", "checked": "place"}
    assert "acmehub-payments" in said["screen_names"]
    assert llm.closed == 1


@pytest.mark.parametrize("call", [
    _call("anton", request="do it all"),           # never a recovery
    _call("confirm", action="send"),               # nor a confirm the model makes up
    _call("click", label="x", colour="red"),       # a param the contract doesn't have
    _call("click", label="x", nth="two"),          # a param of the wrong type
    _call("type_text", field="Search"),            # without the text it requires
    _call("list_rows", op="shuffle"),              # a value outside the contract's
    _call("teleport", to="Slack"),                 # no such macro
])
async def test_a_recovery_outside_the_contract_is_cant(step_mode, llm, call):
    llm.llm = FakeLLM(calls=[call])
    got = (await _consult(_step_body())).json()
    assert got["pick"] is None and got["cant"] is True and got["reason"] == "outside_contract"


async def test_the_model_may_say_it_cant_or_ask_one_question(step_mode, llm):
    llm.llm = FakeLLM(content='{"cant": "The channel is not in the sidebar."}')
    got = (await _consult(_step_body(instruction="i-cant"))).json()
    assert got["pick"] is None and got["cant"] is True and got["reason"] == "The channel is not in the sidebar."

    llm.llm = FakeLLM(calls=[_call("ask", question="Payments or design?")])
    got = (await _consult(_step_body(instruction="i-ask"))).json()
    assert got["pick"] == {"macro": "ask", "params": {"question": "Payments or design?"}}


async def test_one_consult_per_instruction(step_mode, llm):
    llm.llm = FakeLLM(calls=[_call("click", label="acmehub-payments", of="row")])
    first = (await _consult(_step_body(instruction="i-once"))).json()
    again = (await _consult(_step_body(instruction="i-once"))).json()
    assert first["pick"]["macro"] == "click"
    assert again["pick"] is None and again["reason"] == "already_consulted" and "id" not in again
    assert len(llm.llm.seen) == 1


async def test_without_an_instruction_id_what_was_said_is_the_instruction(step_mode, llm):
    llm.llm = FakeLLM(calls=[_call("click", label="acmehub-payments", of="row")])
    await _consult(_step_body(instruction=""))
    again = (await _consult(_step_body(say="Open  ACME payments", instruction=""))).json()
    assert again["reason"] == "already_consulted" and len(llm.llm.seen) == 1


async def test_a_slow_model_times_out_as_cant():
    slow = FakeLLM(calls=[_call("click", label="acmehub-payments")], delay=1.0)
    voice_consult._step_asked.clear()
    done = await voice_consult.step_consult(
        SimpleNamespace(org_id="o", user_id="u"), say="open acme payments", context=SLACK,
        tried={"macro": "open_place", "params": {"name": "acme payments"}}, llm=slow, timeout=0.05,
    )
    assert done.pick is None and done.error == "timeout" and done.ms < 1000
    assert done.as_response()["cant"] is True and done.as_response()["reason"] == "timeout"
    assert voice_consult.STEP_TIMEOUT_S < 8.0  # within the client's wait


@pytest.mark.parametrize("body", [
    _step_body(tried={"macro": "confirm", "params": {"action": "send"}}, instruction="i-confirm"),
    _step_body(tried={"macro": "refuse", "params": {"reason": "secure_field"}}, instruction="i-refuse"),
    _step_body(say="type my password", tried={"macro": "type_text", "params": {"text": "x"}}, instruction="i-pw"),
])
async def test_no_consult_after_a_refuse_or_a_confirm(step_mode, llm, body):
    got = (await _consult(body)).json()
    assert got["pick"] is None and got["reason"] == "not_stuck" and llm.llm.seen == []


async def test_a_risky_recovery_still_asks_or_never_runs(step_mode, llm):
    llm.llm = FakeLLM(calls=[_call("submit")])
    got = (await _consult(_step_body(say="get the reply out", tried={"macro": "press_keys", "params": {"combo": "return"}},
                                     instruction="i-send"))).json()
    assert got["pick"]["macro"] == "confirm" and got["pick"]["params"]["action"] == "send"

    llm.llm = FakeLLM(calls=[_call("click", label="Book now", of="button")])
    got = (await _consult(_step_body(say="pick the first hotel", instruction="i-book"))).json()
    assert got["pick"] is None and got["reason"] == "risky"

    llm.llm = FakeLLM(calls=[_call("type_text", text="rm -rf build", submit=True)])
    terminal = {"front_app": "Terminal", "front_window": "acme - zsh", "screen_names": []}
    got = (await _consult(_step_body(say="clean the build", context=terminal, instruction="i-rm",
                                     tried={"macro": "type_text", "params": {"text": "make clean", "submit": True}}))).json()
    assert got["pick"] is None and got["reason"] == "risky"


async def test_the_same_step_again_is_cant(step_mode, llm):
    llm.llm = FakeLLM(calls=[_call("open_place", name="ACMEHUB-payments")])  # the screen's name, as tried
    hidden = {**SLACK, "screen_names": ["general", "Send"]}  # not shown: a visible item would be clicked instead
    got = (await _consult(_step_body(instruction="i-same", context=hidden,
                                     tried={"macro": "open_place", "params": {"name": "acmehub-payments"}}))).json()
    assert got["pick"] is None and got["reason"] == "same_step"


async def test_no_selected_planning_model_is_cant_and_asks_no_other(step_mode, llm):
    step_mode.planning = None
    got = (await _consult(_step_body(instruction="i-none"))).json()
    assert got == {"pick": None, "cant": True, "reason": "no_planning_model", "ms": 0}
    assert step_mode.resolved == 0 and llm.llm.seen == []


async def test_step_consult_is_where_voice_step_is(step_mode, llm):
    step_mode.enabled = False
    assert (await _consult(_step_body(instruction="i-off"))).status_code == 404
    # The step loop's consult is unchanged.
    llm.llm = FakeLLM(content='{"plan": ["Open Sound"], "confident": false}')
    assert (await _consult(_body())).status_code == 200


async def test_a_recovery_that_looks_for_something_on_screen_clicks_its_full_label(step_mode, llm):
    chip = "11:30am to 12pm, Acme Standup, Dana Example, Accepted, December 22, 2026"
    calendar = {"front_app": "Google Chrome", "front_window": "Google Calendar - Week of December 21, 2026",
                "screen_names": ["Today", "Create"], "elements": [{"role": "button", "label": chip}, {"role": "button", "label": "Create"}]}
    llm.llm = FakeLLM(calls=[_call("scroll_find", text="Acme Standup")])
    got = (await _consult(_step_body(say="click the Acme Standup meeting", context=calendar, instruction="i-chip",
                                     tried={"macro": "click", "params": {"label": "Acme Standup", "of": "event"}}))).json()
    assert got["pick"]["macro"] == "click" and got["pick"]["params"] == {"label": chip, "of": "event"}
    said = json.loads(llm.llm.seen[0][1]["messages"][0]["content"][0]["text"])
    assert said["elements"][0] == {"role": "button", "label": chip}  # the whole label, its date kept


async def test_a_navigation_recovery_is_browse_and_never_a_widget_step(step_mode, llm):
    chrome = {"front_app": "Google Chrome", "front_window": "New Tab", "screen_names": ["Search Google or type a URL"]}
    for wrong in (_call("widget_set", title="x", label="y", value="mail.google.com"),
                  _call("replace_text", text="mail.google.com"), _call("tab", op="title", title="mail.google.com")):
        llm.llm = FakeLLM(calls=[wrong])
        got = (await _consult(_step_body(say="Go to mail.google.com in the new tab", context=chrome,
                                         instruction=f"i-nav-{wrong.name}",
                                         tried={"macro": "type_text", "params": {"text": "mail.google.com"}}))).json()
        assert got["pick"]["macro"] == "browse" and got["pick"]["params"] == {"op": "url", "url": "mail.google.com"}, wrong.name
    # A widget step with no widget on screen is never a recovery.
    llm.llm = FakeLLM(calls=[_call("widget_set", title="x", label="y", value="3")])
    got = (await _consult(_step_body(instruction="i-widget"))).json()
    assert got["pick"] is None and got["reason"] == "outside_contract"


def _compose_body(say="tell her I'm running late", **extra):
    return {"kind": "compose", "say": say, "instruction": extra.pop("instruction", "i-c1"),
            "context": extra.pop("context", {"app": "Slack", "window": "Dana Example (DM)", "field": "Message Dana Example",
                                              "to": "Dana Example", "thread": ["Dana Example: are you joining at 3?"],
                                              "draft": ""}), **extra}


async def test_compose_writes_with_the_planning_model_and_its_context(step_mode, llm):
    llm.llm = FakeLLM(calls=[_call("write_text", text="Running about 10 minutes late, sorry!")])
    answered = await _consult(_compose_body())
    got = answered.json()
    assert got["text"] == "Running about 10 minutes late, sorry!" and got["by"] == "model" and "cant" not in got
    assert got["model"] == "the-persons-model" and step_mode.resolved == 1
    [(role, asked)] = llm.llm.seen
    assert role == "plan"
    said = json.loads(asked["messages"][0]["content"][0]["text"])
    assert said["to"] == "Dana Example" and said["request"] == "tell her I'm running late"
    assert said["visible thread"] == ["Dana Example: are you joining at 3?"]


async def test_compose_takes_the_realtime_models_text_unless_it_is_the_instruction_said_back(step_mode, llm):
    got = (await _consult(_compose_body(candidate="Running late, sorry!"))).json()
    assert got["text"] == "Running late, sorry!" and got["by"] == "realtime" and step_mode.resolved == 0
    llm.llm = FakeLLM(calls=[_call("write_text", text="Running late, be there soon.")])
    got = (await _consult(_compose_body(candidate="tell her I'm running late"))).json()
    assert got["text"] == "Running late, be there soon." and got["by"] == "model"


async def test_compose_without_a_planning_model_or_in_time_is_cant(step_mode, llm):
    step_mode.planning = None
    got = (await _consult(_compose_body())).json()
    assert got["text"] is None and got["cant"] is True and got["reason"] == "no_planning_model" and llm.llm.seen == []
    slow = FakeLLM(calls=[_call("write_text", text="x")], delay=1.0)
    done = await voice_consult.compose(say="tell her I'm running late", context={}, llm=slow, timeout=0.05)
    assert done.text == "" and done.error == "timeout" and done.as_response()["cant"] is True


async def test_compose_is_where_voice_step_is(step_mode, llm):
    step_mode.enabled = False
    assert (await _consult(_compose_body())).status_code == 404


async def test_a_recovery_never_types_a_description_and_reply_only_opens_a_draft(step_mode, llm):
    llm.llm = FakeLLM(calls=[_call("type_text", text="tell her I'm running late", field="Message Dana Example")])
    got = (await _consult(_step_body(say="tell her I'm running late", instruction="i-tell",
                                     tried={"macro": "click", "params": {"label": "Message Dana Example"}}))).json()
    assert got["pick"]["macro"] == "type_text" and "text" not in got["pick"]["params"]
    assert got["pick"]["params"]["compose"]["instruction"] == "tell her I'm running late"
    llm.llm = FakeLLM(calls=[_call("click", label="Reply", of="button")])
    got = (await _consult(_step_body(say="reply to it", instruction="i-reply",
                                     tried={"macro": "press_keys", "params": {"combo": "r"}}))).json()
    assert got["pick"]["macro"] == "click" and got["pick"]["params"]["label"] == "Reply"


async def test_a_recovery_to_a_place_never_closes_the_switcher_and_says_what_its_check_must_see(step_mode, llm):
    switcher = {"front_app": "Slack", "front_window": "acme-team - Slack",
                "screen_names": ["Close", "acmehub-daily-stats", "acmehub-design", "general"],
                "memory": {"last_place": {"app": "Slack"}}}
    tried = {"macro": "name_lookup", "params": {"heard": "acme hub daily stats", "prefix": "A"}}
    llm.llm = FakeLLM(calls=[_call("click", label="Close")])
    got = (await _consult(_step_body(say="open the acme hub daily stats channel", context=switcher, tried=tried,
                                     instruction="i-go-1"))).json()
    assert (got["pick"]["macro"], got["pick"]["params"]) == ("click", {"label": "acmehub-daily-stats"})
    assert got["expect"] == {"place": "acmehub-daily-stats"}
    # With no such item shown, closing the switcher is never a recovery.
    llm.llm = FakeLLM(calls=[_call("click", label="Close")])
    got = (await _consult(_step_body(say="open the acme hub daily stats channel", instruction="i-go-2", tried=tried,
                                     context={**switcher, "screen_names": ["Close", "general"]}))).json()
    assert got["pick"] is None and got["reason"] == "dismisses"
    said = json.loads(llm.llm.seen[0][1]["messages"][0]["content"][0]["text"]) and llm.llm.seen[0][1]["system"]
    assert "never close, cancel or dismiss" in said


@pytest.mark.parametrize("shown", ["acmehub_daily_stats", "AcmeHub-Daily-Stats", "acme.hub.daily.stats", "#AcmeHubDailyStats",
                                   "acmehub_daily_stats (Channel)"])
async def test_a_recovery_to_a_place_clicks_the_visible_item_by_the_shared_name_rule(step_mode, llm, shown):
    context = {"front_app": "Slack", "front_window": "inbound-inquiries (Channel) - Acme - Slack",
               "screen_names": ["inbound-inquiries", "acmehub_payments", shown], "memory": {"last_place": {"app": "Slack"}}}
    llm.llm = FakeLLM(calls=[_call("click", label="inbound-inquiries")])
    got = (await _consult(_step_body(say="Can you open the channel Acme Hub Daily Stats", context=context,
                                     tried={"macro": "open_place", "params": {"name": "Acme Hub Daily Stats", "kind": "channel"}},
                                     instruction=f"i-shown-{shown}"))).json()
    assert got["pick"]["params"] == {"label": shown.lstrip("#")}


async def test_typing_is_never_tried_twice_and_a_terminal_submit_asks(step_mode, llm):
    terminal = {"front_app": "Terminal", "front_window": "acme-api - claude", "screen_names": []}
    llm.llm = FakeLLM(calls=[_call("type_text", text="ship it", field="prompt")])
    got = (await _consult(_step_body(say='Type "ship it"', context=terminal, instruction="i-retype",
                                     tried={"macro": "type_text", "params": {"text": "ship it"}}))).json()
    assert got["pick"] is None and got["reason"] == "retype"
    llm.llm = FakeLLM(calls=[_call("type_text", text="ship it", submit=True)])
    got = (await _consult(_step_body(say="get the release out", context=terminal, instruction="i-term",
                                     tried={"macro": "click", "params": {"label": "prompt"}}))).json()
    assert got["pick"] == {"macro": "confirm", "params": {"action": "send", "text": "ship it", "app": "Terminal"}}, got
