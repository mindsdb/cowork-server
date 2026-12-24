"""The voice loop (step-loop.1, voice_loop): one exact next step per turn from the goal, the window's state and the
steps so far; the planning model in the same call when the run stops making progress; sends, deletes and terminal
Return asked first. The scenarios replay real calls' shapes with made-up names and scripted state."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from cowork.server import create_app
from cowork.services import tool_router, voice_loop

CONTRACT_PATH = Path(__file__).resolve().parents[1] / "evals/voice_agent/datasets/v2/fixtures/step_loop.json"
CONTRACT_SHA = "e6998717256c39ac5fd8299bdfe28db148a3a44e8a1ef32880ee9aa9aac88d8f"
ACCESS = tool_router.Access(target=object(), model="decider-x")  # type: ignore[arg-type]


def test_the_contract_is_the_one_the_client_vendors_and_matches_the_tools():
    assert hashlib.sha256(CONTRACT_PATH.read_bytes()).hexdigest() == CONTRACT_SHA
    contract = json.loads(CONTRACT_PATH.read_text())
    assert contract["version"] == voice_loop.CONTRACT
    assert tuple(contract["step"]["action"]) == voice_loop.ACTIONS
    assert [t["function"]["name"] for t in voice_loop.TOOLS] == list(voice_loop.ACTIONS)


def _el(id_, role, label, value="", frame=(0, 0, 10, 10), **more):
    return {"id": id_, "role": role, "label": label, "value": value, "frame": list(frame), "enabled": True, **more}


SLACK = {"front_app": "Slack", "window": "acmehub daily stats - Brightline - Slack", "screen": {"w": 1512, "h": 982},
         "elements": [
             _el("w1", "AXStaticText", "acmehub daily stats - Brightline - Slack", frame=(400, 0, 600, 24)),
             _el("sb", "AXScrollArea", "Channels", frame=(70, 120, 260, 700), name="sidebar",
                 scroll={"visible": [0, 12], "total": 40, "axis": "vertical"}),
             _el("r1", "AXRow", "acmehub daily stats", frame=(80, 300, 240, 28), area="sb"),
             _el("r2", "AXRow", "general", frame=(80, 330, 240, 28), area="sb"),
             _el("mn", "AXScrollArea", "Messages", frame=(340, 120, 1100, 700), name="main",
                 scroll={"visible": [0, 20], "total": 300, "axis": "vertical"}),
             _el("sf", "AXTextField", "Search Brightline", frame=(500, 30, 500, 28)),
             _el("cp", "AXTextArea", "Message #general", frame=(340, 860, 1100, 60)),
             _el("sn", "AXButton", "Send now", frame=(1400, 880, 30, 30)),
             _el("off", "AXButton", "Archive", frame=(10, 10, 10, 10), enabled=False),
         ]}
TERMINAL = {"front_app": "Terminal", "window": "pebble-backend - claude", "screen": {"w": 1512, "h": 982},
            "elements": [_el("t1", "AXTextArea", "shell", value="> ", frame=(0, 30, 1512, 900), focused=True)]}


class Models:
    """Scripted decisions and planning answers; each asked in turn, counted."""

    def __init__(self, monkeypatch, decide=(), plan=()):
        self.decide, self.plan = list(decide), list(plan)
        self.decided = self.planned = 0
        self.prompts: list[str] = []

        async def fake_decide(access, prompt, timeout, tools=None, fill=None):
            self.decided += 1
            self.prompts.append(prompt)
            got = self.decide.pop(0)
            if isinstance(got, Exception):
                raise got
            return got[0], got[1], "decider-x"

        async def fake_plan(llm, prompt, timeout):
            self.planned += 1
            self.prompts.append(prompt)
            got = self.plan.pop(0)
            if isinstance(got, Exception):
                raise got
            return got[0], got[1], "planner-y"

        monkeypatch.setattr(voice_loop, "_decide", fake_decide)
        monkeypatch.setattr(voice_loop, "_plan", fake_plan)

    async def planning(self):
        return SimpleNamespace()


async def _next(models, goal, state, history=(), corrections=(), access=ACCESS, planning=True):
    return await voice_loop.next_step(goal=goal, corrections=list(corrections), state=state, history=list(history),
                                      access=access, planning=models.planning if planning else None)


def _ran(step, ok=True, verified=True, changed=True, line="", by="decisions"):
    return {"step": step, "by": by, "result": {"ok": ok, "verified": verified, "changed": changed, "line": line}}


def test_the_decisions_model_gets_every_id_as_a_choice():
    # 11:08: a free-string target_id can't be asked of a choices-only decisions model, so it only ever said done.
    tools = voice_loop.decision_tools(SLACK, "open the acmehub daily stats channel")
    compiled = tool_router.compile_tools(tools, model="jev-1.13.0")
    assert {a.kind for a in compiled.tools["click"].args if a.name == "target_id"} == {"choice"}
    click = next(t for t in tools if t["function"]["name"] == "click")["function"]["parameters"]["properties"]["target_id"]
    assert click["enum"][0] == "r1" and "off" not in click["enum"]
    scroll = next(t for t in tools if t["function"]["name"] == "scroll")["function"]["parameters"]["properties"]["scroll_area_id"]
    assert set(scroll["enum"]) == {"sb", "mn"}


async def test_a_step_names_one_element_of_the_state_filled_from_its_id(monkeypatch):
    models = Models(monkeypatch, decide=[("click", {"target_id": "r1", "expect": "the channel opens", "why": "sidebar row"})])
    got = await _next(models, "open the acmehub daily stats channel", SLACK)
    assert got.by == "decisions" and got.model == "decider-x" and not got.escalated
    assert got.step["action"] == "click"
    assert got.step["target"] == {"id": "r1", "role": "AXRow", "label": "acmehub daily stats", "frame": [80, 300, 240, 28]}
    assert got.as_response()["contract"] == "step-loop.1"
    prompt = json.loads(models.prompts[0])
    assert prompt["goal"] == "open the acmehub daily stats channel"
    assert {"id": "sb", "name": "sidebar"}.items() <= next(e for e in prompt["state"]["elements"] if e["id"] == "sb").items()


async def test_an_id_not_in_the_state_or_a_disabled_one_goes_to_the_planning_model(monkeypatch):
    models = Models(monkeypatch, decide=[("click", {"target_id": "nope", "expect": "x"}), ("click", {"target_id": "off", "expect": "x"})],
                    plan=[("click", {"target_id": "r1", "expect": "the channel opens"})] * 2)
    got = await _next(models, "open acmehub daily stats", SLACK)
    assert (got.by, got.model, got.escalated, got.reason) == ("planning", "planner-y", True, "unknown_target")
    assert got.step["target"]["id"] == "r1"
    got = await _next(models, "open acmehub daily stats", SLACK)
    assert got.reason == "disabled_target" and got.by == "planning"


async def test_typed_text_is_the_fields_words_never_the_goal(monkeypatch):
    # 10:38: "type Minds" typed the goal's words. The decider echoing the instruction is refused; the planner's stands.
    goal = "type acmehub into the search"
    models = Models(monkeypatch, decide=[("type", {"target_id": "sf", "text": "type acmehub into the search", "expect": "x"})],
                    plan=[("type", {"target_id": "sf", "text": "acmehub", "expect": "the search field holds acmehub"})])
    got = await _next(models, goal, SLACK)
    assert got.reason == "text_is_instruction" and got.step["text"] == "acmehub" and got.by == "planning"
    ok, _ = voice_loop.checked("type", {"target_id": "cp", "text": "enter the room at 5, see you"}, SLACK, "tell general I'll be late")
    assert ok is not None and ok["text"] == "enter the room at 5, see you"  # words that start like an instruction, not the goal
    assert voice_loop.checked("replace", {"target_id": "sf", "text": "  "}, SLACK, "g") == (None, "no_text")


async def test_a_scroll_always_names_its_scroll_area(monkeypatch):
    # 10:38: "scroll the channels" scrolled the main pane. The step carries the sidebar's area and its target.
    models = Models(monkeypatch, decide=[("scroll", {"scroll_area_id": "sb", "direction": "down", "amount": "page", "expect": "more channels"})])
    got = await _next(models, "scroll down the channels on the left", SLACK)
    assert (got.step["scroll_area_id"], got.step["target"]["label"], got.step["amount"]) == ("sb", "Channels", "page")
    assert voice_loop.checked("scroll", {"direction": "down", "amount": "bit"}, SLACK, "g") == (None, "unknown_scroll_area")


async def test_the_same_failed_step_twice_goes_to_the_planning_model_without_the_decider(monkeypatch):
    # 05:24: the click on the channel "changed nothing", twice. The third turn is the planning model's, in this call.
    title = voice_loop.checked("click", {"target_id": "w1", "expect": "channel opens"}, SLACK, "g")[0]
    history = [_ran(title, verified=False, changed=False, line="Nothing changed on screen.")] * 2
    models = Models(monkeypatch, plan=[("click", {"target_id": "r1", "expect": "the channel header shows"})])
    got = await _next(models, "open the channel that says acmehub daily stats", SLACK, history)
    assert models.decided == 0 and models.planned == 1
    assert (got.by, got.model, got.reason, got.step["target"]["id"]) == ("planning", "planner-y", "same_failure", "r1")


async def test_no_change_after_two_steps_and_a_planning_run_that_isnt_landing_stay_with_the_planner(monkeypatch):
    a = voice_loop.checked("click", {"target_id": "r2", "expect": "x"}, SLACK, "g")[0]
    b = voice_loop.checked("key", {"keys": "cmd+k", "expect": "x"}, SLACK, "g")[0]
    models = Models(monkeypatch, plan=[("key", {"keys": "escape", "expect": "x"}), ("click", {"target_id": "r1", "expect": "x"})])
    got = await _next(models, "open acmehub", SLACK, [_ran(a, changed=False), _ran(b, changed=False)])
    assert got.reason == "no_change" and got.by == "planning"
    got = await _next(models, "open acmehub", SLACK, [_ran(got.step, verified=False, by="planning")])
    assert got.reason == "planning_run" and models.decided == 0
    # Once the planner's step lands, the decider has the run again.
    models.decide.append(("done", {"why": "the channel is open"}))
    got = await _next(models, "open acmehub", SLACK, [_ran(got.step, by="planning")])
    assert got.by == "decisions" and got.step["action"] == "done"


async def test_done_over_an_unverified_step_is_checked_by_the_planner(monkeypatch):
    # 10:38: "close that" was answered "Cleared." while nothing had closed.
    esc = voice_loop.checked("key", {"keys": "escape", "expect": "the dialog closes"}, SLACK, "g")[0]
    models = Models(monkeypatch, decide=[("done", {"say": "Cleared."})], plan=[("fail", {"why": "the dialog is still open"})])
    got = await _next(models, "close that", SLACK, [_ran(esc, verified=False, line="The dialog is still open.")])
    assert got.reason == "done_unverified" and got.step["action"] == "fail" and got.by == "planning"


async def test_return_in_a_terminal_is_asked_with_the_exact_text_then_run_on_yes(monkeypatch):
    # 05:33: words for a terminal prompt. Typing is a step; Return is asked first, with what was typed.
    typed = voice_loop.checked("type", {"target_id": "t1", "text": "ship it", "expect": "the prompt holds ship it"}, TERMINAL, "g")[0]
    models = Models(monkeypatch, decide=[("key", {"keys": "return", "expect": "the command runs"})])
    got = await _next(models, "type ship it in the backend terminal and run it", TERMINAL, [_ran(typed)])
    assert got.by == "guard" and got.reason == "terminal_return"
    assert got.step["action"] == "ask" and '"ship it"' in got.step["question"]
    assert got.step["confirm_step"]["keys"] == "return"
    asked = {"step": got.step, "result": {"ok": True, "answer": "yes, send it"}}
    got = await _next(models, "type ship it in the backend terminal and run it", TERMINAL, [_ran(typed), asked])
    assert (got.by, got.step["keys"], models.decided) == ("confirmed", "return", 1)
    no = {"step": asked["step"], "result": {"ok": True, "answer": "no, wait"}}
    models.decide.append(("ask", {"question": "What should I change?"}))
    got = await _next(models, "type ship it in the backend terminal and run it", TERMINAL, [_ran(typed), no])
    assert got.step["action"] == "ask" and got.by == "decisions"
    # "yeah no" and "ok wait" start like a yes: the same question again, nothing run and no model asked.
    for held in ("yeah no", "ok wait, don't run it"):
        again = {"step": asked["step"], "result": {"ok": True, "answer": held}}
        got = await _next(models, "type ship it in the backend terminal and run it", TERMINAL, [_ran(typed), again])
        assert got.by == "guard" and got.step == asked["step"] and models.decided == 2


async def test_a_send_button_is_asked_with_the_draft(monkeypatch):
    state = {**SLACK, "elements": [{**e, "value": "running 5 min late", "focused": True} if e["id"] == "cp" else e
                                   for e in SLACK["elements"]]}
    models = Models(monkeypatch, decide=[("click", {"target_id": "sn", "expect": "the message posts"})])
    got = await _next(models, "tell general I'm running late", state)
    assert got.reason == "send" and got.step["question"] == 'Send now "running 5 min late"?'


async def test_no_model_or_a_failing_one_asks_the_person(monkeypatch):
    models = Models(monkeypatch, decide=[RuntimeError("down")], plan=[RuntimeError("down")])
    got = await _next(models, "open acmehub", SLACK)
    assert got.step["action"] == "ask" and got.by == "guard"
    assert got.reason == "decisions_failed: RuntimeError; planning_failed: RuntimeError"
    got = await _next(models, "open acmehub", SLACK, access=tool_router.Access(error="no_model"), planning=False)
    assert got.reason == "no_decisions_model; no_planning_model" and got.step["action"] == "ask"


async def test_corrections_and_history_reach_the_model(monkeypatch):
    ran = voice_loop.checked("type", {"target_id": "sf", "text": "acme", "expect": "x"}, SLACK, "g")[0]
    models = Models(monkeypatch, decide=[("replace", {"target_id": "sf", "text": "acmehub daily", "expect": "x"})])
    got = await _next(models, "search acme", SLACK, [_ran(ran, line='Search says "acme".')], ["no, acmehub daily"])
    assert got.step["action"] == "replace" and got.step["text"] == "acmehub daily"
    prompt = json.loads(models.prompts[0])
    assert prompt["corrections"] == ["no, acmehub daily"] and prompt["history"][0]["result"]["line"] == 'Search says "acme".'


def test_the_operator_passes_the_persons_words_verbatim_only_with_the_loop_on(monkeypatch):
    from cowork.services import voice_operator

    said = [SimpleNamespace(role="user", content="can you search for acmehub daily stats in Slack", tool_calls=None)]
    answer = {"tool_calls": [{"id": "c1", "name": "operate_computer", "arguments": {"goal": "Search Slack", "inputs": {"text": "x"}}}]}
    monkeypatch.setattr(voice_operator, "get_app_settings", lambda: SimpleNamespace(voice_loop=True))
    got = voice_operator.loop_goal(answer, said)
    assert got["tool_calls"][0]["arguments"]["goal"] == "can you search for acmehub daily stats in Slack"
    monkeypatch.setattr(voice_operator, "get_app_settings", lambda: SimpleNamespace(voice_loop=False))
    assert voice_operator.loop_goal(answer, said) is answer


@pytest.fixture
def loop_env(monkeypatch):
    from cowork.api.v1.endpoints import voice as voice_ep
    from cowork.services import computer
    from cowork.services.mindshub_zdr import ZdrState

    state = SimpleNamespace(on=True, desktop=True, usable=True)

    async def zdr(request, scope):
        return ZdrState.OFF

    async def usable(scope, z):
        return state.usable

    async def access_for(scope, **kwargs):
        return tool_router.Access(error="no_model")

    async def no_planning(scope):
        return None

    monkeypatch.setattr(voice_ep, "_zdr_state", zdr)
    monkeypatch.setattr(voice_ep, "_computer_usable", usable)
    monkeypatch.setattr(voice_ep, "_planning_backend", no_planning)
    monkeypatch.setattr(voice_ep, "get_app_settings", lambda: SimpleNamespace(voice_loop=state.on, voice_v2_enabled=True))
    monkeypatch.setattr(computer, "on_desktop", lambda: state.desktop)
    monkeypatch.setattr(tool_router, "access_for", access_for)
    return state


async def _post(body: dict) -> httpx.Response:
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.post("/api/v1/voice/next", headers={"X-MindsHub-Authorization": "Bearer t"}, json=body)


async def test_the_next_route_only_with_the_loop_on_and_on_the_desktop(loop_env):
    got = await _post({"goal": "open acmehub", "state": SLACK})
    assert got.status_code == 200 and got.json()["contract"] == "step-loop.1" and got.json()["step"]["action"] == "ask"
    assert got.headers["X-Voice-Loop-Ms"]
    loop_env.on = False
    assert (await _post({"goal": "open acmehub"})).status_code == 404
    loop_env.on, loop_env.desktop = True, False
    assert (await _post({"goal": "open acmehub"})).status_code == 404
    loop_env.desktop, loop_env.usable = True, False
    assert (await _post({"goal": "open acmehub"})).status_code == 403
    loop_env.usable = True
    assert (await _post({"goal": "x", "state": {"blob": "x" * 250_000}})).status_code == 422
    assert (await _post({"goal": ""})).status_code == 422


@pytest.mark.parametrize(("app", "keys", "kind"), [
    ("Slack", "return", "send"), ("Slack", "cmd+backspace", "delete"), ("Mail", "cmd+shift+d", "send"),
    ("Slack", "cmd+k", ""), ("Terminal", "return", "terminal_return"),
])
def test_step_loop_keys_take_the_computer_deciders_guard(app, keys, kind):
    state = {"front_app": app, "window": "general", "elements": [
        _el("c1", "AXTextArea", "Message #general", value="lunch at noon", frame=(0, 800, 900, 60), focused=True)]}
    step = {"action": "key", "keys": keys}
    got, why = voice_loop.guarded(step, state, [])
    assert why == kind
    assert (got["action"] == "ask" and got["confirm_step"] == step) if kind else got == step
    if kind == "send" and keys == "return":
        assert '"lunch at noon"' in got["question"]


def test_step_loop_typing_a_line_break_into_a_chat_is_asked():
    state = {"front_app": "Slack", "window": "general", "elements": [
        _el("c1", "AXTextArea", "Message #general", frame=(0, 800, 900, 60), focused=True)]}
    step = {"action": "type", "target": {"id": "c1", "label": "Message #general"}, "text": "hi\nall"}
    got, why = voice_loop.guarded(step, state, [])
    assert why == "send" and got["confirm_step"] == step
