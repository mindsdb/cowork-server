"""Voice computer control v2's decisions (ENG-5836, cowork.services.voice_v2)
and their route, /api/v1/voice/v2/{job}, behind ``voice_v2_enabled``."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import jsonschema
import pytest

from cowork.handlers import jev_route
from cowork.server import create_app
from cowork.services import tool_router, voice_tools, voice_v2

V2 = Path(__file__).parent.parent / "evals" / "voice_agent" / "datasets" / "v2"
SCHEMA = json.loads((V2 / "action_catalog.schema.json").read_text())
ACCESS = tool_router.Access(target=jev_route.JevTarget(url="https://decisions.example", api_key="k"), model="jev-latest")


def _rows(name: str) -> list[dict]:
    return [json.loads(line) for line in (V2 / name).read_text().splitlines() if line.strip()]


def _case(name: str, case_id: str) -> dict:
    return next(r for r in _rows(name) if r["id"] == case_id)


def _valid(action: dict) -> bool:
    ref = "action" if "id" in action else "resolution"
    return jsonschema.Draft202012Validator({**SCHEMA, "$ref": f"#/$defs/{ref}"}).is_valid(action)


FORM = _case("resolver.jsonl", "r2_submit")["given"]


@pytest.fixture(autouse=True)
def v2_planner(monkeypatch):
    """These tests check v2's planner; the default plan path (v1's step) has its own test."""
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v2")


@pytest.fixture
def no_model(monkeypatch):
    """Any decisions call fails the test: the rules answer alone."""

    async def route(**kwargs):
        raise AssertionError("asked the decisions model")

    monkeypatch.setattr(tool_router, "route", route)


@pytest.fixture
def picks(monkeypatch):
    """The decisions model picks ``picks.tool`` with ``picks.args`` at ``picks.p``."""
    state = SimpleNamespace(tool="press", args={"target": "e6"}, p=0.9, seen=[])

    async def route(**kwargs):
        state.seen.append(kwargs)
        calls = [{"function": {"name": state.tool, "arguments": json.dumps(state.args)}}] if state.tool else []
        return tool_router.RouterResult(tool_calls=calls, model="jev-latest", ms=5, fast_path=False, p=state.p, p_tool=state.p)

    async def route_many(*, asks, state, questions=None, **kwargs):
        """Each choice answered as route() is: the pick where it's offered, none elsewhere."""
        out = {}
        for name, asked in asks.items():
            offered = {t["function"]["name"] for t in asked.tools}
            out[name] = await route(tools=asked.tools, state=state) if picks.tool in offered else \
                tool_router.RouterResult(tool_calls=[], model="jev-latest", ms=5, fast_path=True)
        return out, {}

    picks = state
    monkeypatch.setattr(tool_router, "route", route)
    monkeypatch.setattr(tool_router, "route_many", route_many)
    return state


# ── words the rules take with no model ───────────────────────────────────

@pytest.mark.parametrize("say,kind", [
    ("minimize this", "window.minimize"), ("please scroll down a bit", "pointer.scroll"), ("new tab", "tab.new"),
    ("go to desktop one", "desktop.switch"), ("reload the page", "key.shortcut"), ("press enter", "key.press"),
    ("move this window to desktop 2", "desktop.move_window"),
])
def test_fixed_phrases_are_the_grammars(say, kind):
    action = voice_v2.grammar(say, FORM)
    assert action["kind"] == kind and _valid(action)


def test_a_desktop_that_isnt_there_cant_be_switched_to():
    assert voice_v2.grammar("desktop 5", FORM)["kind"] == "cannot"


@pytest.mark.parametrize("words", ["stop", "para", "pare", "arrête", "stopp, halt", "fermati", "止めて", "멈춰", "停下",
                                   "stop sto", "wait wait st", "hold on"])
def test_stop_in_nine_languages_and_cut_off(words):
    assert voice_v2.is_stop(words)


@pytest.mark.parametrize("words", ["para que sirve esto", "parachute", "stop the music in", "on", "wait for the build"])
def test_a_sentence_that_starts_like_stop_isnt_one(words):
    assert not voice_v2.is_stop(words)


async def test_a_window_named_by_its_title_and_a_minimized_one_restored(no_model):
    given = _case("resolver.jsonl", "r3_downloads_min")["given"]
    done = await voice_v2.resolve(ACCESS, "show my downloads", given)
    assert done.by == "names" and done.first == {"kind": "window.restore", "target": {"window_id": 105}}


async def test_an_input_two_values_fit_asks_which(no_model):
    given = {**FORM, "inputs": ["personal_email", "work_email"]}
    done = await voice_v2.resolve(ACCESS, "put my email in", given)
    assert done.first["kind"] == "ask" and "personal email or work email" in done.first["args"]["question"]


async def test_this_with_nothing_pointed_at_asks(no_model):
    done = await voice_v2.resolve(ACCESS, "click this", {**FORM, "attention": {}})
    assert done.first["kind"] == "ask"


# ── the decisions call and the rules after it ────────────────────────────

async def test_the_model_picks_over_the_states_own_controls(picks):
    done = await voice_v2.resolve(ACCESS, "hit the blue thing at the bottom", FORM)
    assert done.by == "model" and done.first == {"kind": "element.press", "target": {"element_id": 6, "table_id": "t-form"}}
    [asked] = picks.seen
    press = next(t for t in asked["tools"] if t["function"]["name"] == "press")
    options = [o["const"] for o in press["function"]["parameters"]["properties"]["target"]["oneOf"]]
    assert "e6" in options and "e1" not in options  # text fields are filled, not pressed


async def test_an_unsure_pick_asks(picks):
    picks.p = 0.1
    assert (await voice_v2.resolve(ACCESS, "do the thing", FORM)).first["kind"] == "ask"


async def test_a_disabled_control_cant_be_pressed_and_a_destructive_one_asks(picks):
    given = _case("planner.jsonl", "p5_disabled_save")["given"]
    picks.args = {"target": "e6"}
    assert (await voice_v2.resolve(ACCESS, "hit it", given)).first["kind"] == "cannot"
    picks.args = {"target": "e5"}
    assert (await voice_v2.resolve(ACCESS, "hit it", given)).first["kind"] == "ask"


async def test_a_label_two_sections_share_asks_which(picks):
    given = _case("planner.jsonl", "p5_disabled_save")["given"]
    picks.args = {"target": "e2"}
    done = await voice_v2.resolve(ACCESS, "hit it", {**given, "attention": {}})
    assert done.first["kind"] == "ask" and "Newsletter or Profile" in done.first["args"]["question"]


# ── the planner ──────────────────────────────────────────────────────────

async def test_two_misses_in_a_row_escalate(no_model):
    case = _case("planner.jsonl", "p5_loop_submit")
    done = await voice_v2.plan(ACCESS, case["say"], case["given"])
    assert done.first["kind"] == "escalate" and done.as_response()["escalate"]


async def test_a_dialog_on_screen_comes_first_on_every_path(picks):
    case = _case("planner.jsonl", "p5_cookie")
    picks.tool, picks.args = "click", {"target": "c3"}  # v1's step picks Reject all, inside the banner
    done = await voice_v2.plan(ACCESS, case["say"], case["given"])
    assert done.first["kind"] == "element.press" and done.first["target"]["element_id"] == 3
    assert picks.seen[-1]["purpose"] == voice_tools.VOICE_STEP  # a turn with a dialog up asks v1's step
    picks.args = {"target": "c4"}  # the Pro plan link behind the banner: never pressed while it's up
    assert (await voice_v2.plan(ACCESS, case["say"], case["given"])).first["kind"] == "ask"
    picks.tool = ""  # no answer: escalate, as v1's consult does
    assert (await voice_v2.plan(ACCESS, case["say"], case["given"])).first["kind"] == "escalate"


async def test_the_last_failed_action_is_never_repeated(picks, monkeypatch):
    from cowork.services import voice_operator

    picks.tool, picks.args = "click", {"target": "c6"}
    failed = {**FORM, "attempts": [{"action": {"kind": "element.press", "target": {"element_id": 6, "table_id": "t-form"}},
                                    "status": "done", "changed": "nothing"}]}
    assert (await voice_v2.plan(ACCESS, "press submit", failed)).first["kind"] == "escalate"
    stale = {**FORM, "attempts": [{**failed["attempts"][0], "status": "failed", "error": "stale_table", "changed": None}]}
    assert (await voice_v2.plan(ACCESS, "press submit", stale)).first["target"]["element_id"] == 6  # the retry on the fresh table

    async def ask(bearer, body):
        tried = json.loads(body["messages"][1]["content"])["already tried (don't repeat what failed or changed nothing)"]
        assert "changed nothing" in tried[0]
        steps = [{"kind": "element.set", "element": "e2", "text": "ana@example.com"}]
        return {"tool_calls": [{"function": {"name": "plan", "arguments": json.dumps({"actions": steps})}}]}

    monkeypatch.setattr(voice_operator, "_ask", ask)
    done = await voice_v2.plan(ACCESS, "press submit as ana@example.com", failed, bearer="t")
    assert done.by == "reasoner" and done.first["kind"] == "element.set"


async def test_a_form_fills_from_named_inputs_then_submits_in_order(no_model):
    done = await voice_v2.plan(ACCESS, "fill in the form with my details and submit it", {**FORM, "inputs": ["name", "email", "company"]})
    kinds = [(a["kind"], (a.get("args") or {}).get("input"), a["target"]["element_id"]) for a in done.actions]
    assert kinds == [("element.set", "name", 1), ("element.set", "email", 2), ("element.set", "company", 3), ("element.press", None, 6)]
    assert [a.get("after") for a in done.actions] == [None, ["a1"], ["a2"], ["a3"]]
    assert all(_valid(a) and a["lane"] == "fg" for a in done.actions)


async def test_read_here_then_go_to_the_form(no_model):
    case = _case("planner.jsonl", "p2_terminal_to_form")
    done = await voice_v2.plan(ACCESS, case["say"], case["given"])
    assert [a["kind"] for a in done.actions] == ["read.window", "app.front"]


async def test_a_demonstration_repeats_on_the_rest_skipping_the_done(no_model):
    case = _case("teach.jsonl", "t4_note")
    done = await voice_v2.plan(ACCESS, case["say"], case["given"])
    assert [(a["kind"], a["args"]["text"], a["target"]["element_id"]) for a in done.actions] == [
        ("element.set", "reviewed", 4), ("element.set", "reviewed", 6), ("element.set", "reviewed", 8)]


async def test_a_question_after_actions_waits_for_the_next_plan(no_model):
    out = voice_v2._planned([voice_v2._act("tab.new"), voice_v2.ask("Where to?")], voice_v2.Decision(), 0.0)
    assert [a["kind"] for a in out.actions] == ["tab.new"]
    alone = voice_v2._planned([voice_v2.ask("Where to?")], voice_v2.Decision(), 0.0)
    assert alone.as_response()["ask"]["args"]["question"] == "Where to?" and "actions" not in alone.as_response()


# ── queue, route, recall, anchors, form, method ──────────────────────────

@pytest.mark.parametrize("say,op", [
    ("stop stop stop", "kill"), ("never mind the rest", "clear"), ("and then submit it", "append"),
    ("actually use my work email", "replace"), ("go to the terminal first", "interrupt"), ("what are you doing?", "none"),
])
async def test_the_queue_op_from_lead_words(no_model, say, op):
    assert (await voice_v2.queue_op(ACCESS, say, {"goal": "fill the form"})).op == op


@pytest.mark.parametrize("words,task,route", [
    ("see this chart", None, "teach"), ("this one is the revenue char", None, "teach"),
    ("actually use my work em", {"objective": "fill"}, "amend"), ("how far along are", {"objective": "fill"}, "question"),
    ("go to slack and tell jordan I'm", None, "goal"), ("停下", {"objective": "fill"}, "stop"),
])
async def test_routing_from_first_words(no_model, words, task, route):
    assert (await voice_v2.route(ACCESS, words, task=task)).route == route


async def test_recall_keeps_the_top_and_those_close_and_none_is_nothing(monkeypatch):
    answers = {}

    async def forward(target, payload, *, timeout_seconds):
        assert set(payload["questions"]["pick"]["criteria"]) == {"m1", "m2", "m3", "none"}
        return {"answers": {"pick": {"choice": max(answers, key=answers.get), "probabilities": answers}}}

    monkeypatch.setattr(jev_route, "forward_decision", forward)
    items = [{"id": "h1", "text": "Typed the email", "ago_s": 60}, {"id": "h2", "text": "Opened Slack", "ago_s": 600},
             {"id": "h3", "text": "Opened the docs tab", "ago_s": 6000}]
    answers.update(m1=0.05, m2=0.6, m3=0.3, none=0.05)
    assert (await voice_v2.retrieve(ACCESS, "what did you open?", items)).picked == ["h2", "h3"]
    answers.update(m1=0.02, m2=0.03, m3=0.05, none=0.9)
    assert (await voice_v2.retrieve(ACCESS, "open the weather app", items)).picked == []


@pytest.mark.parametrize("case_id", ["t2_revenue", "t2_that_table", "t2_first_chart", "t2_that_chart_recent", "t2_unknown",
                                     "t2_signups_yesterday", "t2_terminal_thing"])
def test_anchors_by_name_kind_order_and_place(case_id):
    case = _case("teach.jsonl", case_id)
    assert voice_v2.pick_anchor(case["say"], case["given"]["anchors"]) == case["expect"]["anchor"]


@pytest.mark.parametrize("answer,form", [
    ({"kind": "text", "words": 12}, "spoken"), ({"kind": "table"}, "feed_card"), ({"kind": "text", "words": 90}, "feed_card"),
    ({"kind": "chart"}, "widget"), ({"kind": "text", "interactive": True}, "widget"),
])
def test_output_form(answer, form):
    assert voice_v2.output_form(answer).form == form


def test_a_purchase_or_an_app_with_no_connector_asks_before_background_work():
    connectors = {"connectors": ["gmail", "slack"]}
    assert voice_v2.method_rule("order the cheapest cable", connectors) == "ask"
    assert voice_v2.method_rule("book a room in the Example Rooms app", connectors) == "ask"
    assert voice_v2.method_rule("post in the slack app", connectors) == ""


# ── every rule answer fits the shared catalog ────────────────────────────

def test_every_rule_answer_on_the_datasets_is_a_catalog_action():
    for row in _rows("resolver.jsonl") + _rows("planner.jsonl"):
        if "say" not in row:
            continue
        done = voice_v2.offline("resolve", row["say"], row["given"])
        for action in done.actions if done else []:
            assert _valid(action), (row["id"], action)


# ── the route ────────────────────────────────────────────────────────────

@pytest.fixture
def route_env(monkeypatch):
    from cowork.api.v1.endpoints import voice as voice_ep
    from cowork.services.mindshub_zdr import ZdrState

    from cowork.services import computer

    state = SimpleNamespace(enabled=True, usable=True, desktop=True, access=tool_router.Access(error="no_model"))
    monkeypatch.setattr(computer, "on_desktop", lambda: state.desktop)

    async def zdr(request, scope):
        return ZdrState.OFF

    async def usable(scope, z):
        return state.usable

    async def access_for(scope, **kwargs):
        return state.access

    monkeypatch.setattr(voice_ep, "_zdr_state", zdr)
    monkeypatch.setattr(voice_ep, "_computer_usable", usable)
    monkeypatch.setattr(voice_ep, "get_app_settings", lambda: SimpleNamespace(voice_v2_enabled=state.enabled))
    monkeypatch.setattr(tool_router, "access_for", access_for)
    return state


async def _post(job: str, body: dict) -> httpx.Response:
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.post(f"/api/v1/voice/v2/{job}", headers={"X-MindsHub-Authorization": "Bearer t"}, json=body)


async def test_the_route_is_404_with_the_flag_off(route_env):
    route_env.enabled = False
    assert (await _post("resolve", {"say": "minimize this", "given": FORM})).status_code == 404


async def test_the_v2_routes_are_the_desktops_only(route_env):
    # On by default since ENG-5836, desktop only: cloud and web voice never reach them.
    route_env.desktop = False
    assert (await _post("resolve", {"say": "minimize this", "given": FORM})).status_code == 404
    assert (await _post("confirm", {"action": "send", "heard": ["wait"]})).status_code == 404
    route_env.desktop = True
    got = await _post("confirm", {"action": "send", "question": "Send it?", "yes": "yes", "said": "OK.", "heard": ["wait"]})
    assert got.status_code == 200 and got.json() == {"choice": "stop", "why": "no_model"}
    assert (await _post("confirm", {"action": "send", "heard": []})).json() == {"choice": "proceed"}


async def test_the_route_answers_from_the_rules_with_no_decisions_model(route_env):
    got = await _post("resolve", {"say": "minimize this", "given": FORM})
    assert got.status_code == 200 and got.json()["actions"] == [{"kind": "window.minimize"}]
    got = await _post("resolve", {"say": "do the thing with the stuff", "given": FORM})
    assert got.status_code == 200 and got.json()["error"] == "no_model"
    assert (await _post("form", {"answer": {"kind": "table"}})).json()["form"] == "feed_card"


async def test_the_route_reads_nothing_without_computer_control(route_env):
    route_env.usable = False
    got = await _post("resolve", {"say": "minimize this", "given": FORM})
    assert got.status_code == 403 and got.json()["detail"]["code"] == "computer_unavailable"


async def test_the_route_refuses_an_unknown_job_and_an_oversized_state(route_env):
    assert (await _post("teleport", {"say": "x"})).status_code == 422
    assert (await _post("resolve", {"say": "x", "given": {"blob": "x" * 70_000}})).status_code == 422


# ── what is said, and answers from the store ─────────────────────────────

def test_a_command_that_worked_is_heard_not_said():
    assert voice_v2.speak("Slack is open.", person="open Slack", result="Slack is in front") == ""
    assert voice_v2.speak("Goodbye.", person="thanks", result="") == ""
    assert voice_v2.speak("Okay.", person="ok cool", result="") == ""


def test_a_failure_or_an_answer_is_said_once():
    line = "I couldn't find an app named Frobnicator."
    assert voice_v2.speak(line, person="open Frobnicator", result="app_not_found: Frobnicator") == line
    assert voice_v2.speak(line, person="open Frobnicator", result="app_not_found", recent=[(0, line)], at_ms=5_000) == ""
    assert voice_v2.speak("It shows two plans.", person="what does the page say?", result="") == "It shows two plans."
    assert voice_v2.speak("Bye!", person="that's all, bye", result="") == "Bye!"


async def test_a_store_answer_that_cites_nothing_says_it_doesnt_know(monkeypatch):
    from cowork.services import voice_operator

    answers = []

    async def ask(bearer, body):
        assert body["tool_choice"]["function"]["name"] == "answer"
        record = json.loads(body["messages"][1]["content"])["record"]
        assert record[0].startswith("1. 10:02:11 | utterance")
        return {"tool_calls": [{"function": {"name": "answer", "arguments": json.dumps(answers.pop(0))}}]}

    monkeypatch.setattr(voice_operator, "_ask", ask)
    store = _case("conversation.jsonl", "c3_when")["given"]["store"]
    answers.append({"answer": "You started it at 10:02.", "events": [1, 2]})
    done = await voice_v2.answer_from_store("t", "when did you start the form?", store, model="m")
    assert done.said == "You started it at 10:02." and done.picked == ["1", "2"]
    answers.append({"answer": "Yes, Jordan got the message.", "events": [99]})
    assert (await voice_v2.answer_from_store("t", "did you message Jordan?", store, model="m")).said == voice_v2.DONT_KNOW


async def test_a_citation_is_never_said(monkeypatch):
    from cowork.services import voice_operator

    async def ask(bearer, body):
        args = {"answer": "The company field was disabled. (Event 6)", "events": [6]}
        return {"tool_calls": [{"function": {"name": "answer", "arguments": json.dumps(args)}}]}

    monkeypatch.setattr(voice_operator, "_ask", ask)
    store = _case("conversation.jsonl", "c3_when")["given"]["store"]
    assert (await voice_v2.answer_from_store("t", "why not the company?", store, model="m")).said == "The company field was disabled."


# ── typed words, short chains, cut-off stops, the repeat on the reasoner ─

@pytest.mark.parametrize("say,span", [
    ("put SPRING10 in the coupon box", "SPRING10"), ("write running late, start without me", "running late, start without me"),
    ("Type ls and press enter.", "ls"), ('type "hello there" in the search', "hello there"),
])
def test_the_text_to_type_is_a_piece_of_the_words(say, span):
    spans = voice_v2.text_spans(say)
    assert span in spans and all(s.casefold() in say.casefold() for s in spans)


async def test_typed_words_go_to_the_field_the_words_name_or_the_model_picks_a_span(no_model, monkeypatch):
    done = await voice_v2.resolve(ACCESS, "Type Dana Whitfield in the name field and press enter", FORM)
    assert done.actions == [{"kind": "element.set", "target": {"element_id": 1, "table_id": "t-form"}, "args": {"text": "Dana Whitfield"}},
                            {"kind": "key.press", "args": {"combo": "return"}}]
    seen = SimpleNamespace(tools=[])

    async def route(**kwargs):
        seen.tools = [t["function"]["name"] for t in kwargs["tools"]]
        args = {"target": "cursor", "text": "s1"}
        return tool_router.RouterResult(tool_calls=[{"function": {"name": "type_text", "arguments": json.dumps(args)}}],
                                        model="jev-latest", ms=5, fast_path=False, p=0.9, p_tool=0.9)

    monkeypatch.setattr(tool_router, "route", route)
    done = await voice_v2.resolve(ACCESS, "Type ls and press enter", FORM)
    assert "type_text" in seen.tools
    assert done.actions == [{"kind": "key.type", "args": {"text": "ls"}}, {"kind": "key.press", "args": {"combo": "return"}}]


async def test_a_short_chain_of_fixed_steps_needs_no_model(no_model):
    assert [a["kind"] for a in (await voice_v2.resolve(ACCESS, "select all and copy it", FORM)).actions] == ["key.shortcut", "clip.copy"]
    assert [a["kind"] for a in (await voice_v2.resolve(ACCESS, "paste it and press enter", FORM)).actions] == ["clip.paste", "key.press"]
    done = await voice_v2.resolve(ACCESS, "now paste it into the email field", FORM)
    assert done.actions[0] == {"kind": "element.focus", "target": {"element_id": 2, "table_id": "t-form"}}
    assert [a["kind"] for a in (await voice_v2.resolve(ACCESS, "copy this page's address", FORM)).actions] == ["key.shortcut", "clip.copy"]


@pytest.mark.parametrize("words,stop", [
    ("para, para, pa", True), ("Stopp, hör auf, hö", True), ("止めて、止", True), ("whoa whoa no, st", True),
    ("start", False), ("no, start over", False), ("pa", False), ("stop the music in the kitchen", False),
])
def test_a_stop_cut_off_mid_word_in_any_language(words, stop):
    assert voice_v2.is_stop(words) is stop


async def test_the_rest_after_a_demonstration_the_rule_cant_map_goes_to_the_reasoner(no_model, monkeypatch):
    from cowork.services import voice_operator

    given = {"stage": {"app": "Sheets", "window": "Rota", "table_id": "t", "elements": [
        {"n": 1, "role": "button", "label": "Assign", "path": "Mon"}, {"n": 2, "role": "button", "label": "Assign", "path": "Tue"},
        {"n": 3, "role": "button", "label": "Assign", "path": "Wed"}]},
        "demonstration": {"events": [{"kind": "say", "text": "like this"}, {"kind": "key", "combo": "cmd+k"}]}}

    async def ask(bearer, body):
        assert body["tool_choice"]["function"]["name"] == "plan"
        steps = [{"kind": "element.press", "element": "e2"}, {"kind": "element.press", "element": "e9"},
                 {"kind": "element.set", "element": "e3", "text": "made up"}, {"kind": "element.press", "element": "e3"}]
        return {"tool_calls": [{"function": {"name": "plan", "arguments": json.dumps({"actions": steps})}}]}

    monkeypatch.setattr(voice_operator, "_ask", ask)
    done = await voice_v2.plan(ACCESS, "now do the rest", given, bearer="t")
    assert done.by == "reasoner"
    assert [(a["kind"], a["target"]["element_id"]) for a in done.actions] == [("element.press", 2), ("element.press", 3)]
    assert done.actions[1]["after"] == ["a1"] and all(_valid(a) for a in done.actions)


async def test_a_window_op_can_name_another_window_and_a_pointed_control_takes_any_verb(no_model):
    given = {"stage": {"app": "Notes", "window": "Ideas", "window_id": 1, "table_id": "t",
                       "elements": [{"n": 1, "role": "link", "label": "Release notes"}]},
             "windows": [{"id": 1, "app": "Notes", "title": "Ideas", "desktop": 1},
                         {"id": 7, "app": "Calls", "title": "Weekly sync", "desktop": 1}], "apps": ["Notes", "Calls"],
             "attention": {"pointer": {"element_id": 1, "role": "link", "label": "Release notes"}}}
    assert voice_v2.named("follow this", given) == {"kind": "element.press", "target": {"element_id": 1, "table_id": "t"}}
    assert voice_v2.named("close this", given) is None
    assert voice_v2.to_action("window", {"which": "w7", "op": "minimize"}, given) == {"kind": "window.minimize", "target": {"window_id": 7}}
    assert voice_v2.to_action("window", {"which": "front", "op": "desktop_2"}, given) == \
        {"kind": "desktop.move_window", "target": {"window_id": 1}, "args": {"n": 2}}


def test_the_clients_demonstration_array_and_a_skipped_fill_count():
    given = {"stage": {"app": "Mail", "window": "Inbox", "table_id": "t", "elements": [
        {"n": 1, "role": "checkbox", "label": "Done", "path": "Ana", "value": "on"},
        {"n": 2, "role": "checkbox", "label": "Done", "path": "Bo", "value": "off"}]},
        "demonstration": [{"t": 0, "kind": "click", "element": {"role": "checkbox", "label": "Done", "path": "Ana"}}]}
    assert voice_v2.demonstration_steps(given) == given["demonstration"]
    assert voice_v2.demonstration_steps({"demonstration": None}) == []
    assert voice_v2.repeat_demonstration("do the rest", given) == [
        {"kind": "element.toggle", "target": {"element_id": 2, "table_id": "t"}, "args": {"on": True}}]
    assert "skipped" in voice_v2.DONE_STATUSES


def test_follow_ups_to_a_field_fill_and_a_paste_into_another_window():
    term = {"stage": {"app": "Terminal", "window": "zsh", "table_id": "t", "elements": [{"n": 1, "role": "textarea", "label": "shell"}]},
            "windows": [{"id": 5, "app": "Google Chrome", "title": "Contact form", "desktop": 1}], "apps": ["Terminal", "Google Chrome"]}
    assert voice_v2.chained("now paste it into the email field", term) == [{"kind": "window.focus", "target": {"window_id": 5}}]
    assert voice_v2.chained("paste it in the terminal", term) == [{"kind": "app.front", "args": {"name": "Terminal"}}, {"kind": "clip.paste"}]
    assert voice_v2.route_rule("And Lighthouse for the company.", None) == "command"
    assert voice_v2.route_rule("Now the work email from the terminal.", None) == "goal"
    assert voice_v2.typed_text("And Lighthouse for the company.", FORM)[0]["args"] == {"text": "Lighthouse"}
    assert voice_v2.typed_text("And my email for the company.", FORM) is None


@pytest.mark.parametrize("words,stop", [
    ("ok stop, that's wrong", True), ("no no stop it right there", True), ("para, para ya, no sigas", True),
    ("halt, halt, nicht weitermachen", True), ("停，停，不对", True), ("ちょっと止め", True), ("잠깐만, 그만해, 그", True),
    ("wait", True), ("hold on", True),
    ("don't stop", False), ("non-stop flights to Lisbon", False), ("no pares", False), ("nicht aufhören", False),
    ("non fermarti", False), ("止まらないで", False), ("search for bus stop times", False), ("stop the music", False),
    ("actually stop after the second one", False), ("no wait, the other account", False), ("wait for the page to load", False),
    ("顺便打开附近停车场的地图", False), ("busca vuelos para Lisboa", False),
])
def test_stop_anywhere_in_a_short_clause_never_negated(words, stop):
    assert voice_v2.is_stop(words) is stop


def test_every_stop_row_is_a_stop_and_no_other_row_is():
    rows = [r for name in ("stop.jsonl", "conversation.jsonl", "holdout.jsonl", "blind1.jsonl", "blind2.jsonl")
            for r in _rows(name) if r["suite"] == "C" and r["level"] == 2]
    wrong = [r["id"] for r in rows if voice_v2.is_stop(r["say"]) != (r["expect"]["route"] == "stop")]
    assert wrong == []


async def test_a_goal_with_no_shape_goes_to_the_reasoner_and_each_step_is_checked(picks, monkeypatch):
    from cowork.services import voice_operator

    picks.tool, picks.args = "cannot", {}

    async def ask(bearer, body):
        assert body["tool_choice"]["function"]["name"] == "plan"
        steps = [{"kind": "element.set", "element": "e2", "text": "ana@example.com"},
                 {"kind": "element.set", "element": "e1", "text": "made up"}, {"kind": "element.press", "element": "e6"}]
        return {"tool_calls": [{"function": {"name": "plan", "arguments": json.dumps({"actions": steps})}}]}

    monkeypatch.setattr(voice_operator, "_ask", ask)
    done = await voice_v2.plan(ACCESS, "sign me up as ana@example.com somehow", FORM, bearer="t")
    assert done.by == "reasoner"
    assert done.actions == [{"kind": "element.set", "target": {"element_id": 2, "table_id": "t-form"}, "args": {"text": "ana@example.com"},
                             "id": "a1", "lane": "fg", "source": "planner"}]
    assert (await voice_v2.plan(ACCESS, "sign me up somehow", FORM)).by != "reasoner"  # no credential: no reasoner


def test_a_short_chain_routes_as_a_command_without_the_model():
    assert voice_v2.route_rule("Paste it and press enter.", None) == "command"
    assert voice_v2.route_rule("Select all and copy it.", None) == "command"


# The client's X2 / X4 lines (tests/voice-computer/datasets in cowork), each said with the route model timing out.
X_LINES = [
    "Open a new tab.", "Close this tab.", "Go back.", "Go to my browser.", "Now my terminal.", "Back to the browser.",
    "And the terminal again.", "Copy the work email from the terminal.", "Now paste it into the email field.",
    "Copy this page's address.", "Paste it in the terminal.", "Type Dana Whitfield in the name field.",
    "Now the work email from the terminal.", "And Lighthouse for the company.", "Go to TextEdit and type fixture search.",
    "Select all and copy it.", "New tab.", "Paste it and press enter.", "Go to desktop 2.", "Bring up the terminal.",
    "Type ls and press enter.", "Back to where I was.", "Type Lighthouse in the company field.", "Scroll down.",
    "Check the newsletter box.", "Scroll back up.", "Fill the form from the terminal.", "Stop.",
    "Type the whole attendee list into TextEdit.", "Fill the name, the email and the company from the terminal.",
    "Never mind the rest.", "And then go to my browser.", "Fill the form from the terminal with the personal email.",
    "No, put the work email instead.", "Actually, go to the terminal first.", "What's on my other desktop?",
    "Never mind, go to my browser.",
]
X_GIVEN = {**FORM, "windows": [{"id": 301, "app": "Google Chrome", "title": "Contact form", "desktop": 1},
                               {"id": 302, "app": "Terminal", "title": "zsh", "desktop": 1},
                               {"id": 303, "app": "TextEdit", "title": "Untitled", "desktop": 1},
                               {"id": 304, "app": "Slack", "title": "general", "desktop": 2}],
           "apps": ["Google Chrome", "Terminal", "TextEdit", "Slack"], "current_desktop": 1}


@pytest.fixture
def times_out(monkeypatch):
    async def route(**kwargs):
        return tool_router.RouterResult(tool_calls=[], model="jev-latest", ms=6000, fast_path=True, error="timeout")

    monkeypatch.setattr(tool_router, "route", route)


@pytest.mark.parametrize("say", X_LINES)
async def test_a_route_timeout_never_loses_a_command(times_out, say):
    for task in (None, {"objective": "Fill the form from the terminal.", "status": "running"}):
        routed = await voice_v2.route(ACCESS, say, task=task)
        assert routed.route not in ("small_talk", ""), (say, task)
    if routed.route == "stop" or say.endswith("?"):
        return
    alone = (await voice_v2.route(ACCESS, say)).route
    if alone == "command":
        first = (await voice_v2.resolve(ACCESS, say, X_GIVEN)).first
        assert first and first["kind"] not in ("ask", "cannot"), (say, first)


def test_after_a_timeout_never_mind_clears_then_commands_and_chat_stays_chat():
    task = {"objective": "Fill the form from the terminal.", "status": "running"}
    assert voice_v2.route_fallback("Never mind, go to my browser.", None) == "command"
    assert voice_v2.route_fallback("Never mind, go to my browser.", task) == "amend"
    assert voice_v2.route_fallback("Could you fill the form for me", None) == "goal"
    assert voice_v2.route_fallback("Thanks so much", None) == "small_talk"
    assert voice_v2.route_fallback("Where did the file go", None) == "question"


# ── request groups ───────────────────────────────────────────────────────

GROUPS = {"active": {"id": "q3", "goal": "fill the contact form", "status": "running", "done": 2, "left": 1, "last": "element.set"},
          "backlog": [{"id": "q4", "goal": "summarize the quarterly report", "bg": True, "age_s": 40},
                      {"id": "q5", "goal": "reply to the dentist email", "bg": False, "age_s": 20}],
          "overflow": 2, "epoch": 7}
IDLE = {**GROUPS, "active": None}


@pytest.mark.parametrize("say,want", [
    ("stop", {"decision": "stop"}),
    ("forget the report", {"decision": "drop", "target": "q4"}),
    ("drop the second one", {"decision": "drop", "target": "q5"}),
    ("do the dentist email first", {"decision": "reorder", "target": "q5", "order": ["q5", "q4"]}),
    ("what else did I ask?", {"decision": "status", "what": "overflow"}),
    ("how's it going?", {"decision": "status", "what": "progress"}),
    ("actually use my work email", {"decision": "amend", "target": "q3"}),
    ("and then submit it", {"decision": "related", "target": "q3"}),
])
def test_group_ops_the_words_decide(say, want):
    assert voice_v2.group_rule(say, GROUPS) == want


def test_with_nothing_running_a_request_starts_and_a_prompted_yes_starts_that_group():
    assert voice_v2.group_rule("open the budget sheet", {**IDLE, "backlog": []}) == {"decision": "new"}
    assert voice_v2.group_rule("open the budget sheet", IDLE) is None  # a backlog is waiting: the model decides
    assert voice_v2.group_rule("yes, go ahead", {**IDLE, "prompted": "q4"}) == {"decision": "new", "target": "q4"}
    assert voice_v2.group_rule("not now", {**IDLE, "prompted": "q4"}) == {"decision": "status", "what": "list"}
    assert voice_v2.group_rule("yes", IDLE) != {"decision": "new", "target": "q4"}  # no prompt open: not a confirmation


def test_do_x_and_y_splits_independent_parts_apart_and_related_ones_in_order():
    assert voice_v2.split_request("Reply to Ana and archive the newsletter") == [
        {"goal": "Reply to Ana"}, {"goal": "archive the newsletter"}]
    assert voice_v2.split_request("Download the invoice and then email it to Bo") == [
        {"goal": "Download the invoice"}, {"goal": "email it to Bo", "after": 0}]
    assert voice_v2.split_request("Fill in the form for Ana") == [{"goal": "Fill in the form for Ana"}]
    assert voice_v2.group_rule("Reply to Ana and archive the newsletter", {**IDLE, "backlog": []})["split"][1] == {
        "goal": "archive the newsletter"}


async def test_the_model_chooses_among_the_listed_groups_and_a_timeout_backlogs(picks, times_out):
    d = await voice_v2.route(ACCESS, "book a table for friday", groups=GROUPS)
    assert d.group == {"decision": "independent"} and d.by == "fallback"  # never lost: a separate request


async def test_the_model_picks_the_group_a_request_continues(picks):
    picks.tool, picks.args = "part_of_1", {}
    d = await voice_v2.route(ACCESS, "make the summary short", groups=GROUPS)
    assert d.group == {"decision": "related", "target": "q4"} and d.as_response()["group"]["target"] == "q4"
    names = {t["function"]["name"] for t in picks.seen[-1]["tools"]}
    assert {"part_of_0", "part_of_1", "part_of_2", "drop_1", "first_0", "last_1", "status", "stop_all", "separate",
            "change_active"} <= names


@pytest.mark.parametrize("say,reply", [("Sí, dale.", "yes"), ("Ja, mach das.", "yes"), ("はい、お願いします。", "yes"),
                                       ("Non, rien pour l'instant.", "no"), ("Não, outra coisa.", "no"), ("yes, go ahead", "yes"),
                                       ("Yes, and also book the room", "")])
def test_a_short_yes_or_no_in_any_language(say, reply):
    assert voice_v2._short_reply(voice_v2._norm(say)) == reply


async def test_drop_and_reorder_are_choices_for_the_model(picks):
    picks.tool, picks.args = "drop_1", {}
    assert (await voice_v2.route(ACCESS, "Olvida lo del informe.", groups=GROUPS)).group == {"decision": "drop", "target": "q4"}
    picks.tool = "last_0"
    assert (await voice_v2.route(ACCESS, "Le rapport en dernier.", groups=GROUPS)).group == {
        "decision": "reorder", "target": "q4", "order": ["q5", "q4"]}
    picks.tool = "yes_start"
    assert (await voice_v2.route(ACCESS, "Vale, venga.", groups={**IDLE, "prompted": "q4"})).group == {
        "decision": "new", "target": "q4"}


async def test_without_groups_route_is_as_before(times_out):
    d = await voice_v2.route(ACCESS, "Go to my browser.")
    assert d.route == "command" and not d.group


def test_the_backlog_question_is_said_once_and_never_starts_anything():
    d = voice_v2.next_line(IDLE, "fill the contact form")
    assert d.said == "Next: summarize the quarterly report, or something else?" and not d.actions
    assert voice_v2.next_line(IDLE, "x", [{"id": "s1", "text": d.said, "ago_s": 5}]).said == ""  # said 5 s ago
    assert voice_v2.next_line({**IDLE, "backlog": []}, "x").said == ""
    assert voice_v2.next_line(GROUPS, "x").said == ""  # something still running


async def test_a_replan_revises_only_whats_left(no_model):
    given = {**FORM, "inputs": ["name", "email", "company"], "group": {"id": "q3", "goal": "g", "epoch": 7},
             "attempts": [{"action": {"kind": "element.set", "target": {"element_id": 1, "table_id": "t-form"}, "args": {"input": "name"}},
                           "status": "done"},
                          {"action": {"kind": "element.set", "target": {"element_id": 2, "table_id": "t-form"}, "args": {"input": "email"}},
                           "status": "replan", "reason": "the page reloaded"}]}
    done = await voice_v2.plan(ACCESS, "fill in the form with my details and submit it", given)
    targets = [a["target"]["element_id"] for a in done.actions]
    assert 1 not in targets and targets[0] == 2 and done.actions[0]["id"] == "a1"


@pytest.fixture
def slow_replan(monkeypatch):
    """A replan where nothing left is planned by the rules, the planning model answers after ``gate`` is set,
    and v1's step clicks e6."""
    state = SimpleNamespace(gate=asyncio.Event(), compact=[])

    async def nothing(*args, **kwargs):
        return voice_v2.Decision(by="rule", actions=[voice_v2._act("escalate")])

    async def reasoner(bearer, goal, given, **kwargs):
        state.compact.append(kwargs.get("compact"))
        await state.gate.wait()
        return voice_v2.Decision(by="reasoner", actions=[
            voice_v2._act("element.press", {"element_id": 7, "table_id": "t-form"})])

    async def v1_step(access, goal, given, box, **kwargs):
        return voice_v2._planned([voice_v2._act("element.press", {"element_id": 6, "table_id": "t-form"})],
                                 voice_v2.Decision(by="v1"), kwargs["started"])

    monkeypatch.setattr(voice_v2, "_plan", nothing)
    monkeypatch.setattr(voice_v2, "plan_with_reasoner", reasoner)
    monkeypatch.setattr(voice_v2, "_recover", v1_step)
    monkeypatch.setattr(voice_v2, "REPLAN_BUDGET_S", 0.05)
    monkeypatch.setattr(voice_v2, "_LATE", {})
    return state


def _replanning(epoch: int) -> dict:
    return {**FORM, "group": {"id": "q3", "goal": "g", "epoch": epoch},
            "attempts": [{"action": {"kind": "element.press", "target": {"element_id": 2, "table_id": "t-form"}},
                          "status": "replan", "reason": "the page reloaded"}]}


def _stepped(given: dict, epoch: int, **extra) -> dict:
    step = {"action": {"kind": "element.press", "target": {"element_id": 6, "table_id": "t-form"}}, "status": "done", **extra}
    return {**given, "group": {**given["group"], "epoch": epoch}, "attempts": [*given["attempts"], step]}


async def test_a_replan_over_its_budget_takes_v1s_single_step_and_adopts_the_late_plan(slow_replan):
    given = _replanning(3)
    d = await voice_v2.plan(ACCESS, "finish the signup", given, bearer="k")
    assert [a["target"]["element_id"] for a in d.actions] == [6] and d.error == "replan_over_budget"
    assert slow_replan.compact == [True]  # the small replan prompt
    slow_replan.gate.set()
    await asyncio.sleep(0)
    late = await voice_v2.plan(ACCESS, "finish the signup", _stepped(given, 3), bearer="k")
    assert late.by == "reasoner" and late.actions[0]["target"]["element_id"] == 7


async def test_a_late_replan_is_dropped_when_the_epoch_moved_or_the_step_changed_nothing(slow_replan):
    given = _replanning(3)
    await voice_v2.plan(ACCESS, "finish the signup", given, bearer="k")
    slow_replan.gate.set()
    await asyncio.sleep(0)
    moved = await voice_v2.plan(ACCESS, "finish the signup", _stepped(given, 4), bearer="k")
    assert moved.by != "reasoner" and not voice_v2._LATE
    await voice_v2.plan(ACCESS, "finish the signup", _replanning(5), bearer="k")
    await asyncio.sleep(0)
    missed = await voice_v2.plan(ACCESS, "finish the signup", _stepped(_replanning(5), 5, changed="nothing"), bearer="k")
    assert missed.by != "reasoner"


def test_the_replan_prompt_is_small():
    given = {**_replanning(1), "attempts": [
        *[{"action": {"kind": "element.press", "target": {"element_id": n, "table_id": "t-form"}}, "status": "done"}
          for n in range(10)], *_replanning(1)["attempts"]]}
    full = {"request": "x", "front window": "w", "controls": ["e1"] * 80, "other windows": [], "tabs": ["t"] * 9,
            "connectors": ["c"]}
    small = voice_v2._replan_state("x", given, full)
    assert set(small) == {"request", "done", "what went wrong", "front window", "controls", "other windows"}
    assert len(small["done"]) == 6 and len(small["controls"]) == 40 and "page reloaded" in small["what went wrong"]


@pytest.mark.parametrize("say,goals,after", [
    ("Reply to Ana and archive the newsletter", ["Reply to Ana", "archive the newsletter"], [None]),
    ("Download the invoice and then email it to Bo", ["Download the invoice", "email it to Bo"], [0]),
    ("Abre el correo y luego responde a Marta", ["Abre el correo", "responde a Marta"], [0]),
    ("Abre el informe y envíalo a Paula", ["Abre el informe", "envíalo a Paula"], [0]),
    ("Liga o modo não perturbe e abre o Spotify", ["Liga o modo não perturbe", "abre o Spotify"], [None]),
    ("Öffne die Präsentation und exportiere sie als PDF", ["Öffne die Präsentation", "exportiere sie als PDF"], [0]),
    ("Ouvre le rapport et envoie-le à Paul", ["Ouvre le rapport", "envoie-le à Paul"], [0]),
    ("Apri il file e poi mandalo a Gio", ["Apri il file", "mandalo a Gio"], [0]),
    ("資料を開いて、それからメールを送って", ["資料を開いて", "メールを送って"], [0]),
    ("메일을 열고 그리고 답장을 보내", ["메일을 열고", "답장을 보내"], [None]),
    ("打开文件然后发给小王", ["打开文件", "发给小王"], [0]),
])
def test_requests_split_on_connectors_in_nine_languages(say, goals, after):
    parts = voice_v2.split_request(say)
    assert [p["goal"] for p in parts] == goals and [p.get("after") for p in parts[1:]] == after


@pytest.mark.parametrize("say", ["Buy salt and pepper", "Fill in the form for Ana and Bo", "Busca vuelos y hoteles"])
def test_a_list_inside_one_request_doesnt_split(say):
    assert len(voice_v2.split_request(say)) == 1


async def test_in_a_group_the_step_decider_replans_where_it_would_escalate(picks):
    picks.tool, picks.args = "click", {"target": "c6"}
    failed = {**FORM, "group": {"id": "q3", "goal": "g", "epoch": 1},
              "attempts": [{"action": {"kind": "element.press", "target": {"element_id": 6, "table_id": "t-form"}},
                            "status": "done", "changed": "nothing"}]}
    d = await voice_v2.plan(ACCESS, "press submit", failed)
    assert d.replan == {"reason": "the last step changed nothing"} and "actions" not in d.as_response()
    assert d.as_response()["replan"]["reason"]


async def test_the_route_job_takes_groups_and_next_needs_no_model(route_env):
    got = (await _post("route", {"say": "forget the report", "groups": GROUPS})).json()
    assert got["group"] == {"decision": "drop", "target": "q4"}
    got = (await _post("route", {"say": "book a table for friday", "groups": GROUPS})).json()
    assert got["group"] == {"decision": "independent"} and got["by"] == "fallback"  # no decisions model: backlogged, not lost
    got = (await _post("next", {"groups": IDLE, "answer": {"finished": "fill the contact form"}})).json()
    assert got["said"] == "Next: summarize the quarterly report, or something else?"
    assert "group" not in (await _post("route", {"say": "minimize this"})).json()  # an older client: as before


@pytest.mark.parametrize("say,kind", [
    ("Desktop 2.", "desktop.switch"), ("Switch to the next window.", "window.cycle"), ("Open the Format menu.", "menu.open"),
    ("Scroll to the bottom of the page.", "pointer.scroll"), ("Next desktop.", "desktop.switch"),
])
def test_fixed_phrases_route_as_commands_with_no_model(say, kind):
    two = {**FORM, "windows": [{"id": 1, "app": "Google Chrome", "title": "a", "desktop": 1},
                               {"id": 2, "app": "Terminal", "title": "b", "desktop": 2}], "current_desktop": 1}
    assert voice_v2.route_rule(say, None) == "command"
    action = voice_v2.grammar(say, two)
    assert action["kind"] == kind and _valid(action)
    if say == "Next desktop.":
        assert action["args"] == {"n": 2}


def test_clear_a_field_and_type_sets_it():
    focused = {**FORM, "attention": {"focused": {"element_id": 3, "label": "Company"}}}
    assert voice_v2.route_rule("Clear that field and type Lighthouse.", None) == "command"
    assert voice_v2.typed_text("Clear that field and type Lighthouse.", focused) == [
        {"kind": "element.set", "target": {"element_id": 3, "table_id": "t-form"}, "args": {"text": "Lighthouse"}}]


def test_typing_into_a_named_field_is_a_command_and_this_menu_is_not_a_name():
    assert voice_v2.route_rule("Type Lighthouse in the company field.", None) == "command"
    assert voice_v2.route_rule("Type the report and send it to Bo", None) != "command"
    assert voice_v2.grammar("open this menu", FORM) is None


TEXTEDIT_BUTTONS = {**FORM, "stage": {"app": "TextEdit", "window": "notes.txt", "window_id": 303, "table_id": "t-te", "elements": [
    {"n": 1, "role": "AXButton", "subrole": "AXCloseButton", "label": "close button"},
    {"n": 2, "role": "AXButton", "subrole": "AXMinimizeButton", "label": "minimize button"},
    {"n": 3, "role": "AXButton", "subrole": "AXFullScreenButton", "label": "full screen button"},
    {"n": 4, "role": "AXZoomButton", "label": "zoom"},
    {"n": 5, "role": "textarea", "label": "Document"}]}}


@pytest.mark.parametrize("say,kind", [("maximize the current window", "window.maximize"), ("Minimize this window.", "window.minimize"),
                                      ("make it full screen", "window.fullscreen"), ("maximize the front window", "window.maximize")])
async def test_window_intents_are_window_actions_never_its_title_bar_buttons(picks, say, kind):
    assert voice_v2.route_rule(say, None) == "command"
    assert (await voice_v2.resolve(ACCESS, say, TEXTEDIT_BUTTONS)).first["kind"] == kind
    assert (await voice_v2.plan(ACCESS, say, TEXTEDIT_BUTTONS)).first["kind"] == kind  # routed to plan anyway


def test_title_bar_buttons_never_reach_a_candidate_list():
    kept = voice_v2.without_window_buttons(TEXTEDIT_BUTTONS)["stage"]["elements"]
    assert [e["n"] for e in kept] == [5]
    assert all(t["function"]["name"] for t in voice_v2.build_tools(voice_v2.without_window_buttons(TEXTEDIT_BUTTONS), say="x"))
    dialog = {**FORM, "stage": {**FORM["stage"], "elements": [{"n": 1, "role": "button", "label": "Close"}]}}
    assert voice_v2.without_window_buttons(dialog) is dialog  # a dialog's own Close button stays


async def test_the_planner_model_never_sees_or_picks_a_title_bar_button(picks):
    picks.tool, picks.args = "click", {"target": "c3"}
    stuck = {**TEXTEDIT_BUTTONS, "attempts": [{"action": {"kind": "key.type", "args": {"text": "x"}}, "status": "failed"}]}
    d = await voice_v2.plan(ACCESS, "make the document bigger", stuck)
    assert not any((a.get("target") or {}).get("element_id") in (1, 2, 3, 4) for a in d.actions)
    seen = json.dumps([{k: v for k, v in kw.items() if k in ("tools", "state")} for kw in picks.seen], default=str)
    assert "zoom" not in seen and "full screen button" not in seen and "AXCloseButton" not in seen


async def test_a_full_backlog_stays_within_the_routers_tool_limit(picks):
    full = {**GROUPS, "backlog": [{"id": f"q{i}", "goal": f"task number {i}", "bg": False, "age_s": 10 * i} for i in range(5)]}
    picks.tool = "drop_3"
    d = await voice_v2.route(ACCESS, "lass das sein", groups=full)
    assert len(picks.seen[-1]["tools"]) <= tool_router.MAX_TOOLS and d.group == {"decision": "drop", "target": "q2"}


async def test_a_window_id_the_server_cant_read_is_not_a_crash(picks):
    picks.tool, picks.args = "focus_window", {"window": "ww72"}
    odd = {**FORM, "windows": [{"id": "w72", "app": "Docs", "title": "Plan", "desktop": 1}]}
    assert (await voice_v2.resolve(ACCESS, "switch to the plan window", odd)).first["kind"] == "window.focus"


# ── one turn, one decisions call ─────────────────────────────────────────

@pytest.fixture
def jev(monkeypatch):
    """The decisions service: answers each question by name from ``jev.answers`` (else its first choice), and
    records each call's question names."""
    state = SimpleNamespace(answers={}, calls=[])

    async def forward(target, payload, *, timeout_seconds):
        state.calls.append(sorted(payload["questions"]))
        got = {}
        for q, body in payload["questions"].items():
            if q in state.answers:
                got[q] = state.answers[q]
            elif body["type"] == "choice":
                got[q] = {"type": "choice", "choice": "none" if "none" in body["criteria"] else next(iter(body["criteria"])),
                          "probabilities": {"none": 0.9}}
            elif body["type"] == "noul":
                got[q] = {"type": "noul", "noul": 0.9}
        return {"answers": got, "model": "jev-latest"}

    monkeypatch.setattr(jev_route, "forward_decision", forward)
    return state


def _choice(value: str, p: float = 0.95) -> dict:
    return {"type": "choice", "choice": value, "probabilities": {value: p}}


async def test_a_fixed_phrase_is_a_turn_with_no_call(jev):
    d = await voice_v2.decide_turn(ACCESS, "minimize this", FORM)
    assert d.route == "command" and d.actions[0]["kind"] == "window.minimize" and jev.calls == [] and d.calls == 0
    assert d.as_response()["slow"] is False


async def test_route_and_the_single_action_are_one_call(jev):
    jev.answers = {"intent____tool": _choice("command"), "action____tool": _choice("press"),
                   "action__press__target": _choice("e6")}
    d = await voice_v2.decide_turn(ACCESS, "I'm done, send it off", FORM)
    assert len(jev.calls) == 1 and d.calls == 1
    # The tier rides in the same call (draft.12) when the words don't settle it; a command acts.
    assert {q.split("__")[0] for q in jev.calls[0]} == {"intent", "action", "one_step", "tier"}
    assert d.route == "command" and d.actions[0]["kind"] == "element.press" and d.actions[0]["target"]["element_id"] == 6
    assert d.tier == "act"


async def test_a_question_ignores_the_action_and_with_groups_the_group_op_decides(jev):
    jev.answers = {"intent____tool": _choice("question"), "action____tool": _choice("press"),
                   "action__press__target": _choice("e6"), "group____tool": _choice("status")}
    d = await voice_v2.decide_turn(ACCESS, "does this need my passport number", FORM)
    assert len(jev.calls) == 1 and d.route == "question" and not d.actions and not d.group
    d = await voice_v2.decide_turn(ACCESS, "does this need my passport number", FORM, groups=GROUPS)
    assert d.route == "question" and d.group["decision"] == "status" and not d.actions


async def test_in_a_group_stop_working_on_one_is_a_drop_not_stop_all(jev):
    d = await voice_v2.decide_turn(ACCESS, "stop working on the contact form", FORM, groups=GROUPS)
    assert d.group.get("decision") != "stop" or voice_v2.group_rule("stop working on the contact form", GROUPS) == d.group
    assert (await voice_v2.decide_turn(ACCESS, "stop", FORM, groups=GROUPS)).group == {"decision": "stop"}


async def test_a_new_request_in_a_group_turn_and_its_heads_up(jev):
    jev.answers = {"intent____tool": _choice("goal"), "group____tool": _choice("separate"),
                   "one_step": {"type": "noul", "noul": 0.1}}
    d = await voice_v2.decide_turn(ACCESS, "find me a flight to Lisbon on the twelfth", FORM, groups=GROUPS)
    assert len(jev.calls) == 1 and d.route == "goal" and d.group["decision"] == "independent"
    assert d.slow is True and d.expected_ms == voice_v2.EXPECTED_MS["reasoner"]


async def test_a_turn_with_no_answer_in_time_still_never_loses_the_command(monkeypatch):
    async def down(target, payload, *, timeout_seconds):
        raise jev_route.DecisionFailed("timeout")

    monkeypatch.setattr(jev_route, "forward_decision", down)
    d = await voice_v2.decide_turn(ACCESS, "go to my browser", FORM, groups=GROUPS)
    assert d.route in ("command", "amend", "goal") and d.group


async def test_the_plans_kind_and_target_are_one_call(jev):
    jev.answers = {"kind____tool": _choice("press"), "target_press____tool": _choice("press"),
                   "target_press__press__target": _choice("e6")}
    d = await voice_v2.step_by_kind(ACCESS, "submit the signup", FORM)
    assert len(jev.calls) == 1 and d.calls == 1 and d.actions[0]["target"]["element_id"] == 6


async def test_a_plan_that_consults_is_slow(no_model):
    looped = {**FORM, "attempts": [{"action": {"kind": "element.press", "target": {"element_id": 6, "table_id": "t-form"}},
                                    "status": "failed"}] * 2}
    d = await voice_v2.plan(ACCESS, "press submit", looped)
    assert d.first["kind"] == "escalate" and d.slow is True and d.as_response()["expected_ms"] > 0


async def test_the_turn_job_with_no_decisions_model(route_env):
    got = (await _post("turn", {"say": "minimize this", "given": FORM})).json()
    assert got["route"] == "command" and got["actions"][0]["kind"] == "window.minimize" and got["slow"] is False
    got = (await _post("turn", {"say": "book a table for friday", "groups": GROUPS})).json()
    assert got["group"] == {"decision": "independent"} and "expected_ms" in got


TURN_FIXTURES = Path(__file__).resolve().parents[1] / "evals/voice_agent/datasets/v2/fixtures/turn_replies.json"


async def test_turn_and_plan_replies_match_the_shared_fixtures_byte_for_byte(monkeypatch):
    """The client tests against the same file: each reply, recomputed from its request and decisions answers (ms 0),
    gives the file back byte for byte, and fits the catalog's turn_reply / plan_reply."""
    cases = json.loads(TURN_FIXTURES.read_text())
    for case in cases:
        async def forward(target, payload, *, timeout_seconds, case=case):
            return {"model": "jev-latest", "answers": {
                q: (case.get("decisions") or {}).get(q) or (
                    {"type": "noul", "noul": 0.9} if body["type"] == "noul" else
                    _choice("none" if "none" in body["criteria"] else next(iter(body["criteria"]))))
                for q, body in payload["questions"].items()}}

        monkeypatch.setattr(jev_route, "forward_decision", forward)
        req = case["request"]
        d = await (voice_v2.decide_turn(ACCESS, req["say"], req["given"], groups=req.get("groups")) if case["job"] == "turn"
                   else voice_v2.plan(ACCESS, req["say"], req["given"]))
        d.ms = 0
        case["reply"] = d.as_response()
        reply_def = "turn_reply" if case["job"] == "turn" else "plan_reply"
        assert jsonschema.Draft202012Validator({**SCHEMA, "$ref": f"#/$defs/{reply_def}"}).is_valid(case["reply"]), case["name"]
    assert json.dumps(cases, indent=1, ensure_ascii=False) + "\n" == TURN_FIXTURES.read_text()


async def test_route_and_method_answers_carry_the_heads_up(route_env):
    got = (await _post("route", {"say": "minimize this"})).json()
    assert got["slow"] is False and got["expected_ms"] == 0 and "slow_kind" not in got
    got = (await _post("method", {"say": "email Bo the agenda", "given": {"connectors": ["gmail"]}})).json()
    if got.get("method") in ("connector", "own_window"):
        assert got["slow"] is True and got["slow_kind"] == "anton"
    assert "expected_ms" in got


@pytest.fixture
def multi_step(monkeypatch):
    """A goal no single step answers (the decisions model's generic ask), with the kind-then-target step at
    ``state.p``, the planning model answering after ``state.wait`` seconds, and v1's step pressing e3."""
    state = SimpleNamespace(p=0.95, wait=0.0, asked=[])

    async def vague(access, part, given, **kwargs):
        return voice_v2.Decision(by="model", actions=[voice_v2.ask(voice_v2.GENERIC_ASKS[0])])

    async def stepped(access, goal, given, **kwargs):
        state.asked.append("step")
        return voice_v2.Decision(by="model", p=state.p, actions=[voice_v2._act("element.press", {"element_id": 1, "table_id": "t-form"})])

    async def reasoner(bearer, goal, given, **kwargs):
        state.asked.append("reasoner")
        await asyncio.sleep(state.wait)
        return voice_v2.Decision(by="reasoner", actions=[voice_v2._act("element.press", {"element_id": 2, "table_id": "t-form"})])

    async def v1_step(access, goal, given, box, **kwargs):
        return voice_v2._planned([voice_v2._act("element.press", {"element_id": 3, "table_id": "t-form"})],
                                 voice_v2.Decision(by="model"), kwargs["started"])

    monkeypatch.setattr(voice_v2, "resolve", vague)
    monkeypatch.setattr(voice_v2, "step_by_kind", stepped)
    monkeypatch.setattr(voice_v2, "plan_with_reasoner", reasoner)
    monkeypatch.setattr(voice_v2, "_recover", v1_step)
    return state


async def test_a_multi_step_goal_goes_to_the_planning_model(multi_step):
    d = await voice_v2.plan(ACCESS, "sort out the quarterly vendor renewals", FORM, bearer="k")
    assert d.by == "reasoner" and multi_step.asked == ["reasoner"] and d.slow is True and d.slow_kind == "plan"


async def test_a_known_flow_with_a_sure_kind_and_target_skips_the_planning_model(multi_step):
    d = await voice_v2.plan(ACCESS, "reply to the newest note about invoices", FORM, bearer="k")
    assert d.first["target"]["element_id"] == 1 and multi_step.asked == ["step"]
    multi_step.p, multi_step.asked[:] = 0.6, []  # unsure: the planning model plans it
    d = await voice_v2.plan(ACCESS, "reply to the newest note about invoices", FORM, bearer="k")
    assert d.by == "reasoner" and multi_step.asked == ["step", "reasoner"]


async def test_a_plan_past_its_budget_takes_v1s_single_step(multi_step, monkeypatch):
    monkeypatch.setattr(voice_v2, "REPLAN_BUDGET_S", 0.05)
    multi_step.wait = 1.0
    d = await voice_v2.plan(ACCESS, "sort out the quarterly vendor renewals", FORM, bearer="k")
    assert [a["target"]["element_id"] for a in d.actions] == [3] and d.error == "plan_over_budget"


async def test_by_default_a_plan_turn_takes_v1s_step_under_the_two_guards(monkeypatch):
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    seen = []

    async def v1_step(access, goal, given, box, **kwargs):
        seen.append(box)
        return voice_v2._planned([voice_v2._act("element.press", {"element_id": 6, "table_id": "t-form"})],
                                 voice_v2.Decision(by="model"), kwargs["started"])

    monkeypatch.setattr(voice_v2, "_recover", v1_step)
    d = await voice_v2.plan(ACCESS, "sign me up with my details", FORM)
    assert d.first["target"]["element_id"] == 6 and seen == [None]
    replan = {**FORM, "group": {"id": "q3", "goal": "g", "epoch": 1},
              "attempts": [{"action": {"kind": "element.press", "target": {"element_id": 2, "table_id": "t-form"}},
                            "status": "replan", "reason": "the page reloaded"}]}
    await voice_v2.plan(ACCESS, "sign me up with my details", replan)
    assert len(seen) == 1  # a replan is still v2's revision of what's left


# ── the owner's smoke test (staging, plan path v1): no 500, no refused state, composed text, reads ──

TERMINAL = {"stage": {"app": "Terminal", "window": "zsh", "window_id": 7, "table_id": "t-term",
                      "elements": [{"n": 1, "role": "text area", "label": "shell", "value": "ready\n" * 900}]},
            "windows": [{"id": 7, "app": "Terminal", "title": "zsh"}], "apps": ["Terminal", "Notes"]}


@pytest.fixture
def composer(monkeypatch):
    """The person's operator model as the compose call asks it: writes ``composer.text`` (None fails)."""
    from cowork.services import voice_operator

    state = SimpleNamespace(text="Have you started the post-merge work yet?", seen=[])

    async def ask(bearer, body):
        state.seen.append(body)
        if state.text is None:
            raise RuntimeError("down")
        return {"tool_calls": [{"function": {"name": "write_text", "arguments": json.dumps({"text": state.text})}}]}

    monkeypatch.setattr(voice_operator, "_ask", ask)
    return state


def test_a_state_the_client_sent_wrong_is_cleaned_never_refused():
    raw = {**TERMINAL, "stage": {**TERMINAL["stage"], "elements": [
        {"n": 1, "role": "text area", "label": None, "value": 12}, {"n": "2", "role": "button", "label": "x"},
        *({"n": i, "role": "button", "label": f"B{i}", "path": "p" * 900} for i in range(3, 500))]},
        "attempts": [{"action": {"kind": "read.window"}, "status": "done"}] * 20 + ["junk"],
        "demonstration": [{"kind": "click"}], "apps": ["Terminal", 5, "x" * 500]}
    given, dropped = voice_v2.clean_given(raw)
    els = given["stage"]["elements"]
    assert els[0] == {"n": 1, "role": "text area", "label": "", "value": "12"} and len(els) == voice_v2.MAX_STAGE_ELEMENTS
    assert all(len(e["path"]) <= voice_tools.MAX_CANDIDATE_FIELD_CHARS for e in els if "path" in e)
    assert len(given["attempts"]) == voice_v2.MAX_GIVEN_ATTEMPTS and given["demonstration"] is None
    assert given["apps"] == ["Terminal"] and {"attempts", "apps", "demonstration", "stage.elements[].n"} <= set(dropped)


def test_the_v1_step_state_stays_within_the_steps_bounds():
    given = voice_v2.clean_given({**TERMINAL, "stage": {**TERMINAL["stage"], "elements": [
        {"n": i, "role": "button", "label": "Archive" if i == 77 else f"Button {i}"} for i in range(1, 120)]},
        "attempts": [{"action": {"kind": "read.window"}, "status": "done"}] * 12})[0]
    state = voice_v2.v1_step_state("archive this note", given)
    voice_tools.tools_for(voice_tools.VOICE_STEP, state)  # raises on a state past the bounds
    assert len(state["controls"]) == voice_tools.MAX_CONTROLS and any(c.startswith("c77:") for c in state["controls"])
    assert len(state["last_steps"]) == voice_tools.MAX_STEP_LINES and state["last_steps"][-1].startswith("12.")


async def test_a_step_state_the_step_cant_take_hands_over_never_a_500(monkeypatch):
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")

    async def broken(*a, **k):
        raise tool_router.ToolSchemaError("state.controls is a list of at most 25 strings")

    monkeypatch.setattr(voice_v2, "ask_v1_step", broken)
    d = await voice_v2.plan(ACCESS, "type hello in terminal", TERMINAL)
    assert d.as_response()["escalate"]["reason"].startswith("bad_state") or d.first["kind"] == "escalate"
    assert d.error.startswith("bad_state")


async def test_any_v2_job_failure_is_a_well_formed_fallback_not_a_500_or_400(route_env, monkeypatch):
    route_env.access = ACCESS

    async def boom(*a, **k):
        raise TypeError("unexpected")

    async def bad(*a, **k):
        raise tool_router.ToolSchemaError("at most 24 tools")

    monkeypatch.setattr(voice_v2, "plan", boom)
    got = await _post("plan", {"say": "type hello", "given": TERMINAL})
    assert got.status_code == 200 and got.json()["escalate"]["reason"] == "server_error" and got.json()["by"] == "fallback"
    monkeypatch.setattr(voice_v2, "decide_turn", bad)
    got = await _post("turn", {"say": "type hello", "given": TERMINAL})
    assert got.status_code == 200 and got.json()["error"].startswith("bad_state") and "escalate" in got.json()


async def test_a_big_window_is_trimmed_to_fit_not_refused(route_env):
    big = {**TERMINAL, "stage": {**TERMINAL["stage"], "elements": [
        {"n": i, "role": "row", "label": f"Note {i} " + "x" * 190, "value": "v" * 200} for i in range(1, 401)]}}
    got = await _post("resolve", {"say": "minimize this", "given": big, "items": [{"kind": "said"}] * 90})
    assert got.status_code == 200 and got.json()["actions"] == [{"kind": "window.minimize"}]


@pytest.mark.parametrize("say", [
    "In Terminal, type a message to Claude asking whether it started the post-merge work and send it",
    "Can you just type in there and ask Claude: are you starting the work after merging to staging",
    "type in there and ask Quad. A-Are you starting with the work that we have post merging to stage",
    "open Notes and write a note about this incident that I can copy",
    "write an incident note in Notes I can copy",
    "reply to this email saying I'll be late",
])
def test_text_written_for_the_person_is_composed_never_cut_from_their_words(say):
    assert voice_v2.composes(say) and voice_v2.text_spans(say) == []


@pytest.mark.parametrize("say", ["type hello world", 'type "make test" in the terminal', "type Dana Whitfield in the name field",
                                 "search for flights to Lisbon", "press enter"])
def test_dictated_words_stay_spans(say):
    assert not voice_v2.composes(say)


async def test_typing_a_composed_message_at_a_terminal_prompt_types_it_and_sends_it(monkeypatch, picks, composer):
    """09:48:45 and 09:49:22: a Terminal with no field to set planned to 0 actions. v1's step places the text (the
    keyboard, no target); the person's LLM writes it, started beside the decision."""
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    picks.tool, picks.args = voice_tools.TYPE, {"input": voice_v2.COMPOSED_INPUT}
    say = "In Terminal, type a message to Claude asking whether it started the post-merge work and send it"
    d = await voice_v2.plan(ACCESS, say, {**TERMINAL, "stage": {**TERMINAL["stage"], "elements": []}}, bearer="b")
    assert [a["kind"] for a in d.actions] == ["key.type", "key.press"]
    assert d.actions[0]["args"] == {"text": composer.text} and d.actions[1]["args"] == {"combo": "return"}
    offered = next(t for t in picks.seen[0]["tools"] if t["function"]["name"] == voice_tools.TYPE)
    assert offered["function"]["parameters"]["properties"]["input"]["enum"] == [voice_v2.COMPOSED_INPUT]
    sent = json.loads(composer.seen[0]["messages"][1]["content"])
    assert sent["request"] == say and "Terminal" in sent["screen"]


async def test_composed_text_that_couldnt_be_written_is_asked_for_never_made_up(monkeypatch, picks, composer):
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    picks.tool, picks.args, composer.text = voice_tools.TYPE, {"input": voice_v2.COMPOSED_INPUT}, None
    d = await voice_v2.plan(ACCESS, "write an incident note in Notes I can copy", TERMINAL, bearer="b")
    assert d.first == {**d.first, "kind": "ask"} and d.error.startswith("compose")


async def test_a_reply_saying_something_is_composed_and_placed_in_the_field(picks, composer):
    given = {"stage": {"app": "Mail", "window": "Re: Friday", "window_id": 3, "table_id": "t-mail", "elements": [
        {"n": 1, "role": "button", "label": "Send"}, {"n": 2, "role": "text area", "label": "Message body"}]}}
    picks.tool, picks.args, composer.text = "type_text", {"target": "e2", "text": voice_v2.COMPOSED_CHOICE}, "I'll be late."
    d = await voice_v2.resolve(ACCESS, "reply to this email saying I'll be late", given, bearer="b")
    assert d.actions == [{"kind": "element.set", "target": {"element_id": 2, "table_id": "t-mail"},
                          "args": {"text": "I'll be late."}}]


async def test_a_composed_text_nobody_types_is_cancelled(picks, composer):
    given = {"stage": {"app": "Mail", "window": "w", "window_id": 3, "table_id": "t", "elements": [
        {"n": 1, "role": "button", "label": "Send"}, {"n": 2, "role": "text area", "label": "Body"}]}}
    picks.tool, picks.args = "press", {"target": "e1"}
    d = await voice_v2.resolve(ACCESS, "reply to this email saying I'll be late", given, bearer="b")
    assert d.first["kind"] == "element.press" and "text" not in d.first.get("args", {})


async def test_a_goal_never_gets_zero_actions_with_nothing_else(monkeypatch, picks):
    """09:47:36: a round answered with no actions, no ask, no escalate; the client took it as done."""
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    picks.tool = ""
    d = await voice_v2.plan(ACCESS, "type hello in terminal", TERMINAL)
    assert d.as_response()["escalate"]["reason"] == "I couldn't find a way to do that here"  # never "no step fits"
    grouped = await voice_v2.plan(ACCESS, "type hello in terminal", {**TERMINAL, "group": {"id": "g1", "epoch": 1}})
    wire = grouped.as_response()
    assert "escalate" in wire and wire["replan"]["reason"] and "actions" not in wire


async def test_done_after_steps_that_worked_is_done(monkeypatch, picks):
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    picks.tool, picks.args = voice_tools.DONE, {}
    ran = {**TERMINAL, "attempts": [{"action": {"kind": "key.type", "args": {"text": "hi"}}, "status": "done"}]}
    assert (await voice_v2.plan(ACCESS, "type hi in terminal", ran)).as_response().get("actions") is None
    assert "escalate" in (await voice_v2.plan(ACCESS, "type hi in terminal", TERMINAL)).as_response()


async def test_the_same_read_again_counts_as_no_change_and_isnt_repeated(monkeypatch, picks):
    """09:49:35-39: the same read ten rounds running."""
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    picks.tool, picks.args = voice_tools.READ, {}
    read = {"action": {"kind": "read.window"}, "status": "done"}
    assert voice_v2.reads_as_no_change({"attempts": [read, read]})["attempts"][1]["changed"] == "nothing"
    d = await voice_v2.plan(ACCESS, "check the terminal", {**TERMINAL, "attempts": [read, read]})
    assert d.first["kind"] != "read.window"


def test_a_slow_compose_says_so_in_the_heads_up():
    assert voice_v2.SLOW_KINDS["compose"] == "compose" and voice_v2.EXPECTED_MS["compose"] > voice_v2.EXPECTED_MS["model"]


async def test_dictated_words_are_typed_as_said_on_the_v1_step_path(monkeypatch, picks):
    """v1's type takes only named inputs: the words the person dictated are one, typed as said (no LLM)."""
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    picks.tool, picks.args = voice_tools.TYPE, {"input": voice_v2.DICTATED_INPUT}
    d = await voice_v2.plan(ACCESS, "type git status and run it", {**TERMINAL, "stage": {**TERMINAL["stage"], "elements": []}})
    assert [(a["kind"], a.get("args")) for a in d.actions] == [("key.type", {"text": "git status"}),
                                                               ("key.press", {"combo": "return"})]
    assert voice_v2.text_spans("In Terminal type make test and press enter")[0] == "make test"
    assert voice_v2.text_spans("type hello world in TextEdit")[0] == "hello world"


def test_clean_given_keeps_named_inputs_in_the_shape_sent():
    """The client sends its named inputs as name -> placeholder: they stay (a regression dropped them to [])."""
    g, dropped = voice_v2.clean_given({"stage": {"app": "Safari", "elements": []},
                                       "inputs": {"work_password": "(held by client)", "bad name": "x"}})
    assert g["inputs"] == {"work_password": "(held by client)"} and dropped == ["inputs"]
    assert voice_v2.clean_given({"inputs": ["a_b"]})[0]["inputs"] == ["a_b"]
    assert voice_v2.v1_step_state("log me in", g)["inputs"] == ["work_password"]


def _stage(app: str, elements: list[dict], **extra) -> dict:
    return {"stage": {"app": app, "window": app, "window_id": 3, "table_id": "t", "elements": elements}, **extra}


NOTES_BODY = {"n": 30, "role": "text area", "label": "Note Body Text View", "value": ""}
MAIL = [{"n": 1, "role": "text field", "label": "To", "value": "dana@example.com"},
        {"n": 2, "role": "text field", "label": "Subject", "value": "Re: plans"},
        {"n": 3, "role": "text area", "label": "Message body", "value": ""}]


@pytest.mark.parametrize(("given", "want"), [
    # (1) the focused typeable element: typed at the cursor
    (_stage("Slack", [{"n": 4, "role": "textfield", "label": "Message #general"}], attention={"focused": {"element_id": 4}}),
     [("key.type", None)]),
    # (2) the one empty body; a mail's To and Subject aren't bodies
    (_stage("Notes", [{"n": 1, "role": "button", "label": "New Note"}, NOTES_BODY]), [("element.set", 30)]),
    (_stage("Mail", MAIL), [("element.set", 3)]),
    # (2) no text area: the one composer field, not the search
    (_stage("Messages", [{"n": 1, "role": "search field", "label": "Search"}, {"n": 2, "role": "textfield", "label": "iMessage"}]),
     [("element.set", 2)]),
    # (3) a note app whose open note has text, or TextEdit with none: a fresh one first (cmd+N, not a toolbar guess)
    (_stage("Notes", [{"n": 1, "role": "button", "label": "New Note"}, {**NOTES_BODY, "value": "Shopping list"}]),
     [("key.press", None)]),
    (_stage("TextEdit", [{"n": 1, "role": "button", "label": "Open"}]), [("key.press", None)]),
])
def test_composed_text_has_one_place_to_go(given, want):
    got = voice_v2.compose_place(given)
    assert [(a["kind"], (a.get("target") or {}).get("element_id")) for a in got] == want
    assert all(a["args"].get("input") == voice_v2.COMPOSED_INPUT for a in got if a["kind"] in ("key.type", "element.set"))


@pytest.mark.parametrize("given", [
    # several bodies: the decision picks
    _stage("Pages", [{"n": 1, "role": "text area", "label": "Body", "value": ""}, {"n": 2, "role": "text area", "label": "Notes"}]),
    # a non-document app whose one body has text (a reply with the quote): the decision picks
    _stage("Mail", [{**MAIL[2], "value": "> on Monday you wrote"}]),
    # the text was already typed
    {**_stage("Notes", [NOTES_BODY]), "attempts": [{"action": {"kind": "element.set", "args": {"text": "x"}}, "status": "done"}]},
])
def test_composed_text_with_no_single_place_is_left_to_the_decision(given):
    assert voice_v2.compose_place(given) is None


async def test_a_draft_in_a_chat_is_placed_by_the_rule_and_never_sent(monkeypatch, picks, composer):
    """Placement needs no decision; typing a draft never presses send outside a terminal, even when told to send."""
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    picks.tool = "none"  # the decision isn't asked
    g = _stage("Slack", [{"n": 4, "role": "textfield", "label": "Message #general", "value": ""}])
    d = await voice_v2.plan(ACCESS, "write a message to the team saying the build is green and send it", g, bearer="b")
    assert [(a["kind"], a.get("args")) for a in d.actions] == [("element.set", {"text": composer.text})]
    assert d.by == "rule" and d.composed_ms >= 0


@pytest.mark.parametrize(("say", "app", "want"), [
    ("create a note", "Notes", {"kind": "key.press", "args": {"combo": "cmd+n"}}),
    ("make a new document", "TextEdit", {"kind": "key.press", "args": {"combo": "cmd+n"}}),
    ("new note", "Notes", {"kind": "key.press", "args": {"combo": "cmd+n"}}),
    ("create a note", "Safari", None),  # not a note app: the model decides
])
def test_a_new_note_is_the_apps_shortcut_not_a_toolbar_guess(say, app, want):
    """The cowork smoke row S7: a new note in Notes is File > New Note or cmd+N."""
    assert voice_v2.grammar(say, _stage(app, [{"n": 1, "role": "button", "label": "Share"}])) == want


async def test_a_new_note_on_the_v1_plan_path_is_its_shortcut(monkeypatch, picks):
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    d = await voice_v2.plan(ACCESS, "please create a new note", _stage("Notes", [{"n": 1, "role": "button", "label": "Share"}]))
    assert [(a["kind"], a["args"]) for a in d.actions] == [("key.press", {"combo": "cmd+n"})] and not picks.seen


@pytest.mark.parametrize(("say", "first"), [
    ("type 'see you at 5'", "see you at 5"),
    ("type ‘on my way’ in the chat", "on my way"),
    ('type "Thanks, received."', "Thanks, received."),
    ("type I'll be there", "I'll be there"),
])
def test_quoted_dictation_is_typed_without_its_quotes(say, first):
    assert voice_v2.text_spans(say)[0] == first


async def test_words_only_typed_when_the_goal_says_type(monkeypatch, picks):
    """A rename's new name isn't dictation: the step isn't offered a type tool for it."""
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    picks.tool = "none"
    await voice_v2.plan(ACCESS, "rename draft-v2.txt to final.txt", _stage("Finder", [{"n": 1, "role": "row", "label": "draft-v2.txt"}]))
    assert voice_tools.TYPE not in {t["function"]["name"] for t in picks.seen[0]["tools"]}


@pytest.mark.parametrize("say", ["open the summary tab", "send the report", "tell me what time it is",
                                 "let me know when it's done", "ask anton to check the build",
                                 "press send then tell me if it worked", "type the message see you at 5"])
def test_commands_and_questions_are_not_composing(say):
    """The independent review: each of these started a paid compose call and hid the words to type."""
    assert not voice_v2.composes(say)


def test_a_terminal_command_stops_before_and_run_it_even_with_a_place_after():
    assert voice_v2.text_spans("type ls -la and run it in terminal")[0] == "ls -la"


def test_a_password_value_never_goes_to_the_compose_model():
    text = voice_v2._screen_text(_stage("Safari", [{"n": 1, "role": "secure text field", "label": "Password", "value": "hunter2"},
                                                   {"n": 2, "role": "textfield", "label": "Note", "value": "hi"}]))
    assert "hunter2" not in text and "hi" in text


async def test_with_nowhere_to_type_the_composed_text_isnt_offered(monkeypatch, picks, composer):
    """"reply to this saying thanks" on a message with only buttons: the step opens the reply (Reply), so the
    written text isn't offered yet (it drew the step away from Reply on the regression rows)."""
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    picks.tool = "none"
    g = _stage("Mail", [{"n": 1, "role": "button", "label": "Reply"}, {"n": 2, "role": "button", "label": "Archive"}])
    await voice_v2.plan(ACCESS, "reply to this saying thanks, got it", g, bearer="b")
    typed = [t for t in picks.seen[0]["tools"] if t["function"]["name"] == voice_tools.TYPE]
    assert not typed or voice_v2.COMPOSED_INPUT not in json.dumps(typed)


@pytest.mark.parametrize("say", ["fill in the signup form with my details", "add a dentist appointment tomorrow",
                                 "put the file in the trash", "write an email to Dana"])
async def test_only_words_to_type_are_dictation(monkeypatch, picks, say):
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    picks.tool = "none"
    await voice_v2.plan(ACCESS, say, _stage("Safari", [{"n": 1, "role": "textfield", "label": "Name"}]))
    assert voice_v2.DICTATED_INPUT not in json.dumps(picks.seen[0]["tools"])


# ── the owner's staging smoke test with v2 on (16:41–17:05) ─────────────

DAILY = "Open the “daily stats” channel in Slack and summarize what happened last week and how it went today."
SWITCHED = [{"action": {"kind": "key.shortcut", "args": {"name": "quick_switcher"}}, "status": "done"},
            {"action": {"kind": "key.type", "args": {"text": "daily stats"}}, "status": "done"},
            {"action": {"kind": "key.press", "args": {"combo": "return"}}, "status": "done"}]


@pytest.mark.parametrize("row", ["sm_slack_channel_from_browser", "sm_slack_channel_150_controls", "sm_slack_place_no_channel_word", "sm_slack_place_heard_words",
                                 "sm_slack_channel_sidebar_row", "sm_pick_team_plan_menu", "sm_click_second_link"])
async def test_smoke_rows_on_the_v1_plan_path_by_rule(monkeypatch, no_model, row):
    """Each was an escalate, a click then a failed pick, or a question on staging; now one rule, no model."""
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    case = _case("smoke.jsonl", row)
    d = await voice_v2.plan(ACCESS, case["say"], voice_v2.clean_given(case["given"])[0])
    from evals.voice_agent.v2_eval import any_match
    assert any_match(d.first, case["expect"]["first_any"], case["given"]["stage"]["app"]), d.actions
    assert all(_valid(a) for a in d.actions)


async def test_a_channel_opened_is_read_then_answered_from_the_read_text_only(monkeypatch, no_model):
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    noise = [{"n": 100 + i, "role": "button", "label": f"b{i}"} for i in range(150)]
    opened = {**_stage("Slack", noise), "attempts": SWITCHED}
    opened["stage"]["window"] = "daily-stats (Channel) - Acme - Slack"
    d = await voice_v2.plan(ACCESS, DAILY, voice_v2.clean_given(opened)[0], bearer="b")
    assert [a["kind"] for a in d.actions] == ["read.window"] and d.slow_kind == "compose"
    seen = {}

    async def judge(bearer, question, texts, images, **kw):
        seen.update(question=question, texts=texts)
        return {"answers": True, "answer": "Signups peaked Friday; today is quiet.", "next": "none"}, 900, ""

    monkeypatch.setattr(voice_v2, "judge_pages", judge)
    read = {**opened, "attempts": SWITCHED + [{"action": {"kind": "read.window"}, "status": "done", "text": "x" * 9000}]}
    d = await voice_v2.plan(ACCESS, DAILY, voice_v2.clean_given(read)[0], bearer="b")
    reply = d.as_response()
    assert reply["said"] == "Signups peaked Friday; today is quiet." and "actions" not in reply and "escalate" not in reply
    assert seen["texts"] == ["x" * voice_v2.MAX_ATTEMPT_TEXT]
    assert jsonschema.Draft202012Validator({**SCHEMA, "$ref": "#/$defs/plan_reply"}).is_valid(
        {k: v for k, v in reply.items() if k not in ("by", "ms", "p", "error")})


async def test_no_answer_is_never_a_made_up_summary(monkeypatch, no_model):
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")

    async def judge(*a, **k):
        return None, 10, "TimeoutError"

    async def v1_step(*a, **k):
        return tool_router.RouterResult(tool_calls=[], model="jev-latest", ms=5, fast_path=True)

    monkeypatch.setattr(voice_v2, "judge_pages", judge)
    monkeypatch.setattr(voice_v2, "ask_v1_step", v1_step)
    read = {**_stage("Slack", []), "attempts": SWITCHED + [{"action": {"kind": "read.window"}, "status": "done", "text": "hi"}]}
    read["stage"]["window"] = "daily-stats - Slack"
    d = await voice_v2.plan(ACCESS, DAILY, voice_v2.clean_given(read)[0], bearer="b")
    assert not d.said


def test_read_text_is_kept_only_on_reads_and_capped():
    g = voice_v2.clean_given({**_stage("Slack", []), "attempts": [
        {"action": {"kind": "element.press", "target": {"element_id": 1}}, "status": "done", "text": "leak"},
        {"action": {"kind": "read.window"}, "status": "done", "text": "y" * 9000}]})[0]
    assert "text" not in g["attempts"][0] and len(g["attempts"][1]["text"]) == voice_v2.MAX_ATTEMPT_TEXT


@pytest.mark.parametrize(("goal", "target"), [
    (DAILY, "the daily stats channel"),
    ("Select Team from the Plan menu", "Team in the Plan menu"),
    ("open the billing settings in chrome", "the billing settings"),
    ("press return", ""),
    ("hit enter", ""),
])
def test_the_help_target_is_the_goals_never_a_key(goal, target):
    assert voice_v2.goal_target(goal) == target


async def test_an_escalate_carries_the_goals_target(monkeypatch, picks):
    """The client asked "I can't get to "return" in Slack": the last step's key. The reply names the goal's target."""
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    picks.tool = "none"
    d = await voice_v2.plan(ACCESS, "find the quarterly report in Slack", _stage("Slack", [{"n": 1, "role": "button", "label": "Home"}]))
    reply = d.as_response()
    assert reply["escalate"]["target"] == "the quarterly report"


@pytest.mark.parametrize(("label", "said"), [
    ("Fixture Docs > Second link: the morning headlines", "Second link: the morning headlines"),
    ("Settings › Billing › Save", "Save"),
    ("a/b testing", "a/b testing"),
    ("  <Save>​ ", "Save"),
])
def test_labels_in_questions_are_spoken_words(label, said):
    assert voice_v2._spoken(label) == said


def test_which_one_names_sections_not_breadcrumbs():
    same = [{"n": 1, "role": "button", "label": "Save", "path": "AXWebArea > Billing > group"},
            {"n": 2, "role": "button", "label": "Save", "path": "AXWebArea > Profile"}]
    assert voice_v2._which("Save", same)["args"]["question"] == "Which Save: Billing or Profile?"
    assert voice_v2._which("Save", [{"path": "group"}, {"path": ""}])["args"]["question"] == "Which Save: the first or the second?"


@pytest.mark.parametrize(("say", "want"), [
    ("click the second link", 3), ("the last link", 4), ("open the first link", 2),
])
def test_a_control_by_its_place(say, want):
    links = _stage("Google Chrome", [{"n": 1, "role": "button", "label": "Menu"}, {"n": 2, "role": "link", "label": "Docs"},
                                     {"n": 3, "role": "link", "label": "Pricing"}, {"n": 4, "role": "link", "label": "Blog"}])
    assert voice_v2.ordinal_control(say, links)["target"]["element_id"] == want


def test_a_place_past_the_end_is_a_question():
    assert voice_v2.ordinal_control("click the fifth link", _stage("Safari", [{"n": 1, "role": "link", "label": "a"}]))["kind"] == "ask"


@pytest.mark.parametrize("text", ["please can you " * 700, " " * 10_000, "a" + " " * 10_000 + "b >", "> " * 5000])
def test_transcript_cleanup_is_linear_on_long_input(text):
    """CodeQL py/redos: the goal and label cleanup run on the person's words and other apps' labels."""
    started = time.perf_counter()
    voice_v2.goal_target(text)
    voice_v2._spoken(text)
    voice_v2._spoken_place(text)
    voice_v2.confirmed_answer({"help": {"question": "Do you mean " + text + " channel?", "answer": "yes " + text}})
    voice_v2.place_name(text)
    voice_v2.tier_rule(text, {}, "goal")
    voice_v2.chat_place(text, {"stage": {"app": "Slack"}})
    assert time.perf_counter() - started < 0.05


# ── the owner's second staging test (17:56): a place without "channel", the gather loop, a follow-up ──

LAST_WEEK = "Go to the daily stats in Slack and summarize what happened last week"


@pytest.mark.parametrize(("goal", "name"), [
    (LAST_WEEK, "daily stats"),
    ("Okay, go to Slack, go to the daily stats, and tell me what happened last week. Give me a summary", "daily stats"),
    ("hop over to the launch in slack", "launch"),
    ("go to Slack and tell me what's new", ""),
    ("open the latest messages in Slack", ""),
])
def test_a_place_in_a_chat_app_needs_no_word_channel(goal, name):
    assert voice_v2.chat_place(goal, _stage("Google Chrome", []))[1] == name


def _judging(monkeypatch, *answers):
    calls = []

    async def judge(bearer, question, texts, images, **kw):
        calls.append({"question": question, "texts": list(texts), "images": list(images), **kw})
        return answers[min(len(calls), len(answers)) - 1], 800, ""

    monkeypatch.setattr(voice_v2, "judge_pages", judge)
    return calls


def _read(text, **extra):
    return {"action": {"kind": "read.window"}, "status": "done", "text": text, **extra}


def _scrolled(direction):
    return {"action": {"kind": "pointer.scroll", "args": {"direction": direction, "amount": 1}}, "status": "done"}


async def test_gather_scrolls_up_for_older_then_reads_then_answers(monkeypatch, no_model):
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    calls = _judging(monkeypatch, {"answers": False, "answer": "Only today shows.", "next": "older"},
                     {"answers": True, "answer": "Last week signups rose 8%.", "next": "none"})
    here = {**_stage("Slack", []), "attempts": SWITCHED + [_read("today: 430 signups")]}
    here["stage"]["window"] = "daily-stats - Slack"
    d = await voice_v2.plan(ACCESS, LAST_WEEK, voice_v2.clean_given(here)[0], bearer="b")
    assert [(a["kind"], a.get("args")) for a in d.actions] == [("pointer.scroll", {"direction": "up", "amount": 1}),
                                                                ("read.window", {})] or \
        [a["kind"] for a in d.actions] == ["pointer.scroll", "read.window"]
    here["attempts"] += [_scrolled("up"), _read("Week of Mon 14 Dec: signups +8%")]
    d = await voice_v2.plan(ACCESS, LAST_WEEK, voice_v2.clean_given(here)[0], bearer="b")
    assert d.said == "Last week signups rose 8%." and not d.actions
    assert calls[-1]["texts"] == ["today: 430 signups", "Week of Mon 14 Dec: signups +8%"] and calls[-1]["scrolled"] == ["up"]


async def test_gather_stops_at_its_pages_and_says_what_it_found(monkeypatch, no_model):
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    _judging(monkeypatch, {"answers": False, "answer": "I looked further back and found nothing from last week.", "next": "older"})
    pages = [_read(f"page {i}") if i % 2 == 0 else _scrolled("up") for i in range(2 * voice_v2.GATHER_PAGES - 1)]
    here = {**_stage("Slack", []), "attempts": SWITCHED + pages}
    here["stage"]["window"] = "daily-stats - Slack"
    d = await voice_v2.plan(ACCESS, LAST_WEEK, voice_v2.clean_given(here)[0], bearer="b")
    assert d.said.startswith("I looked further back") and not d.actions


async def test_gather_takes_a_screenshot_when_the_text_is_thin(monkeypatch, no_model):
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    calls = _judging(monkeypatch, {"answers": False, "answer": "The table isn't in the text.", "next": "look"},
                     {"answers": True, "answer": "The table shows 2,950 signups last week.", "next": "none"})
    here = {**_stage("Slack", []), "attempts": SWITCHED + [_read("daily-stats", cut=True)]}
    here["stage"]["window"] = "daily-stats - Slack"
    d = await voice_v2.plan(ACCESS, LAST_WEEK, voice_v2.clean_given(here)[0], bearer="b")
    assert [(a["kind"], a.get("args")) for a in d.actions] == [("see.screenshot", {"scope": "window"})]
    here["attempts"].append({"action": {"kind": "see.screenshot", "args": {"scope": "window"}}, "status": "done", "image": "AAAA"})
    d = await voice_v2.plan(ACCESS, LAST_WEEK, voice_v2.clean_given(here)[0], bearer="b")
    assert d.said.startswith("The table shows") and calls[-1]["images"] == ["AAAA"]


async def test_a_follow_up_keeps_the_pending_question_and_answers_it_after_its_action(monkeypatch, no_model):
    """ "scroll up a bit, it'll say exactly that": the scroll, a read, then the pending question's answer, not "Done". """
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    calls = _judging(monkeypatch, {"answers": True, "answer": "It says week of Dec 14: a record week.", "next": "none"})
    pending = {"goal": LAST_WEEK, "said": "I can't tell those numbers are for last week."}
    say = "If you scroll up a little bit, it'll say exactly that"
    here = {**_stage("Slack", []), "pending": pending, "attempts": [_scrolled("up")]}
    d = await voice_v2.plan(ACCESS, say, voice_v2.clean_given(here)[0], bearer="b")
    assert [a["kind"] for a in d.actions] == ["read.window"]
    here["attempts"].append(_read("Week of Mon 14 Dec to Sun 20 Dec, complete. Record week."))
    d = await voice_v2.plan(ACCESS, say, voice_v2.clean_given(here)[0], bearer="b")
    assert d.said.startswith("It says week of Dec 14") and calls[0]["question"] == LAST_WEEK
    assert calls[0]["said_before"] == pending["said"]


async def test_another_command_while_a_question_is_pending_isnt_a_follow_up(monkeypatch, picks):
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    _judging(monkeypatch, {"answers": True, "answer": "should not be asked", "next": "none"})
    picks.tool = "none"
    here = {**_stage("Notes", []), "pending": {"goal": LAST_WEEK, "said": ""},
            "attempts": [{"action": {"kind": "app.front", "args": {"name": "Notes"}}, "status": "done"}]}
    d = await voice_v2.plan(ACCESS, "open notes", voice_v2.clean_given(here)[0], bearer="b")
    assert not d.said


def test_gathered_content_is_kept_only_where_it_belongs():
    g = voice_v2.clean_given({**_stage("Slack", []), "pending": {"goal": "x" * 900, "said": 5}, "attempts": [
        {"action": {"kind": "element.press", "target": {"element_id": 1}}, "status": "done", "image": "A", "cut": True},
        {"action": {"kind": "read.window"}, "status": "done", "text": "t", "cut": True},
        {"action": {"kind": "see.screenshot"}, "status": "done", "image": "B" * (voice_v2.MAX_IMAGE_B64 + 1)}]})[0]
    assert g["attempts"][0] == {"action": {"kind": "element.press", "target": {"element_id": 1}}, "status": "done"}
    assert g["attempts"][1]["cut"] is True and "image" not in g["attempts"][2]
    assert len(g["pending"]["goal"]) == voice_v2.MAX_PENDING_GOAL and g["pending"]["said"] == "5"


def test_gathered_pages_and_screenshots_dont_count_against_the_state_size():
    from cowork.api.v1.endpoints.voice import VoiceV2Request

    shots = [{"action": {"kind": "see.screenshot"}, "status": "done", "image": "C" * 300_000} for _ in range(5)]
    reads = [_read("r" * 8000) for _ in range(6)]
    controls = [{"n": i, "role": "button", "label": f"b{i}"} for i in range(100)]
    body = VoiceV2Request(say=LAST_WEEK, given={**_stage("Slack", controls), "attempts": reads + shots})
    assert len(body.given["stage"]["elements"]) == 100
    assert sum("image" in a for a in body.given["attempts"]) == voice_v2.GATHER_IMAGES
    assert "image" in body.given["attempts"][-1] and "image" not in body.given["attempts"][6]


# ── the owner's 18:33 call: one owner per request under v2 (draft.11) ───

PLACE_FIXTURES = Path(__file__).resolve().parents[1] / "evals/voice_agent/datasets/v2/fixtures/place_names.json"
ROWS_1833 = [r["id"] for r in _rows("smoke.jsonl") if "1833" in r.get("tags", [])]


@pytest.mark.parametrize("case", json.loads(PLACE_FIXTURES.read_text())["place_name"], ids=lambda c: c["label"][:30])
def test_place_names_match_the_shared_fixtures(case):
    assert voice_v2.place_name(case["label"]) == case["name"]


@pytest.mark.parametrize("case", json.loads(PLACE_FIXTURES.read_text())["cases"], ids=lambda c: c["spoken"])
def test_the_place_resolver_matches_the_shared_fixtures(case):
    assert voice_v2.resolve_place(case["spoken"], case["labels"]) == (case.get("want", ""), case.get("ask", []))


@pytest.mark.parametrize("row", ROWS_1833)
@pytest.mark.parametrize("path", ["v1", "v2"])
async def test_1833_rows_by_rule_on_both_plan_paths(monkeypatch, no_model, row, path):
    monkeypatch.setattr(voice_v2, "plan_path", lambda: path)
    case = _case("smoke.jsonl", row)
    d = await voice_v2.plan(ACCESS, case["say"], voice_v2.clean_given(case["given"])[0], bearer="b")
    from evals.voice_agent.v2_eval import any_match
    assert any_match(d.first, case["expect"]["first_any"], "Slack"), d.actions
    if d.first and d.first["kind"] == "key.shortcut":
        assert d.first["target"] == {"app": "Slack"}


def test_the_chat_apps_own_name_is_never_the_place():
    assert voice_v2.chat_place("Read the Slack channel and summarize it", _stage("Slack", [])) == ("", "")
    assert voice_v2.chat_place("Open the Slack channel named daily stats", _stage("Slack", []))[1] == "daily stats"


def test_arrival_is_the_resolved_name_in_the_title_never_the_app():
    g = _stage("Slack", [])
    g["stage"]["window"] = "Acme - Slack"
    assert not voice_v2.arrived_at(g, "", "slack") and not voice_v2.arrived_at(g, "acme_daily_stats", "daily dot")
    g["stage"]["window"] = "acme_daily_stats (Channel) - Acme - Slack"
    assert voice_v2.arrived_at(g, "acme_daily_stats", "daily dot")


async def test_nothing_outside_the_clients_capabilities_is_planned(monkeypatch, picks):
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    caps = {"kinds": ["element.press", "read.window"], "keys": []}
    picks.tool, picks.args = voice_tools.PRESS_KEY, {"key": "cmd+k"}
    d = await voice_v2.plan(ACCESS, "find the reports", {**_stage("Slack", [{"n": 1, "role": "button", "label": "Home"}]),
                                                         "capabilities": caps})
    assert d.first["kind"] == "escalate"
    tools = voice_v2.build_tools({**_stage("Slack", []), "capabilities": {"kinds": ["key.shortcut"], "keys": ["find"]}})
    shortcut = next(t for t in tools if t["function"]["name"] == "shortcut")
    assert json.dumps(shortcut).count("quick_switcher") == 0


async def test_a_step_that_failed_is_never_planned_again(monkeypatch, picks):
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    picks.tool, picks.args = voice_tools.CLICK, {"target": "c1"}
    failed = {"action": {"kind": "element.press", "target": {"element_id": 1, "table_id": "t"}}, "status": "failed", "error": "x"}
    other = {"action": {"kind": "read.window"}, "status": "done"}
    d = await voice_v2.plan(ACCESS, "open the reports", {**_stage("Finder", [{"n": 1, "role": "button", "label": "reports"}]),
                                                         "attempts": [failed, other]})
    assert not (d.first and d.first["kind"] == "element.press")


def test_capabilities_language_and_help_are_cleaned():
    g = voice_v2.clean_given({**_stage("Slack", []), "capabilities": {"kinds": ["a"] * 300, "keys": "x"},
                              "language": "de-DE", "help": {"question": "q", "answer": "a" * 400}})[0]
    assert len(g["capabilities"]["kinds"]) == 200 and g["capabilities"]["keys"] == []
    assert g["language"] == "de-DE" and len(g["help"]["answer"]) == voice_v2.MAX_HELP_ANSWER
    assert voice_v2.clean_given({**_stage("Slack", []), "language": "not a tag!"})[0]["language"] == ""


def test_the_help_answer_goes_beside_the_goal_never_into_it():
    g = voice_v2.clean_given({**_stage("Slack", [{"n": 1, "role": "button", "label": "Home"}]),
                              "help": {"question": "Where is it?", "answer": "on the left"}})[0]
    state = voice_v2.v1_step_state("open the reports", g)
    assert state["objective"] == "open the reports" if "objective" in state else True
    assert any("on the left" in line for line in json.dumps(state).split("\\n"))


async def test_questions_are_said_in_the_calls_language(monkeypatch):
    from cowork.services import voice_operator

    async def ask_model(bearer, body):
        line = json.loads(body["messages"][1]["content"])["line"]
        return {"tool_calls": [{"function": {"name": "write_text", "arguments": json.dumps({"text": f"[de] {line}"})}}]}

    monkeypatch.setattr(voice_operator, "_ask", ask_model)
    voice_v2._TRANSLATED.clear()
    d = voice_v2.Decision(actions=[voice_v2.ask("Do you mean a or b?")], by="rule")
    await voice_v2.localize(d, {"language": "de"}, "b")
    assert d.actions[0]["args"]["question"] == "[de] Do you mean a or b?"
    d2 = voice_v2.Decision(actions=[voice_v2.ask("Do you mean a or b?")], by="rule")
    await voice_v2.localize(d2, {"language": "en-US"}, "b")
    assert d2.actions[0]["args"]["question"] == "Do you mean a or b?"


async def test_a_place_not_found_escalates_naming_the_place_alone(monkeypatch, no_model):
    """The client asks "I can't get to <target> in <app>": the target never repeats the app."""
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    case = _case("smoke.jsonl", "sm1833_no_switcher_no_row_escalates")
    reply = (await voice_v2.plan(ACCESS, case["say"], voice_v2.clean_given(case["given"])[0])).as_response()
    assert reply["escalate"]["target"] == "daily stats" and "Slack" in reply["escalate"]["reason"]


# ── the owner's 19:42 call: every chat-app goal or answer naming a place takes the flow; nothing ends unverified ──

ROWS_1942 = [r["id"] for r in _rows("smoke.jsonl") if {"1942", "2048"} & set(r.get("tags", []))]


@pytest.mark.parametrize("row", ROWS_1942)
@pytest.mark.parametrize("path", ["v1", "v2"])
async def test_1942_rows_by_rule_on_both_plan_paths(monkeypatch, no_model, row, path):
    monkeypatch.setattr(voice_v2, "plan_path", lambda: path)
    case = _case("smoke.jsonl", row)
    d = await voice_v2.plan(ACCESS, case["say"], voice_v2.clean_given(case["given"])[0], bearer="b")
    from evals.voice_agent.v2_eval import any_match
    assert any_match(d.first, case["expect"]["first_any"], "Slack"), d.actions
    assert d.actions and not (d.first["kind"] == "escalate" and "no step" in d.first["args"].get("reason", ""))


@pytest.mark.parametrize(("goal", "name"), [
    ("go to the channel that says daily stats", "daily stats"),
    ("Open the Slack channel named Acme Hub Daily Stats. Acme Hub Daily Stats", "acme hub daily stats"),
    ("Daily stats. Acme Hub Daily Stats. Go to that channel", "acme hub daily stats"),
    ("open the channel which says release notes", "release notes"),
])
def test_place_names_up_to_five_words_and_back_references(goal, name):
    assert voice_v2.chat_place(goal, _stage("Slack", []))[1] == name


async def test_a_navigation_goal_never_ends_unverified(monkeypatch, picks):
    """Round 1 with nothing to do after a press: read to check, then one escalate naming the place, never "Done"."""
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")

    async def says_done(*a, **k):  # Jev's "done" after the press, as at 19:43:59
        return tool_router.RouterResult(tool_calls=[{"function": {"name": voice_tools.DONE, "arguments": "{}"}}],
                                        model="jev-latest", ms=5, fast_path=False, p=0.9, chosen=voice_tools.DONE)

    monkeypatch.setattr(voice_v2, "ask_v1_step", says_done)
    pressed = {"action": {"kind": "element.press", "target": {"element_id": 1, "table_id": "t"}}, "status": "done"}
    g = {**_stage("Finder", [{"n": 1, "role": "row", "label": "Reports"}]), "attempts": [pressed]}
    d = await voice_v2.plan(ACCESS, "open the quarterly folder", g)
    assert [a["kind"] for a in d.actions] == ["read.window"]
    g["attempts"].append({"action": {"kind": "read.window"}, "status": "done", "text": "Reports"})
    d = await voice_v2.plan(ACCESS, "open the quarterly folder", g)
    assert d.first["kind"] == "escalate" and d.first["args"]["target"] == "the quarterly folder"
    g["stage"]["window"] = "quarterly folder"
    d = await voice_v2.plan(ACCESS, "open the quarterly folder", g)
    assert not d.actions  # arrived: done


async def test_a_help_answer_that_is_an_instruction_replans_with_it(monkeypatch, picks):
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    picks.tool, picks.args = voice_tools.CLICK, {"target": "c2"}
    g = {**_stage("Finder", [{"n": 1, "role": "row", "label": "Desktop"}, {"n": 2, "role": "row", "label": "Invoices"}]),
         "help": {"question": "Where should I go?", "answer": "open the invoices folder"}}
    await voice_v2.plan(ACCESS, "find last month's invoice", g)
    assert "open the invoices folder" in json.dumps(picks.seen[0]["state"])


def test_internal_reasons_are_plain_sentences():
    assert voice_v2.plain_reason("no step fits") == "I couldn't find a way to do that here"
    assert voice_v2.plain_reason("") == "I couldn't find a way to do that here"
    assert voice_v2.plain_reason("server_error") == "server_error"  # a code the client words itself


# ── tiers (draft.12): Jev decides, the person's LLM thinks and writes, Anton is the full agent ──

TIER_ROWS = [json.loads(line) for line in (V2 / "tier_routing.jsonl").read_text().splitlines() if line.strip()]


def test_the_tier_rows_cover_the_owners_cases():
    wants = [r["want"] for r in TIER_ROWS]
    assert len(TIER_ROWS) >= 20 and {"act", "think", "agent"} <= set(wants)
    says = " | ".join(r["say"].lower() for r in TIER_ROWS)
    assert "inbox" in says and "widget" in says and "plot it" in says and "hubspot" in says


@pytest.mark.parametrize("row", TIER_ROWS, ids=lambda r: r["id"])
def test_the_rules_settle_each_tier_row(row):
    assert voice_v2.tier_rule(row["say"], row["given"], row["route"]) == row["want"]
    assert voice_v2.tier_of(row["say"], row["given"], row["route"], picked="agent" if row["want"] == "think" else "") == row["want"]


async def test_the_tier_rides_in_the_turns_one_call_and_a_screen_question_is_never_the_agents(jev):
    jev.answers = {"intent____tool": _choice("question"), "tier____tool": _choice("agent")}
    d = await voice_v2.decide_turn(ACCESS, "how much is the total", FORM)
    assert len(jev.calls) == 1 and "tier" in {q.split("__")[0] for q in jev.calls[0]}
    assert d.tier == "agent" and d.as_response()["tier"] == "agent"  # nothing on screen named: the model's pick
    d = await voice_v2.decide_turn(ACCESS, "what does this page say", FORM)
    assert d.tier == "think"  # the rules: a question about the screen thinks, whatever the model says
    jev.answers = {"intent____tool": _choice("small_talk")}
    d = await voice_v2.decide_turn(ACCESS, "thanks a lot", FORM)
    assert not d.tier and "tier" not in d.as_response()


def test_offline_turns_carry_the_tier_too():
    assert voice_v2.offline_turn("make a widget of these numbers", FORM).tier == "agent"
    assert voice_v2.offline_turn("scroll down", FORM).tier == "act"


async def test_think_reads_once_then_answers_from_the_screen(monkeypatch):
    seen = {}

    async def judge(bearer, question, texts, images, **k):
        seen.update(question=question, texts=texts, images=images, language=k.get("language"))
        return {"answers": True, "answer": "The total is 40 dollars.", "next": "none"}, 900, ""

    monkeypatch.setattr(voice_v2, "judge_pages", judge)
    g = {"stage": {"app": "Preview", "window": "invoice.pdf", "elements": []}, "language": "en-US"}
    d = await voice_v2.think("what is the total on this invoice", g, bearer="b")
    assert [a["kind"] for a in d.actions] == ["read.window"] and not d.said
    g["attempts"] = [{"action": {"kind": "read.window"}, "status": "done", "text": "Invoice 12  Total $40"}]
    d = await voice_v2.think("what is the total on this invoice", g, bearer="b")
    assert d.said == "The total is 40 dollars." and not d.actions and seen["texts"] == ["Invoice 12  Total $40"]
    assert d.as_response()["said"] == d.said


async def test_think_never_reads_twice_and_a_failure_escalates_plainly(monkeypatch):
    g = {"stage": {"app": "Preview", "window": "invoice.pdf", "elements": []},
         "attempts": [{"action": {"kind": "read.window"}, "status": "done", "text": ""}]}
    d = await voice_v2.think("what is the total on this invoice", g, bearer="b")
    assert d.first["kind"] == "escalate" and d.first["args"]["reason"] == "I couldn't read the screen"

    async def fails(*a, **k):
        return None, 0, "TimeoutError"

    monkeypatch.setattr(voice_v2, "judge_pages", fails)
    g["attempts"][0]["text"] = "Invoice 12  Total $40"
    d = await voice_v2.think("what is the total on this invoice", g, bearer="b")
    assert d.first["kind"] == "escalate" and " " in d.first["args"]["reason"]


async def test_the_think_job_answers_on_the_endpoint(route_env, monkeypatch):
    async def judge(*a, **k):
        return {"answers": True, "answer": "It says the build passed.", "next": "none"}, 700, ""

    monkeypatch.setattr(voice_v2, "judge_pages", judge)
    given = {"stage": {"app": "Terminal", "window": "zsh", "elements": []},
             "attempts": [{"action": {"kind": "read.window"}, "status": "done", "text": "Build passed"}]}
    got = await _post("think", {"say": "what does this say", "given": given})
    assert got.status_code == 200 and got.json()["said"] == "It says the build passed."


def test_act_and_think_take_antons_tools_away_and_the_web_is_unchanged():
    from cowork.services import voice_operator as vo

    caps = ["open_app", "call_contact", "look_at_screen", "operate_computer"]
    names = lambda tools: [t["function"]["name"] for t in tools]  # noqa: E731
    for tier in ("act", "think"):
        assert not set(names(vo.offered_tools(caps, vo.hidden_for(tier)))) & vo.ANTON_TOOLS
    for tier in (None, "", "agent"):
        assert vo.hidden_for(tier) == frozenset()
        assert vo.offered_tools(None, vo.hidden_for(tier)) == vo.offered_tools(None)
    # The web's tools, as staging offers them (checked byte for byte against staging's request body).
    assert names(vo.offered_tools(None)) == [
        "ask_anton", "queue_for_anton", "create_project", "move_task", "open_task", "search_tasks", "open_project",
        "task_steps", "stop_task", "show_browser", "browser_done", "cancel_step", "answer_question", "change_artifact",
        "set_widget_state", "submit_widget", "hang_up"]
    msgs = [vo.OperatorMessage(role="user", content="what's new in my inbox")]
    assert vo.request_body(msgs, "", "UTC", None) == vo.request_body(msgs, "", "UTC", None, hidden=vo.hidden_for("agent"))


def test_the_operate_tier_counts_only_on_the_desktop_with_v2_on(monkeypatch):
    from cowork.api.v1.endpoints import voice as voice_ep
    from cowork.services import computer

    monkeypatch.setattr(computer, "on_desktop", lambda: False)
    assert voice_ep.voice_tier("think") is None  # web voice: unchanged
    monkeypatch.setattr(computer, "on_desktop", lambda: True)
    monkeypatch.setattr(voice_ep, "get_app_settings", lambda: SimpleNamespace(voice_v2_enabled=False))
    assert voice_ep.voice_tier("think") is None
    monkeypatch.setattr(voice_ep, "get_app_settings", lambda: SimpleNamespace(voice_v2_enabled=True))
    assert voice_ep.voice_tier("think") == "think" and voice_ep.voice_tier(None) is None


# ── the owner's 22:01 calls (draft.13): compound requests, tiers enforced in operate, place memory ──

FOLLOWUP_ROWS = [json.loads(line) for line in (V2 / "tier_followups.jsonl").read_text().splitlines() if line.strip()]


def _op_messages(say: str):
    from cowork.services import voice_operator as vo

    return [vo.OperatorMessage(role="user", content=say)]


@pytest.mark.parametrize("row", FOLLOWUP_ROWS, ids=lambda r: r["id"])
def test_the_22_01_followup_rows(row):
    from cowork.services import voice_operator as vo

    if row["kind"] == "split":
        assert [p["tier"] for p in voice_v2.tier_parts(row["say"], {})] == row["want"]
    elif row["kind"] == "operate":
        answer = {"content": "", "tool_calls": [{"id": "c1", "name": row["calls"], "arguments": {}}]}
        [call] = vo.enforce_tiers(answer, _op_messages(row["say"]), row["apps"])["tool_calls"]
        assert call["name"] == row["want"]
        if row["want"] == "operate_computer":
            assert call["id"].startswith("srv-") and row.get("goal_has", "") in call["arguments"]["goal"]
    elif row["kind"] == "handover":
        messages = _op_messages(row["say"])
        [call] = vo.enforce_tiers({"content": "", "tool_calls": [{"id": "c1", "name": "ask_anton", "arguments": {}}]},
                                  messages, row["apps"])["tool_calls"]
        messages += [vo.OperatorMessage(role="assistant", tool_calls=[{"id": call["id"], "function": {
                         "name": call["name"], "arguments": json.dumps(call["arguments"])}}]),
                     vo.OperatorMessage(role="tool", tool_call_id=call["id"], content=row["result"])]
        [handed] = vo.handover(messages, row["apps"])["tool_calls"]
        assert handed["name"] == row["want"] and row["result"] in handed["arguments"]["request"]
        assert vo.HANDOVER_DATA in handed["arguments"]["request"] and "widget" in handed["arguments"]["request"]
        assert vo.handover(messages + [vo.OperatorMessage(role="assistant", tool_calls=[{"id": "srv-1", "function": {
            "name": "ask_anton", "arguments": "{}"}}])], row["apps"]) is None  # once
    elif row["kind"] == "widget_control":
        got = vo.widget_call(row["say"], frozenset([*_WIDGET_CAPS, "widget_set"]), row["apps"])
        assert (got is None) == (row["want"] is None)
        if got is not None:
            call = got["tool_calls"][0]
            assert call["name"] == row["want"]["tool"]
            assert {k: call["arguments"].get(k) for k in row["want"] if k != "tool"} == {
                k: v for k, v in row["want"].items() if k != "tool"}
    elif row["kind"] == "widget":
        got = voice_v2.widget_request(row["say"])
        want = row["want"]
        assert (got is None) == (want is None)
        assert want is None or {k: got.get(k) for k in want} == want
    else:
        items = [{"kind": "utterance", "text": t} for t in row["items"]] + [{"kind": "utterance", "text": row["say"]}]
        assert voice_v2.told_place(items, {}) == row["want"]


async def test_a_told_place_is_pressed_by_rule(monkeypatch, no_model):
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    rows = [{"n": 1, "role": "row", "label": "general"}, {"n": 3, "role": "row", "label": "acme_stats"}]
    given = {"stage": {"app": "Slack", "window": "general - Acme - Slack", "table_id": "t", "elements": rows}}
    items = [{"kind": "utterance", "text": "go to Slack, there is a channel about acme stats, and tell me what's new"},
             {"kind": "goal", "text": "Go to the channel that I told you about"}]
    d = await voice_v2.plan(ACCESS, "Go to the channel that I told you about", given, bearer="b", items=items)
    assert d.first["kind"] == "element.press" and d.first["target"]["element_id"] == 3


async def test_a_compound_turn_is_a_group_computer_part_first(jev):
    jev.answers = {"intent____tool": _choice("goal")}
    say = FOLLOWUP_ROWS[0]["say"]
    d = await voice_v2.decide_turn(ACCESS, say, FORM)
    assert [p["tier"] for p in d.parts] == ["act", "agent"] and d.tier == "act" and d.route == "goal"
    assert d.parts[1]["after"] == 0 and d.parts[1]["input"] == "result" and d.as_response()["parts"] == d.parts
    d = await voice_v2.decide_turn(ACCESS, say, FORM, groups={"active": None, "backlog": []})
    assert d.group.get("split") == d.parts
    assert voice_v2.offline_turn(say, FORM).parts == d.parts


async def test_operate_enforces_tiers_only_on_the_desktop_with_v2_on(monkeypatch):
    from cowork.services import voice_operator as vo

    answer = {"content": "", "tool_calls": [{"id": "c1", "name": "ask_anton", "arguments": {"request": "x", "task_id": "new"}}]}
    seen = {}

    async def ask(bearer, body):
        seen["body"] = body
        return {"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "ask_anton", "arguments": json.dumps(answer["tool_calls"][0]["arguments"])}}]}

    monkeypatch.setattr(vo, "_ask", ask)
    msgs = _op_messages("summarize the thread on my screen")
    caps = ["open_app", "look_at_screen", "operate_computer"]
    web = await vo.run_round("b", msgs, "", capabilities=caps)
    assert [c["name"] for c in web.answer["tool_calls"]] == ["ask_anton"]  # no tiers: as before
    desk = await vo.run_round("b", msgs, "", capabilities=caps, tiers=True)
    assert [c["name"] for c in desk.answer["tool_calls"]] == ["operate_computer"]


def test_the_new_parsers_are_linear():
    started = time.perf_counter()
    for text in ["and " * 2000, "channel " * 2000, ", and make" * 500, "that channel I told you " * 300, " " * 10_000]:
        voice_v2.tier_parts(text, {})
        voice_v2.names_local(text, {}, ["Slack"])
        voice_v2.needs_text(text)
        voice_v2.told_place([{"kind": "utterance", "text": text}], {})
    assert time.perf_counter() - started < 0.2


async def test_the_widget_rule_is_in_desktop_v2_rounds_only(monkeypatch):
    from cowork.services import voice_operator as vo

    seen = []

    async def ask(bearer, body):
        seen.append(json.dumps(body))
        return {"content": "ok", "tool_calls": []}

    monkeypatch.setattr(vo, "_ask", ask)
    msgs = _op_messages("hi there")
    caps = ["open_app", "look_at_screen", "operate_computer"]
    await vo.run_round("b", msgs, "", capabilities=caps)
    await vo.run_round("b", msgs, "", capabilities=caps, tiers=True)
    assert "The widget's back on screen." not in seen[0] and "The widget's back on screen." in seen[1]


# ── the owner's 03:33 call (made-up names): the arrival target, joined words, a multi-step goal never a command ──

B3_SAY = ("Also while you work on this, can you go to Slack? And there's a channel there call daily stats or something "
          "like that. And there is a message, the last message there, is about the performance that we had over the "
          "last week. Can you tell me the highlights")
OWN_FRONT = {"stage": {"app": "Cowork", "window": "Cowork", "table_id": "t1", "elements": [
    {"n": 29, "role": "checkbox", "label": "Auto approve"}]}, "windows": [{"id": 2, "app": "Slack", "title": "Acme - Slack"}]}


@pytest.mark.parametrize("case", json.loads(PLACE_FIXTURES.read_text())["arrived"], ids=lambda c: c["window"][:20] + c["spoken"])
def test_arrival_matches_the_shared_fixtures(case):
    assert voice_v2.arrived_at({"stage": {"window": case["window"], "elements": []}}, case["label"], case["spoken"]) is case["want"]


def test_the_arrival_target_is_the_channel_never_the_app():
    goal = "Open the Slack channel called Acme Hub daily stats. Acme Hub daily stats"
    assert voice_v2.goal_target(goal) == "the acme hub daily stats channel"
    assert voice_v2.place_named("Open the Slack channel called Acme Hub daily stats") == "acme hub daily stats"
    assert voice_v2.place_named("open the Slack channel") == ""


async def test_the_owners_0334_channel_counts_as_arrived(monkeypatch, no_model):
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    goal = "Open the Slack channel called Acme Hub daily stats. Acme Hub daily stats"
    rows = [{"n": 3, "role": "row", "label": "acmehub_daily_stats"}, {"n": 4, "role": "row", "label": "acmehub_payments"}]
    given = {"stage": {"app": "Slack", "window": "acmehub_daily_stats (Channel) - Acme - Slack", "table_id": "t", "elements": rows},
             "attempts": [{"action": {"kind": "key.shortcut", "args": {"name": "quick_switcher"}}, "status": "done"},
                          {"action": {"kind": "read.window"}, "status": "done", "text": "acmehub_daily_stats"}]}
    d = await voice_v2.plan(ACCESS, goal, given, bearer="b")
    assert not (d.first and d.first["kind"] == "escalate"), d.actions


async def test_a_multi_step_information_goal_is_never_a_command(jev):
    jev.answers = {"intent____tool": _choice("command"), "action____tool": _choice("toggle"),
                   "action__toggle__target": _choice("e29")}
    d = await voice_v2.decide_turn(ACCESS, B3_SAY, OWN_FRONT)
    assert d.route == "goal" and not d.actions and d.tier == "act"
    assert voice_v2.not_one_step(B3_SAY, OWN_FRONT) == "information"
    assert voice_v2.without_lead_filler(B3_SAY).startswith("can you go to Slack")
    assert voice_v2.offline_turn(B3_SAY, OWN_FRONT).route != "command"
    assert voice_v2.chat_place(B3_SAY, OWN_FRONT) == ("Slack", "daily stats")


async def test_a_command_never_targets_coworks_own_window_for_another_app(jev):
    jev.answers = {"intent____tool": _choice("command"), "action____tool": _choice("toggle"),
                   "action__toggle__target": _choice("e29")}
    d = await voice_v2.decide_turn(ACCESS, "turn on the huddle in Slack", OWN_FRONT)
    assert d.route == "goal" and not d.actions
    assert voice_v2.own_window_for_another_app("turn on the huddle in Slack", OWN_FRONT)
    assert not voice_v2.own_window_for_another_app("turn on auto approve", OWN_FRONT)
    # A fixed phrase stays one step.
    assert voice_v2.offline_turn("scroll down", FORM).route == "command"


async def test_the_split_question_rides_in_the_turns_one_call_when_the_rules_are_unsure(jev):
    say = "go to the acme weekly channel in Slack and the totals there would make a nice chart for me"
    assert voice_v2.tier_parts(say, {}) == [] and voice_v2.unsure_split(say, {})
    jev.answers = {"intent____tool": _choice("goal"), "split____tool": _choice("screen_then_build")}
    d = await voice_v2.decide_turn(ACCESS, say, FORM)
    assert len(jev.calls) == 1 and "split" in {q.split("__")[0] for q in jev.calls[0]}
    assert [p["tier"] for p in d.parts] == ["act", "agent"]
    jev.answers = {"intent____tool": _choice("goal"), "split____tool": _choice("one_request")}
    assert not (await voice_v2.decide_turn(ACCESS, say, FORM)).parts


def test_the_0333_parsers_are_linear():
    started = time.perf_counter()
    for text in ["also " * 2000, "go to " * 1000 + "tell me", "channel there call " * 500, "with a chart of " * 500]:
        voice_v2.without_lead_filler(text)
        voice_v2.not_one_step(text, {"stage": {"app": "Cowork"}})
        voice_v2.unsure_split(text, {})
        voice_v2.place_named(text)
        voice_v2.needs_text(text)
    assert time.perf_counter() - started < 0.2


# ── the owner's 03:43–03:50 calls (draft.14): widgets on screen are the app's widget tools ──

_WIDGET_CAPS = ["widget_show", "widget_close", "widget_move", "widget_change"]


def _operate_round(monkeypatch, say, *, capabilities, llm_calls=(), messages=None, decided=None):
    """One run_round with the LLM and the decision stubbed; returns (round, how many times the LLM was asked)."""
    import asyncio

    from cowork.services import voice_operator as vo

    asked = []

    async def fake_ask(bearer, body):
        asked.append(body)
        return {"content": "", "tool_calls": [{"id": f"m{i}", "type": "function", "function": {
            "name": name, "arguments": json.dumps(args)}} for i, (name, args) in enumerate(llm_calls)]}

    async def fake_decide(*a, **k):
        return decided

    monkeypatch.setattr(vo, "_ask", fake_ask)
    monkeypatch.setattr(vo, "decide", fake_decide)
    msgs = messages or [vo.OperatorMessage(role="user", content=say)]
    done = asyncio.run(vo.run_round("tok", msgs, "", capabilities=capabilities, tiers=True))
    return done, len(asked)


@pytest.mark.parametrize(("say", "tool", "args"), [
    ("Move the widget to the desktop", "widget_move", {"to": "here"}),
    ("Close the Acme stock widget", "widget_close", {"title": "Acme stock"}),
    ("Open the widget about this performance again", "widget_show", {"title": "this performance"}),
    ("move the Acme revenue chart to desktop 3", "widget_move", {"title": "Acme revenue", "to": "desktop", "desktop": 3}),
    ("make the Acme revenue chart a bar chart", "widget_change", {"title": "Acme revenue"}),
])
def test_a_widget_on_screen_is_the_apps_widget_tool_by_rule(monkeypatch, say, tool, args):
    done, asked = _operate_round(monkeypatch, say, capabilities=[*_WIDGET_CAPS, "show_cowork", "operate_computer"],
                                 llm_calls=[("operate_computer", {"goal": say, "inputs": {}})])
    [call] = done.answer["tool_calls"]
    assert (call["name"], asked, done.route) == (tool, 0, "decision")
    assert {k: call["arguments"].get(k) for k in args} == args
    if tool == "widget_change":
        assert call["arguments"]["change"]


def test_the_decision_route_never_opens_a_task_for_a_widget_on_screen(monkeypatch):
    from cowork.services import tool_router

    decided = tool_router.RouterResult(tool_calls=[{"id": "d1", "type": "function", "function": {
        "name": "open_task", "arguments": json.dumps({"task_id": "t1"})}}], model="m", ms=1, fast_path=False,
        chosen="open_task", p=0.9)
    done, _ = _operate_round(monkeypatch, "open the widget about the Acme numbers again",
                             capabilities=[*_WIDGET_CAPS, "show_cowork"], decided=decided)
    assert [c["name"] for c in done.answer["tool_calls"]] == ["widget_show"]


def test_without_the_widget_tools_a_widget_request_is_as_before(monkeypatch):
    done, asked = _operate_round(monkeypatch, "close the Acme stock widget", capabilities=["show_cowork"],
                                 llm_calls=[("show_cowork", {})])
    assert asked == 1 and [c["name"] for c in done.answer["tool_calls"]] == ["show_cowork"]


def test_the_widget_tools_line_is_the_answer_never_a_retry(monkeypatch):
    from cowork.services import voice_operator as vo

    line = "No widget by that name is open; the open ones are: Acme weekly."
    messages = [
        vo.OperatorMessage(role="user", content="close the Acme stock widget"),
        vo.OperatorMessage(role="assistant", tool_calls=[{"id": "srv-0", "function": {
            "name": "widget_close", "arguments": json.dumps({"title": "Acme stock"})}}]),
        vo.OperatorMessage(role="tool", tool_call_id="srv-0", content=line),
    ]
    done, _ = _operate_round(monkeypatch, "", capabilities=[*_WIDGET_CAPS, "show_cowork"], messages=messages,
                             llm_calls=[("show_cowork", {})])
    assert done.answer["tool_calls"] == [] and done.answer["content"] == line
    messages[-1] = vo.OperatorMessage(role="tool", tool_call_id="srv-0", content=json.dumps({"handled": True, "error": line}))
    done, _ = _operate_round(monkeypatch, "", capabilities=[*_WIDGET_CAPS, "show_cowork"], messages=messages,
                             llm_calls=[("open_task", {"task_id": "t1"})])
    assert done.answer["tool_calls"] == [] and done.answer["content"] == line


def test_an_agent_request_that_makes_a_widget_says_so_at_once(monkeypatch):
    request = "build me a widget with a chart of the Acme weekly signups"
    done, _ = _operate_round(monkeypatch, request, capabilities=[],
                             llm_calls=[("ask_anton", {"request": request, "task_id": "new"})])
    [call] = done.answer["tool_calls"]
    assert call["name"] == "ask_anton" and call["produces"]["kind"] == "widget"
    assert 0 < len(call["produces"]["title"]) <= 40 and "arguments" in call and "produces" not in call["arguments"]
    done, _ = _operate_round(monkeypatch, "research CRM pricing", capabilities=[],
                             llm_calls=[("ask_anton", {"request": "research CRM pricing", "task_id": "new"})])
    assert "produces" not in done.answer["tool_calls"][0]


def test_an_agent_turn_and_an_agent_part_carry_produces():
    assert voice_v2.produces_widget("create an infographic of the Acme weekly numbers") == {
        "kind": "widget", "title": "Acme weekly numbers"}
    assert voice_v2.produces_widget("summarize the Acme weekly report") is None
    out = voice_v2.Decision(route="goal", tier="agent")
    voice_v2._mark_produces(out, "make a chart of the Acme signups")
    assert out.produces["kind"] == "widget" and "produces" in out.as_response()
    out = voice_v2.Decision(route="goal", tier="act", parts=[
        {"goal": "read the Acme stats in Slack", "tier": "act"},
        {"goal": "make a chart of it", "tier": "agent", "after": 0, "input": "result"}])
    voice_v2._mark_produces(out, "")
    assert "produces" not in out.parts[0] and out.parts[1]["produces"]["kind"] == "widget" and not out.produces


def test_the_widget_parsers_are_linear():
    import time

    for text in ["the " + "a " * 3000 + "widget", "close the " + "x" * 6000, "widget about " + "a " * 3000]:
        started = time.monotonic()
        voice_v2.widget_request(text)
        voice_v2.produces_widget(text)
        assert time.monotonic() - started < 0.5


def test_a_control_in_a_widget_on_screen_is_widget_set_never_a_round_with_no_call(monkeypatch):
    say = "can you move the slider, the one that says point at x, to be 4 as opposed to 3"
    done, asked = _operate_round(monkeypatch, say, capabilities=[*_WIDGET_CAPS, "widget_set", "operate_computer"])
    [call] = done.answer["tool_calls"]
    assert (call["name"], asked, done.route) == ("widget_set", 0, "decision")
    assert call["arguments"] == {"label": "point at x", "value": "4"}
    # A client without widget_set: widget_change with the person's words.
    done, asked = _operate_round(monkeypatch, say, capabilities=[*_WIDGET_CAPS, "operate_computer"])
    [call] = done.answer["tool_calls"]
    assert (call["name"], asked) == ("widget_change", 0) and "slider" in call["arguments"]["change"]


def test_control_values_are_read_from_the_words():
    from cowork.services import voice_operator as vo

    assert vo.control_value("turn the dark mode toggle on") == {"label": "dark mode", "value": "on"}
    assert vo.control_value("set it from 2 to 5, the slider labeled speed") == {"label": "speed", "value": "5"}
    assert vo.control_value("move the slider") is None
    started = time.perf_counter()
    for text in ["the one that says " + "x " * 3000, "to be " * 2000 + "3", "slider " * 3000]:
        vo.control_value(text)
        vo.control_change(text, ["Form Lab"])
    assert time.perf_counter() - started < 0.2


@pytest.mark.parametrize("content", ["Done.", "I moved the point slider to x = 4.", "", "Listo, ya está."])
def test_no_tool_call_means_no_done_line(monkeypatch, content):
    """The operator never says it did something no tool ran: it says what it can't do."""
    from cowork.services import voice_operator as vo

    async def fake_ask(bearer, body):
        return {"content": content, "tool_calls": []}

    monkeypatch.setattr(vo, "_ask", fake_ask)
    msgs = [vo.OperatorMessage(role="user", content="set the zoom dial to 4")]
    done = __import__("asyncio").run(vo.run_round("tok", msgs, "", capabilities=["show_cowork", "operate_computer"]))
    assert done.answer["tool_calls"] == [] and done.answer["content"] == vo.CANT_DO_LINE
    # Web voice (no computer to act on) keeps the model's own line.
    web = __import__("asyncio").run(vo.run_round("tok", msgs, "", capabilities=["show_cowork"]))
    assert web.answer["content"] == content.strip() or (not content and web.answer["content"] == "")


def test_answers_and_silence_that_claim_nothing_stay():
    from cowork.services import voice_operator as vo

    ask = [vo.OperatorMessage(role="user", content="what time is it in Tokyo")]
    assert vo.no_unbacked_done({"content": "It's 9 pm in Tokyo.", "tool_calls": []}, ask)["content"] == "It's 9 pm in Tokyo."
    assert vo.no_unbacked_done({"content": "", "tool_calls": []}, [vo.OperatorMessage(role="user", content="thanks")])["content"] == ""
    after_tool = [*ask, vo.OperatorMessage(role="tool", tool_call_id="x", content="ok")]
    assert vo.no_unbacked_done({"content": "Done.", "tool_calls": []}, after_tool)["content"] == "Done."



@pytest.mark.parametrize("say", ["connect Gmail", "make a widget that checks my email", "connect Slack first",
                                 "go to connected apps and data and connect Google Calendar"])
def test_cowork_work_stays_with_anton_even_when_an_app_here_has_the_name(say):
    from cowork.services import voice_operator as vo

    answer = {"content": "", "tool_calls": [{"id": "c1", "name": "ask_anton", "arguments": {"request": say}}]}
    [call] = vo.enforce_tiers(answer, _op_messages(say), ["Slack", "Mail", "Gmail", "Google Chrome"])["tool_calls"]
    assert call["name"] == "ask_anton"


def test_the_operator_reads_the_persons_connectors_and_widgets():
    from cowork.services import voice_operator as vo

    line = vo.connectors_line({"connected": [{"id": "gmail", "label": "Gmail", "kind": "communication"},
                                             {"id": "postgres", "label": "PostgreSQL", "kind": "database"}],
                               "widgets": False})
    assert line.startswith("Connectors: connected: Gmail (communication), PostgreSQL (database).")
    assert "ask_anton" in line and line.endswith("Widgets are off.")
    assert vo.connectors_line(None) == "" and "connected: none" in vo.connectors_line({"connected": []})
    prompt = vo.system_prompt(f"{line}\nTask on screen: Q3 plan", "UTC")
    assert "Gmail (communication)" in prompt


def test_a_request_handed_back_as_not_screen_work_is_asked_not_bounced():
    from cowork.services import voice_operator as vo

    call = {"id": "c1", "type": "function", "function": {"name": "operate_computer", "arguments": json.dumps({"goal": "connect Gmail"})}}
    messages = [vo.OperatorMessage(role="user", content="connect Gmail"),
                vo.OperatorMessage(role="assistant", tool_calls=[call]),
                vo.OperatorMessage(role="tool", tool_call_id="c1", content=(
                    "Not screen work: connect. Use ask_anton for Cowork's own work (connectors, widgets, Anton's tasks) or "
                    "show_cowork to open Cowork; don't call operate_computer for it again."))]
    again = {"content": "", "tool_calls": [{"id": "c2", "name": "operate_computer", "arguments": {"goal": "connect Gmail"}}]}
    assert vo.not_screen_twice(again, messages) == {"content": vo.NOT_SCREEN_ASK, "tool_calls": []}
    anton = {"content": "", "tool_calls": [{"id": "c2", "name": "ask_anton", "arguments": {"request": "connect Gmail"}}]}
    assert vo.not_screen_twice(anton, messages) == anton
    # A new request after it starts clean.
    later = [*messages, vo.OperatorMessage(role="assistant", content="Anton's connecting Gmail."),
             vo.OperatorMessage(role="user", content="now open Slack")]
    assert vo.not_screen_twice(again, later) == again



def _confirm_router(monkeypatch, name="", p=0.9, error=None, raises=None):
    seen = []

    async def route(**kwargs):
        seen.append(kwargs)
        if raises:
            raise raises
        calls = [{"function": {"name": name, "arguments": "{}"}, "p": p}] if name else []
        return tool_router.RouterResult(tool_calls=calls, model="jev-latest", ms=5, fast_path=not name, p=p if name else None,
                                        error=error)
    monkeypatch.setattr(tool_router, "route", route)
    return seen


@pytest.mark.parametrize("name, p, want", [("proceed", 0.9, {"choice": "proceed"}), ("stop", 0.8, {"choice": "stop"}),
                                           ("change", 0.7, {"choice": "change"}),
                                           ("proceed", 0.4, {"choice": "stop", "why": "unsure"}),
                                           ("proceed", None, {"choice": "stop", "why": "unsure"}),  # no confidence
                                           ("", None, {"choice": "stop", "why": "unsure"})])
async def test_a_change_of_mind_after_a_yes_is_picked_and_fails_closed(monkeypatch, caplog, name, p, want):
    seen = _confirm_router(monkeypatch, name, p)
    heard = ["actually add that the call moved to Thursday"] if name == "change" else ["wait no"] if name == "stop" else ["yeah go"]
    with caplog.at_level("INFO"):
        got = await voice_v2.confirm_change(ACCESS, "send", "Done. Want me to send it?", "Yes", "OK, sending it.", heard)
    assert got == want
    assert [t["function"]["name"] for t in seen[0]["tools"]] == ["proceed", "stop", "change"]
    assert seen[0]["timeout_seconds"] == voice_v2.CONFIRM_TIMEOUT_S and seen[0]["state"]["they said while we spoke"] == heard
    assert heard[0] not in caplog.text and "Thursday" not in json.dumps([r.__dict__ for r in caplog.records], default=str)


async def test_a_confirm_with_nothing_heard_proceeds_and_without_a_model_or_on_a_timeout_stops(monkeypatch):
    seen = _confirm_router(monkeypatch, "proceed")
    assert await voice_v2.confirm_change(ACCESS, "send", "Send it?", "yes", "OK, sending it.", []) == {"choice": "proceed"}
    assert not seen  # nothing heard: no model call
    assert await voice_v2.confirm_change(tool_router.Access(), "send", "Send it?", "yes", "OK.", ["yeah go"]) == {
        "choice": "stop", "why": "no_model"}
    _confirm_router(monkeypatch, error="timeout")
    assert await voice_v2.confirm_change(ACCESS, "delete", "Delete it?", "yes", "OK.", ["mm-hm"]) == {
        "choice": "stop", "why": "timeout"}
    _confirm_router(monkeypatch, raises=RuntimeError("boom"))
    assert (await voice_v2.confirm_change(ACCESS, "buy", "Buy it?", "yes", "OK.", ["sure"]))["choice"] == "stop"


def test_the_confirm_route_is_its_own_before_the_v2_jobs(monkeypatch):
    from fastapi.routing import APIRoute

    from cowork.api.v1.endpoints import voice as endpoint

    paths = [r.path for r in endpoint.router.routes if isinstance(r, APIRoute)]
    assert paths.index("/v2/confirm") < paths.index("/v2/{job}")
    body = endpoint.VoiceConfirmRequest(action="send", question="Done. Want me to send it?", yes="Yes",
                                        said="OK, sending it.", heard=["wait"] * 6)
    assert body.heard == ["wait"] * 6
    with pytest.raises(ValueError):
        endpoint.VoiceConfirmRequest(heard=["x"] * 7)
