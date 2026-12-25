"""The tool router (ENG-5770): OpenAI tool schemas compiled into System One
questions for the caller's decisions model (faked here), answered back as
tool calls, behind POST /api/v1/decide; and the voice call's step tools and
operate_computer on top of it."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest import mock
import logging

import httpx
import pytest

import cowork.services.voice_operator as operator
from cowork.handlers import jev_route
from cowork.server import create_app
from cowork.services import tool_router, voice_tools

BEARER = "Bearer user-jwt"
TARGET = jev_route.JevTarget.mindshub("https://api.mindshub.ai/v1", BEARER)


def _fn(name, description="", properties=None, required=None):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": required or []},
    }}


CANDIDATES = [
    {"id": "c1", "role": "AXTextField", "label": "Search", "value": "", "path": "Zoom > Contacts", "focused": True},
    {"id": "c2", "role": "AXButton", "label": "Call", "path": "Zoom > Contacts > Alejandro"},
    {"id": "c3", "role": "AXRow", "label": "Alejandro Rivera", "value": "Online", "path": "Zoom > Contacts", "enabled": False},
]


CONTROLS = [(c["id"], voice_tools.candidate_line(c)) for c in CANDIDATES]


def _step_state(**extra):
    """A step's state as the client sends it (cowork lib/voice/computerNav.js stepState)."""
    return {**voice_tools.step_state(
        objective="Start a Zoom call with Alejandro", app="zoom.us", window="Zoom", candidates=CANDIDATES,
        inputs=["contact"], steps=['1. click "Contacts": ok'],
    ), **extra}


#: An intent's state as the client sends it (cowork lib/voice/intent.js routeIntent).
INTENT_STATE = {
    "utterance": "Actually call Maria instead.", "recent_utterances": ["Call Alejandro on Zoom"],
    "task": json.dumps({"objective": "Start a Zoom call with Alejandro", "objective_version": 1, "inputs": ["contact"],
                        "status": "running", "where": "zoom.us - Zoom", "steps": ['1. click "Contacts": ok']}),
}


def _decisions(monkeypatch, available: bool = True, *, zdr_on: bool = False):
    from cowork.services import quick_edit
    from cowork.services.quick_edit import Decisions

    decisions = Decisions(True, model="jev-test", base_url="https://api.mindshub.ai/v1", api_key="k") if available else Decisions(False)

    async def decisions_for_scope(anton, scope):
        return None, decisions

    async def zdr_blocks(decisions, **kwargs):
        return zdr_on

    monkeypatch.setattr(quick_edit, "decisions_for_scope", decisions_for_scope)
    monkeypatch.setattr(quick_edit, "zdr_blocks", zdr_blocks)


@pytest.fixture(autouse=True)
def computer_on(monkeypatch):
    """Computer control is on (the screen may be read) unless a test sets ``state.allowed`` False."""
    from types import SimpleNamespace

    from cowork.services import computer

    state = SimpleNamespace(allowed=True)

    async def screen_allowed(scope):
        return state.allowed

    monkeypatch.setattr(computer, "screen_allowed", screen_allowed)
    return state


@pytest.fixture
def jev(monkeypatch):
    """/v1/decisions: ``answers`` by question name (merged over a pick of ``tool`` at ``p``), or ``status``."""

    class Jev:
        tool = "click"
        p = 0.9
        answers: dict = {}
        status = 200
        seen: list[dict] = []
        requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        Jev.requests.append(request)
        Jev.seen.append(json.loads(request.content))
        if Jev.status != 200:
            return httpx.Response(Jev.status, json={"error": {"message": "no"}})
        answers = {"__tool": {"type": "choice", "choice": Jev.tool, "probabilities": {Jev.tool: Jev.p}}, **Jev.answers}
        return httpx.Response(200, json={"model": "jev-1.13.0", "answers": answers})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(jev_route, "_http_client", lambda: client)
    monkeypatch.setenv("POD_NAMESPACE", "pr-cowork-1")
    _decisions(monkeypatch)
    Jev.seen, Jev.requests, Jev.answers = [], [], {}
    return Jev


# ── compiling ────────────────────────────────────────────────────────────


def test_tools_compile_to_a_tool_choice_plus_one_question_per_answerable_argument():
    tools = [
        _fn("click", "Press a control.", {"target": {"type": "string", "enum": ["c1", "c2"], "description": "Which."}}, ["target"]),
        _fn("confirm", "Answer a confirmation.", {"yes": {"type": "boolean", "description": "Yes?"}}, ["yes"]),
        _fn("wait", "Wait.", {"seconds": {"type": "number"}}),
        _fn("note", "Write.", {"text": {"type": "string", "description": "What."}}, ["text"]),
    ]
    compiled = tool_router.compile_tools(tools, model="jev-latest")

    assert compiled.questions["__tool"]["type"] == "choice"
    assert compiled.questions["__tool"]["criteria"] == {
        "click": "Press a control.", "confirm": "Answer a confirmation.", "wait": "Wait.", "note": "Write.",
        "none": compiled.questions["__tool"]["criteria"]["none"],
    }
    assert compiled.questions["click__target"]["type"] == "choice"
    assert compiled.questions["click__target"]["criteria"] == {"c1": "c1", "c2": "c2"}
    assert compiled.questions["confirm__yes"]["type"] == "noul"
    # Jev has no number or text questions: those arguments are left out,
    # and a required one goes to the LLM fallback.
    assert set(compiled.questions) == {"__tool", "click__target", "confirm__yes"}
    assert compiled.tools["note"].needs_llm and not compiled.tools["wait"].needs_llm


def test_a_model_with_text_and_number_extracts_them():
    tools = [_fn("wait", "", {"seconds": {"type": "integer"}}), _fn("note", "", {"text": {"type": "string"}}, ["text"])]
    compiled = tool_router.compile_tools(tools, model="d1.3-ultra")
    assert compiled.questions["wait__seconds"]["type"] == "number"
    assert compiled.questions["note__text"]["type"] == "text"
    assert not compiled.tools["note"].needs_llm


def test_described_values_become_the_choices_criteria():
    one_of = {"oneOf": [{"const": "c1", "description": "button 'Call'"}, {"const": "c2", "description": "row 'Ann'"}]}
    listed = {"type": "string", "enum": ["up", "down"], "x-enum-descriptions": ["Toward the top.", "Toward the end."]}
    compiled = tool_router.compile_tools([_fn("act", "", {"target": one_of, "way": listed})])
    assert compiled.questions["act__target"]["criteria"] == {"c1": "button 'Call'", "c2": "row 'Ann'"}
    assert compiled.questions["act__way"]["criteria"] == {"up": "Toward the top.", "down": "Toward the end."}


@pytest.mark.parametrize("tools", [
    [],
    [{"type": "function"}],
    [_fn("none")],
    [_fn("__tool")],
    [_fn("a__b")],
    [_fn("a"), _fn("a")],
    [_fn(f"t{i}") for i in range(tool_router.MAX_TOOLS + 1)],
    [_fn("a", "", {"x": {"enum": list(range(tool_router.MAX_CHOICES + 1))}})],
])
def test_tools_it_cant_ask_about_are_refused(tools):
    with pytest.raises(tool_router.ToolSchemaError):
        tool_router.compile_tools(tools)


def test_an_argument_with_one_value_takes_it_without_a_question():
    """A choice needs two options (Liquid answers 422): one named input is just used."""
    tools = [_fn("type", "", {"input": {"type": "string", "enum": ["contact"]}, "target": {"enum": ["c1", "c2"]}}, ["input", "target"])]
    compiled = tool_router.compile_tools(tools, model="d1.3")
    assert "type__input" not in compiled.questions and not compiled.tools["type"].needs_llm
    decoded = tool_router.decode(compiled, {
        "__tool": {"type": "choice", "choice": "type", "probabilities": {"type": 0.9}},
        "type__target": {"type": "choice", "choice": "c2", "probabilities": {"c2": 0.8}},
    })
    assert decoded.arguments == {"input": "contact", "target": "c2"}


def test_capabilities_by_model_family():
    assert "text" in tool_router.capabilities_for("d1.3").question_types
    assert "text" not in tool_router.capabilities_for("jev-1.13.0").question_types
    assert tool_router.capabilities_for("something-new").question_types == {"choice", "noul", "score"}
    # Liquid takes up to 8 images; Jev none until MindsHub forwards them (#819).
    assert tool_router.capabilities_for("d1.3-ultra").images and tool_router.capabilities_for("d1.3").max_images == 8
    assert not tool_router.capabilities_for("jev-1.13.0").images


# ── reading answers back: Liquid's real payloads (d1.3, 2026-12-17) ──

_LIQUID_TOOLS = [
    _fn("update_objective", "Change the aim."),
    _fn("new_objective", "Something new.", {"text": {"type": "string", "description": "What."}}, ["text"]),
    _fn("confirm", "Answer it.", {"yes": {"type": "boolean"}}, ["yes"]),
    _fn("wait", "Wait.", {"people": {"type": "integer"}}, ["people"]),
]
_PROBABILITIES = {"update_objective": 0.82, "new_objective": 0.1, "confirm": 0.05, "wait": 0.02, "none": 0.01}


def _liquid(tool, **answers):
    return {"__tool": {"type": "choice", "choice": tool, "probabilities": _PROBABILITIES, "confidence": 0.82}, **answers}


def test_a_liquid_choice_answer():
    compiled = tool_router.compile_tools(_LIQUID_TOOLS, model="d1.3")
    decoded = tool_router.decode(compiled, _liquid("update_objective"))
    assert (decoded.tool, decoded.p, decoded.arguments) == ("update_objective", 0.82, {})


def test_a_liquid_text_answer_is_its_text_with_found_as_its_p():
    compiled = tool_router.compile_tools(_LIQUID_TOOLS, model="d1.3")
    decoded = tool_router.decode(compiled, _liquid("new_objective", new_objective__text={
        "type": "text", "text": "Alejandro", "span": [85, 94], "found": 0.696, "path": "/task",
    }))
    assert decoded.arguments == {"text": "Alejandro"} and decoded.arg_p == {"text": 0.696}


@pytest.mark.parametrize("answer", [
    {"type": "text", "text": None, "span": None, "found": 0.3, "path": None},
    {"type": "text", "text": "Alejandro", "span": [85, 94], "found": 0.49, "path": "/task"},
])
def test_a_liquid_text_not_found_is_left_for_the_fallback(answer):
    compiled = tool_router.compile_tools(_LIQUID_TOOLS, model="d1.3")
    decoded = tool_router.decode(compiled, _liquid("new_objective", new_objective__text=answer))
    assert decoded.arguments == {}


def test_liquid_noul_and_number_answers():
    compiled = tool_router.compile_tools(_LIQUID_TOOLS, model="d1.3")
    no = tool_router.decode(compiled, _liquid("confirm", confirm__yes={"type": "noul", "noul": 0.009648398765418566}))
    assert no.arguments == {"yes": False} and no.arg_p["yes"] > 0.99
    missing = {"type": "number", "number": None, "unit": None, "text": None, "span": None, "found": 0, "confidence": 0}
    assert tool_router.decode(compiled, _liquid("wait", wait__people=missing)).arguments == {}
    found = {"type": "number", "number": 3, "unit": None, "text": "three", "span": [4, 9], "found": 0.9, "confidence": 0.9}
    assert tool_router.decode(compiled, _liquid("wait", wait__people=found)).arguments == {"people": 3}


async def test_the_providers_usage_and_cost_come_back(monkeypatch):
    async def handler(request):
        return httpx.Response(200, json={"model": "d1.3", "answers": _liquid("update_objective"),
                                         "usage": {"input_tokens": 133, "output_tokens": 0, "cost": 2.66e-06}})

    monkeypatch.setattr(jev_route, "_http_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    result = await tool_router.route(target=TARGET, model="d1.3", tools=_LIQUID_TOOLS, state={"x": 1}, threshold=0.8)
    assert result.usage == {"input_tokens": 133, "output_tokens": 0, "cost": 2.66e-06}
    assert json.loads(result.tool_calls[0]["function"]["arguments"]) == {}


# ── routing ──────────────────────────────────────────────────────────────


async def _route(tools, **kwargs):
    return await tool_router.route(target=TARGET, model="jev-test", tools=tools, state={"x": 1}, **kwargs)


async def test_a_sure_pick_comes_back_as_one_tool_call_with_its_arguments(jev):
    jev.answers = {"click__target": {"type": "choice", "choice": "c2", "probabilities": {"c2": 0.8}}}
    result = await _route(voice_tools.step_tools(CONTROLS, []), threshold=0.6)

    [call] = result.tool_calls
    assert call["type"] == "function" and call["id"].startswith("router_")
    # The call is as sure as its least sure part: the target's 0.8, not the tool's 0.9.
    assert (call["function"]["name"], json.loads(call["function"]["arguments"]), call["p"]) == ("click", {"target": "c2"}, 0.8)
    assert (result.p, result.p_tool) == (0.8, 0.9)
    assert result.fast_path is False and result.model == "jev-1.13.0"
    assert result.as_response() == {"tool_calls": result.tool_calls, "ms": result.ms, "model": "jev-1.13.0", "fast_path": False}


async def test_an_unsure_target_makes_no_call_however_sure_the_tool(jev):
    jev.answers = {"click__target": {"type": "choice", "choice": "c2", "probabilities": {"c2": 0.4}}}
    result = await _route(voice_tools.step_tools(CONTROLS, []), threshold=0.6)
    assert (result.tool_calls, result.fast_path, result.p, result.p_tool) == ([], True, 0.4, 0.9)


@pytest.mark.parametrize(("tool", "p"), [("none", 0.99), ("click", 0.5)])
async def test_none_or_an_unsure_pick_makes_no_call(jev, tool, p):
    jev.tool, jev.p = tool, p
    result = await _route(voice_tools.step_tools(CONTROLS, []), threshold=0.6)
    assert (result.tool_calls, result.fast_path, result.chosen, result.p) == ([], True, None if tool == "none" else tool, p)


@pytest.mark.parametrize("status", [401, 500])
async def test_a_failed_decision_is_the_fast_path_with_its_error(jev, status):
    jev.status = status
    result = await _route([_fn("a")])
    assert (result.tool_calls, result.fast_path, result.error) == ([], True, f"http_{status}")


async def test_an_answer_outside_the_tools_is_malformed(jev):
    jev.tool = "delete_everything"
    result = await _route([_fn("a")])
    assert (result.fast_path, result.error) == (True, "malformed_response")


async def test_free_text_goes_to_the_filler_forced_to_that_tool(jev):
    jev.tool = "note"
    asked = []

    async def fill(tool, state):
        asked.append((tool["function"]["name"], state))
        return {"text": "Buy milk", "undeclared": "kept out by the filler, not here"}

    result = await _route([_fn("note", "", {"text": {"type": "string"}}, ["text"])], fill=fill)
    assert asked == [("note", {"x": 1})]
    assert json.loads(result.tool_calls[0]["function"]["arguments"])["text"] == "Buy milk"
    assert result.filled_by_llm


async def test_the_filler_gives_only_the_missing_required_arguments(jev):
    """ENG-5770: the fill reads others' text on screen, so it can't set an
    optional argument or anything the decisions model answered."""
    jev.tool = "note"

    async def fill(tool, state):
        return {"text": "Buy milk", "app": "Terminal", "undeclared": "x"}

    tools = [_fn("note", "", {"text": {"type": "string"}, "app": {"type": "string"}}, ["text"])]
    result = await _route(tools, fill=fill)
    assert json.loads(result.tool_calls[0]["function"]["arguments"]) == {"text": "Buy milk"}


async def test_an_early_fill_runs_beside_the_decision_and_is_dropped_for_another_pick(jev):
    """ENG-5822: operate_computer's inputs always come from the fill, so it
    starts with the decisions call instead of after it; picked, it is
    awaited, not asked again; another pick cancels it."""
    tools = [_fn("note", "", {"text": {"type": "string"}}, ["text"]), _fn("other")]
    started = asyncio.Event()
    release = asyncio.Event()
    calls = []

    async def fill(tool, state):
        calls.append(tool["function"]["name"])
        started.set()
        await release.wait()
        return {"text": "Buy milk"}

    real = jev_route.forward_decision

    async def decision(*args, **kwargs):
        # The fill is already under way when the decisions call goes out.
        await asyncio.wait_for(started.wait(), 1)
        release.set()
        return await real(*args, **kwargs)

    forward = mock.patch.object(jev_route, "forward_decision", decision)
    jev.tool = "note"
    with forward:
        result = await _route(tools, fill=fill, fill_early="note")
    assert calls == ["note"] and result.filled_by_llm
    assert json.loads(result.tool_calls[0]["function"]["arguments"]) == {"text": "Buy milk"}

    # Another pick: the early fill is cancelled, never used.
    started.clear()
    release.clear()
    calls.clear()
    jev.tool = "other"
    cancelled = asyncio.Event()

    async def slow_fill(tool, state):
        calls.append(tool["function"]["name"])
        started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    with forward:
        result = await _route(tools, fill=slow_fill, fill_early="note")
    assert [c["function"]["name"] for c in result.tool_calls] == ["other"] and not result.filled_by_llm
    await asyncio.wait_for(cancelled.wait(), 1)

    # Named but asked by questions (no fill needed), or not offered: no early fill.
    calls.clear()
    jev.tool = "other"
    await _route(tools, fill=fill, fill_early="other")
    await _route(tools, fill=fill, fill_early="missing")
    assert calls == []


READ_FIRST_TOOL = _fn("act", "", {
    "goal": {"type": "string"},
    "read_first": {"type": "object", "description": "The app to read first, when named.", "properties": {
        "app": {"type": "string", "description": "Which app."}, "what": {"type": "string", "description": "What."},
    }},
}, ["goal"])


def test_an_optional_object_of_strings_is_asked_whether_it_is_given():
    """ENG-5822: the decisions model says whether read_first is given; its
    fields are text questions where the model reads text, else the fill's."""
    jev = tool_router.compile_tools([READ_FIRST_TOOL], model="jev-test")
    assert jev.questions["act__read_first"]["type"] == "noul"
    assert "act__read_first__app" not in jev.questions
    liquid = tool_router.compile_tools([READ_FIRST_TOOL], model="d1.3")
    assert liquid.questions["act__read_first__app"]["type"] == "text"
    assert liquid.questions["act__read_first__what"]["type"] == "text"


async def test_a_given_object_is_filled_and_an_absent_one_is_not_asked_for(jev):
    jev.tool = "act"
    asked = []

    async def fill(tool, state):
        asked.append(tool["function"]["name"])
        return {"goal": "fill the form", "read_first": {"app": "Terminal", "what": "the name and email"}}

    jev.answers = {"act__read_first": {"type": "noul", "noul": 0.95}}
    result = await _route([READ_FIRST_TOOL], fill=fill)
    assert json.loads(result.tool_calls[0]["function"]["arguments"]) == {
        "goal": "fill the form", "read_first": {"app": "Terminal", "what": "the name and email"},
    }
    # Not given: the fill's read_first (an optional argument) is never taken.
    jev.answers = {"act__read_first": {"type": "noul", "noul": 0.05}}
    result = await _route([READ_FIRST_TOOL], fill=fill)
    assert json.loads(result.tool_calls[0]["function"]["arguments"]) == {"goal": "fill the form"}


async def test_a_given_object_the_fill_cant_complete_makes_no_call(jev):
    jev.tool = "act"

    async def fill(tool, state):
        return {"goal": "fill the form", "read_first": {"app": "Terminal"}}

    jev.answers = {"act__read_first": {"type": "noul", "noul": 0.95}}
    result = await _route([READ_FIRST_TOOL], fill=fill)
    assert result.tool_calls == []


async def test_without_a_filler_free_text_makes_no_call(jev):
    jev.tool = "note"
    result = await _route([_fn("note", "", {"text": {"type": "string"}}, ["text"])])
    assert (result.tool_calls, result.fast_path) == ([], True)


async def test_images_go_only_to_a_model_that_takes_them(jev, monkeypatch):
    image = "data:image/png;base64,iVBORw0KGgo="
    await _route([_fn("a")], images=[image])
    assert "images" not in jev.seen[-1]

    seeing = tool_router.ModelCapabilities(question_types=frozenset({"choice", "noul"}), images=True, max_images=1)
    monkeypatch.setattr(tool_router, "capabilities_for", lambda model: seeing)
    await _route([_fn("a")], images=[image, image])
    assert jev.seen[-1]["images"] == [image]


async def test_one_log_line_per_call_without_values_or_images(jev, caplog, monkeypatch):
    seeing = tool_router.ModelCapabilities(question_types=frozenset({"choice", "noul"}), images=True, max_images=1)
    monkeypatch.setattr(tool_router, "capabilities_for", lambda model: seeing)
    image = "data:image/png;base64," + "QUFB" * 100
    jev.tool = "a"
    with caplog.at_level(logging.INFO, logger=tool_router.__name__):
        await tool_router.route(
            target=TARGET, model="jev-test", tools=[_fn("a")], state={"secret": "Alejandro's number"},
            images=[image], purpose="computer_step",
        )
    [line] = [r for r in caplog.records if getattr(r, "event", "") == "tool_router"]
    assert (line.tools, line.chosen, line.p, line.fast_path, line.images, line.image_bytes, line.purpose) == (
        ["a"], "a", 0.9, False, 1, 300, "computer_step",
    )
    assert line.model == "jev-1.13.0" and isinstance(line.ms, int)
    text = json.dumps({k: str(v) for k, v in vars(line).items()})
    assert "Alejandro" not in text and "QUFB" not in text


# ── the voice call's tools ───────────────────────────────────────────────


def test_step_tools_follow_the_window():
    names = lambda tools: [t["function"]["name"] for t in tools]  # noqa: E731
    assert names(voice_tools.step_tools(CONTROLS, ["contact"])) == ["click", "type", "press_key", "scroll", "done", "ask_person"]
    assert names(voice_tools.step_tools(CONTROLS, [])) == ["click", "press_key", "scroll", "done", "ask_person"]
    assert names(voice_tools.step_tools([], ["contact"])) == ["press_key", "done", "ask_person"]

    compiled = tool_router.compile_tools(voice_tools.step_tools(CONTROLS, ["contact"]), model="jev")
    assert compiled.questions["click__target"]["criteria"] == {
        "c1": "AXTextField 'Search' in Zoom > Contacts, focused",
        "c2": "AXButton 'Call' in Zoom > Contacts > Alejandro",
        "c3": "AXRow 'Alejandro Rivera' (Online) in Zoom > Contacts, disabled",
    }
    # One input name is used as is (no one-option choice).
    assert "type__input" not in compiled.questions
    two = tool_router.compile_tools(voice_tools.step_tools(CONTROLS, ["contact", "message"]), model="jev")
    assert two.questions["type__input"]["criteria"] == {"contact": "contact", "message": "message"}
    assert set(compiled.questions["press_key__key"]["criteria"]) == set(voice_tools.KEYS)
    # Every step argument is a choice on Jev: no LLM fill on a step.
    assert not any(plan.needs_llm for plan in compiled.tools.values())


def test_the_step_state_is_the_clients_shape():
    state = _step_state()
    assert set(state) == {"objective", "app", "window", "controls", "inputs", "last_steps"}
    assert state["controls"][1] == "c2: AXButton 'Call' in Zoom > Contacts > Alejandro"
    assert state["inputs"] == ["contact"]


def test_the_model_reads_the_step_state_under_names_that_say_what_they_are():
    shown = voice_tools.model_state("voice_step", _step_state())
    assert shown == {
        "objective": "Start a Zoom call with Alejandro",
        "screen": "zoom.us - Zoom",
        "controls on screen": _step_state()["controls"],
        "text the app can type, by name (the text itself is never shown)": ["contact"],
        "steps so far, oldest first": ['1. click "Contacts": ok'],
    }
    assert voice_tools.model_state("voice_step", _step_state(last_steps=[]))["steps so far, oldest first"] == ["none yet"]
    assert voice_tools.model_state("voice_intent", INTENT_STATE) is INTENT_STATE


def test_the_step_tools_come_from_the_state():
    tools = voice_tools.tools_for("voice_step", _step_state())
    assert tools == voice_tools.step_tools(CONTROLS, ["contact"])
    no_inputs = voice_tools.tools_for("voice_step", _step_state(inputs=[]))
    assert "type" not in [t["function"]["name"] for t in no_inputs]


def test_the_intent_tools_are_the_architectures():
    assert [t["function"]["name"] for t in voice_tools.tools_for("voice_intent", INTENT_STATE)] == [
        "answer_question", "append_to_objective", "update_objective", "new_objective", "stop_task", "confirm", "end_call",
    ]


def test_switch_to_is_offered_only_to_a_client_that_lists_its_apps():
    """ENG-5822: "switch to Slack", "go back to what I had before"; a client that predates it never gets it."""
    with_apps = voice_tools.tools_for("voice_intent", {**INTENT_STATE, "apps": ["Google Chrome", "Slack"]})
    assert [t["function"]["name"] for t in with_apps] == [
        "answer_question", "append_to_objective", "update_objective", "new_objective", "stop_task", "switch_to",
        "confirm", "end_call",
    ]
    [switch] = [t for t in with_apps if t["function"]["name"] == "switch_to"]
    assert switch["function"]["parameters"]["required"] == ["back"]
    # A client that predates it gets today's choices word for word.
    assert voice_tools.tools_for("voice_intent", INTENT_STATE) == [
        t for t in voice_tools.INTENT_TOOLS if t["function"]["name"] != "switch_to"
    ]
    [stop] = [t for t in with_apps if t["function"]["name"] == "stop_task"]
    assert stop["function"]["description"].endswith("and asks for nothing else.")
    with pytest.raises(voice_tools.ToolSchemaError):
        voice_tools.tools_for("voice_intent", {**INTENT_STATE, "apps": "Slack"})


async def test_decide_answers_switch_to_with_the_app_and_whether_it_is_back(jev):
    jev.tool, jev.p = "switch_to", 0.95
    jev.answers = {"switch_to__back": {"type": "noul", "noul": 0.97}}
    state = {**voice_tools.intent_state(utterance="go back to what I had before", recent=[], task=None,
                                        apps=["Google Chrome", "Slack"])}
    body = (await _decide({"purpose": "voice_intent", "state": state})).json()
    [call] = body["tool_calls"]
    assert call["function"]["name"] == "switch_to" and json.loads(call["function"]["arguments"]) == {"back": True}


@pytest.mark.parametrize(("purpose", "state"), [
    ("voice_step", "a string"),
    ("voice_step", {"controls": []}),
    ("voice_step", {"objective": "o", "controls": ["Search field"]}),
    ("voice_step", {"objective": "o", "controls": ["x1: button"]}),
    ("voice_step", {"objective": "o", "controls": ["c1: a", "c1: b"]}),
    ("voice_step", {"objective": "o", "controls": [f"c{i}: b" for i in range(26)]}),
    ("voice_step", {"objective": "o", "controls": ["c1: " + "x" * 1001]}),
    ("voice_step", {"objective": "o", "inputs": "a"}),
    ("voice_step", {"objective": "o", "inputs": [1]}),
    ("voice_step", {"objective": "o", "last_steps": ["s"] * 10}),
    ("voice_intent", {"utterance": ""}),
    ("voice_intent", {"utterance": "hi", "task": {"not": "text"}}),
    ("voice_intent", {"utterance": "hi", "recent_utterances": "hello"}),
])
def test_a_state_that_isnt_its_purposes_shape_is_refused(purpose, state):
    with pytest.raises(tool_router.ToolSchemaError):
        voice_tools.tools_for(purpose, state)


def test_a_bad_input_name_is_left_out_never_the_whole_step(caplog):
    """A name with a space or a dot, twice, or past MAX_INPUTS: that input is left out and logged."""
    sent = ["terminal session", "log.file", "contact", "contact", "x" * 41, *[f"i{i}" for i in range(9)]]
    assert voice_tools.step_inputs(sent) == ["contact", *[f"i{i}" for i in range(7)]]
    assert "voice_step_bad_inputs" in [getattr(r, "event", "") for r in caplog.records]
    tools = voice_tools.tools_for("voice_step", _step_state(inputs=["terminal session", "contact"]))
    assert tools == voice_tools.step_tools(CONTROLS, ["contact"])
    shown = voice_tools.model_state("voice_step", _step_state(inputs=["log.file"]))
    assert shown["text the app can type, by name (the text itself is never shown)"] == []


# ── POST /api/v1/decide ──────────────────────────────────────────────────


async def _decide(body: dict) -> httpx.Response:
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.post("/api/v1/decide", headers={"X-MindsHub-Authorization": BEARER}, json=body)


def _step_body(**extra):
    """The client's step request: purpose and state, no tools."""
    return {"purpose": "voice_step", "state": _step_state(), **extra}


async def test_decide_answers_a_step_at_this_deployments_own_inference(jev, monkeypatch):
    from cowork.common.settings import app_settings

    monkeypatch.setenv("POD_NAMESPACE", "pr-example-1")
    jev.answers = {"click__target": {"type": "choice", "choice": "c2", "probabilities": {"c2": 0.7}}}

    answered = await _decide(_step_body())

    assert answered.status_code == 200, answered.text
    body = answered.json()
    assert set(body) == {"tool_calls", "ms", "model", "fast_path"}
    [call] = body["tool_calls"]
    assert (call["function"]["name"], json.loads(call["function"]["arguments"])) == ("click", {"target": "c2"})
    [request] = jev.requests
    assert str(request.url) == f"{app_settings.default_turn_minds_api_host()}/v1/decisions"
    assert "pr-example-1" in str(request.url)
    assert request.headers["authorization"] == BEARER
    sent = jev.seen[0]
    assert sent["model"] == "jev-test"
    assert sent["state"] == voice_tools.model_state("voice_step", _step_state())
    expected = tool_router.compile_tools(
        voice_tools.step_tools(CONTROLS, ["contact"]), model="jev-test", **voice_tools.WORDING["voice_step"],
    )
    assert sent["questions"] == expected.questions


async def test_a_step_uses_its_purposes_threshold(jev):
    jev.answers = {"click__target": {"type": "choice", "choice": "c2", "probabilities": {"c2": 0.9}}}
    # "jev-test": Jev's measured step threshold, 0.7.
    jev.p = 0.69
    body = (await _decide(_step_body())).json()
    assert (body["tool_calls"], body["fast_path"]) == ([], True)
    jev.p = 0.7
    assert (await _decide(_step_body())).json()["tool_calls"]


# The caller's model here is "jev-test": Jev's measured intent threshold, 0.6.
@pytest.mark.parametrize(("p", "called"), [(0.59, False), (0.6, True)])
async def test_decide_answers_an_intent_by_purpose_at_its_threshold(jev, p, called):
    jev.tool, jev.p = "stop_task", p
    answered = await _decide({"purpose": "voice_intent", "state": INTENT_STATE})
    assert answered.status_code == 200, answered.text
    assert bool(answered.json()["tool_calls"]) is called
    assert set(jev.seen[0]["questions"]["__tool"]["criteria"]) == {
        "answer_question", "append_to_objective", "update_objective", "new_objective", "stop_task", "confirm",
        "end_call", "none",
    }
    assert jev.seen[0]["state"] == INTENT_STATE


async def test_a_measured_model_uses_its_own_intent_threshold(jev):
    """d1.3 spreads its probabilities: its intent threshold is the eval's 0.7."""
    assert voice_tools.threshold_for("voice_intent", "d1.3-ultra") == 0.7
    assert voice_tools.threshold_for("voice_intent", "jev-latest") == 0.6
    assert voice_tools.threshold_for("voice_step", "jev-1.13.0") == 0.7
    assert voice_tools.threshold_for("voice_intent", "some-new-model") == 0.85
    assert voice_tools.threshold_for("voice_step", "d1.3-ultra") == 0.65
    assert voice_tools.threshold_for("voice_step", "d1.3") == 0.6
    assert voice_tools.threshold_for("voice_intent", "d1.3-ultra") == 0.7
    jev.tool, jev.p = "stop_task", 0.72
    answered = await _decide({"purpose": "voice_intent", "state": INTENT_STATE, "model": "d1.3"})
    assert answered.json()["tool_calls"]
    assert jev.seen[0]["questions"]["__tool"]["instructions"] == voice_tools.WORDING["voice_intent"]["instructions"]
    assert jev.seen[0]["questions"]["__tool"]["criteria"]["none"] == voice_tools.WORDING["voice_intent"]["none"]


async def test_a_named_purpose_with_its_own_tools_is_refused(jev):
    answered = await _decide({**_step_body(), "tools": [_fn("a")]})
    assert answered.status_code == 422
    assert jev.seen == []


async def test_tools_or_a_named_purpose_is_required(jev):
    assert (await _decide({"state": {}})).status_code == 422
    assert (await _decide({"purpose": "objective_rewrite", "state": {}})).status_code == 422


async def test_a_named_purposes_bad_state_is_a_400_before_anything_is_asked(jev):
    answered = await _decide({"purpose": "voice_step", "state": {"objective": "o", "controls": ["nope"]}})
    assert answered.status_code == 400 and answered.json()["detail"]["code"] == "bad_state"
    assert jev.seen == []


async def test_other_callers_send_their_own_tools(jev):
    """The client's objective rewrite: one free-text tool, threshold 0, its own purpose tag."""
    jev.tool = "set_objective"
    rewrite = _fn("set_objective", "The objective rewritten.", {"text": {"type": "string"}}, ["text"])
    answered = await _decide({"tools": [rewrite], "state": {"objective": "o"}, "threshold": 0, "purpose": "objective_rewrite"})
    assert answered.status_code == 200, answered.text
    assert jev.seen[0]["questions"]["__tool"]["criteria"].keys() == {"set_objective", "none"}


async def test_decide_asks_the_callers_own_decisions_model_whatever_the_body_says(jev):
    """No free-form model: the org admin's choice (decision_model_for) is what's asked."""
    await _decide(_step_body(model="jev-preview"))
    assert jev.seen[0]["model"] == "jev-test"


async def test_a_step_without_computer_control_reads_no_screen(jev, computer_on):
    computer_on.allowed = False
    refused = await _decide(_step_body())
    assert refused.status_code == 403 and refused.json()["detail"]["code"] == "computer_unavailable"
    answered = await _decide({"purpose": "voice_intent", "state": INTENT_STATE, "images": [PNG]})
    assert answered.status_code == 200 and "images" not in jev.seen[-1]


async def test_a_target_the_table_doesnt_have_is_unsure_not_a_500(jev, monkeypatch):
    """A model-filled id that isn't in the element table: no act, no call, not a 500."""
    from cowork.api.v1.endpoints import decide as decide_ep

    def bad_target(result, observe):
        raise ValueError("click's target isn't in the element table")

    monkeypatch.setattr(decide_ep, "_act", bad_target)
    jev.tool = "click"
    jev.answers = {"click__target": {"type": "choice", "choice": "c2", "probabilities": {"c2": 0.9}}}
    answered = await _decide({"purpose": "voice_step", "state": {
        "observe": _observe(), "objective": "Open row 2", "inputs": [], "last_steps": []}})
    assert answered.status_code == 200, answered.text
    assert answered.json()["tool_calls"] == [] and answered.json()["act"] is None



async def test_decide_without_a_decisions_model_is_409(jev, monkeypatch):
    _decisions(monkeypatch, available=False)
    answered = await _decide(_step_body())
    assert answered.status_code == 409 and answered.json()["detail"]["code"] == "no_decisions_model"
    assert jev.seen == []


async def test_decide_under_zdr_is_403(jev, monkeypatch):
    _decisions(monkeypatch, zdr_on=True)
    answered = await _decide(_step_body())
    assert answered.status_code == 403 and answered.json()["detail"]["code"] == "zdr_restricted"
    assert jev.seen == []


async def test_decide_refuses_tools_it_cant_ask_about(jev):
    answered = await _decide({"tools": [_fn("none")], "state": {}})
    assert answered.status_code == 400 and answered.json()["detail"]["code"] == "bad_tools"


@pytest.mark.parametrize("body", [
    {"tools": [], "state": {}},
    {"tools": [_fn(f"t{i}") for i in range(tool_router.MAX_TOOLS + 1)], "state": {}},
    {"tools": [_fn("a")], "state": {"x": "y" * 40_000}},
    {"tools": [_fn("a")], "state": {}, "images": ["https://example.com/a.png"]},
    {"tools": [_fn("a")], "state": {}, "images": ["data:image/png;base64,AA"] * 5},
    {"tools": [_fn("a")], "state": {}, "threshold": 1.5},
    {"tools": [_fn("a")], "state": {}, "timeout_seconds": 30},
    {"tools": [_fn("a")], "state": {}, "purpose": "Not A Tag"},
])
async def test_decide_bounds_its_request(jev, body):
    assert (await _decide(body)).status_code == 422


# ── operate_computer on the operator ─────────────────────────────────────


@pytest.fixture
def inference(monkeypatch):
    seen: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "Done."}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(operator, "_http_client", lambda: client)
    monkeypatch.setenv("POD_NAMESPACE", "pr-cowork-1")
    return seen


@pytest.fixture(autouse=True)
def zdr_off(monkeypatch):
    from cowork.api.v1.endpoints import voice as voice_ep

    async def _zdr_state(*, bearer_token, org_id, user_id):
        return voice_ep.ZdrState.OFF

    monkeypatch.setattr(voice_ep, "zdr_state", _zdr_state)


async def _offered(capabilities: list[str], inference) -> list[str]:
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        answered = await client.post("/api/v1/voice/operate", headers={"X-MindsHub-Authorization": BEARER}, json={
            "messages": [{"role": "assistant", "content": "Hi"}], "capabilities": capabilities,
        })
    assert answered.status_code == 200, answered.text
    return [t["function"]["name"] for t in json.loads(inference[-1].content)["tools"]]


def _computer(monkeypatch, reason):
    """``computer.computer_reason`` answering *reason* (None: the Mac can be operated)."""
    from cowork.services import computer

    async def computer_reason(user, *, read_zdr, agent=True):
        assert agent is False  # voice steps don't run in anton
        return reason, None

    monkeypatch.setattr(computer, "computer_reason", computer_reason)


@pytest.mark.parametrize(("available", "zdr_on", "reason", "offered"), [
    (True, False, None, True),
    (True, False, "disabled", False),
    (True, False, "not_registered", False),
    (True, False, "not_desktop", False),
    (True, False, "org_disabled", False),
    (False, False, None, False),
    (True, True, None, False),
])
async def test_operate_computer_is_offered_with_computer_control_a_bridge_and_a_decisions_model(
    inference, monkeypatch, available, zdr_on, reason, offered,
):
    """ENG-5748's gate, not the client's word: computer_control_enabled and a
    registered helper bridge (``computer.computer_reason``), and a decisions
    model to run the steps."""
    _decisions(monkeypatch, available, zdr_on=zdr_on)
    _computer(monkeypatch, reason)
    names = await _offered(["open_app"], inference)
    assert ("operate_computer" in names) is offered
    assert "open_app" in names


async def test_a_client_naming_operate_computer_doesnt_get_it(inference, monkeypatch):
    _decisions(monkeypatch)
    _computer(monkeypatch, "disabled")
    assert "operate_computer" not in await _offered(["operate_computer", "open_app"], inference)


def test_the_operate_computer_tool():
    [tool] = [t["function"] for t in operator.DESKTOP_TOOLS if t["function"]["name"] == "operate_computer"]
    params = tool["parameters"]
    # inputs is required (ENG-5770): a name to go to is typed from it.
    assert params["required"] == ["goal", "inputs"]
    # read_first (ENG-5822): the app to read before acting, optional; submit: Return after inputs.text, optional.
    assert set(params["properties"]) == {"goal", "app", "inputs", "read_first", "submit"}
    assert set(params["properties"]["read_first"]["properties"]) == {"app", "what"}
    assert '{"channel": "Daily Stats"}' in tool["description"]


# ── the caller's configured decisions model drives every decision (ENG-5770) ──


def _settings_model(monkeypatch, model: str, *, base_url="https://api.mindshub.ai/v1", api_key="k"):
    """The caller's settings resolve to *model* (``quick_edit.decisions_to_ask``)."""
    from cowork.services import quick_edit
    from cowork.services.quick_edit import Decisions

    async def decisions_for_scope(anton, scope):
        return None, Decisions(True, model=model, base_url=base_url, api_key=api_key)

    async def zdr_blocks(decisions, **kwargs):
        return False

    monkeypatch.setattr(quick_edit, "decisions_for_scope", decisions_for_scope)
    monkeypatch.setattr(quick_edit, "zdr_blocks", zdr_blocks)


PNG = "data:image/png;base64,iVBORw0KGgo="


@pytest.mark.parametrize(("model", "text", "images"), [("jev-1.13.0", False, False), ("d1.3", True, True)])
async def test_decide_asks_the_settings_model_with_its_capabilities(jev, monkeypatch, model, text, images):
    _settings_model(monkeypatch, model)

    await _decide({"purpose": "voice_intent", "state": INTENT_STATE})
    await _decide(_step_body(images=[PNG]))

    intent, step = jev.seen
    assert intent["model"] == step["model"] == model
    # Free text is asked only of a model that writes it; Jev's is text-only choices.
    assert ("append_to_objective__text" in intent["questions"]) is text
    assert ("images" in step) is images


@pytest.mark.parametrize(("model", "purpose", "threshold"), [
    ("jev-1.13.0", "voice_intent", 0.6), ("jev-1.13.0", "voice_step", 0.7),
    ("d1.3", "voice_intent", 0.7), ("d1.3-ultra", "voice_step", 0.65), ("a-new-model", "voice_step", 0.6),
])
async def test_decide_uses_the_settings_models_threshold(jev, monkeypatch, model, purpose, threshold):
    _settings_model(monkeypatch, model)
    jev.tool = "stop_task" if purpose == "voice_intent" else "click"
    jev.answers = {"click__target": {"type": "choice", "choice": "c2", "probabilities": {"c2": 0.99}}}
    body = {"purpose": purpose, "state": INTENT_STATE} if purpose == "voice_intent" else _step_body()
    jev.p = round(threshold - 0.01, 2)
    assert (await _decide(body)).json()["tool_calls"] == []
    jev.p = threshold
    assert (await _decide(body)).json()["tool_calls"]


async def test_an_organizations_own_decision_model_is_asked_at_its_own_url(jev, monkeypatch):
    _settings_model(monkeypatch, "our-router", base_url="https://decide.example.com/v1/decisions", api_key="own-key")

    await _decide(_step_body())

    [request] = jev.requests
    assert str(request.url) == "https://decide.example.com/v1/decisions"
    assert request.headers["authorization"] == "Bearer own-key"
    assert jev.seen[0]["model"] == "our-router"


def test_no_model_is_named_in_the_decision_paths():
    """The model always comes from the caller's settings; only capability
    families and measured thresholds name model prefixes."""
    import inspect

    from cowork.api.v1.endpoints import decide, voice
    from cowork.services import voice_operator

    for module in (decide, voice, voice_operator):
        source = inspect.getsource(module)
        assert '"jev' not in source and '"d1.' not in source, module.__name__


# ── the step loop on the computer helper's observe / act (ENG-5748 contract) ──

CONTRACT = Path(__file__).parent / "fixtures" / "computer_contract"


def _observe(name: str = "observe.json") -> dict:
    return json.loads((CONTRACT / name).read_text())


def test_a_steps_state_comes_from_the_helpers_element_table():
    observe = _observe()
    observe["elements"]["items"][1]["secure"] = True
    state = voice_tools.step_state_from_observe(objective="Find the invoice", observe=observe, inputs=["query"], steps=[])

    assert state["app"] == "Mail"
    assert state["controls"][0] == "c1: button 'Send' in New Message > Toolbar"
    assert state["controls"][1] == "c2: textfield 'To' in New Message"  # a secure field's value is never read
    assert state["controls"][2] == "c3: searchfield 'Search' in Inbox > Toolbar"
    # It is the state /decide takes for voice_step.
    names = [t["function"]["name"] for t in voice_tools.tools_for("voice_step", state)]
    assert names == ["click", "type", "press_key", "scroll", "done", "ask_person"]
    assert "jpeg_b64" not in json.dumps(state)


@pytest.mark.parametrize(("name", "arguments", "command"), [
    ("click", {"target": "c1"}, {"op": "el_press", "n": 1}),
    ("type", {"target": "c3", "input": "query"}, {"op": "el_type", "n": 3, "text": "invoice"}),
    ("press_key", {"key": "return"}, {"op": "press", "keys": ["return"]}),
    # The table's x / y are the element's centre.
    ("scroll", {"target": "c3", "direction": "down"}, {"op": "scroll", "x": 1100, "y": 40, "dx": 0, "dy": 400}),
])
def test_a_picked_step_is_the_helpers_act_request(name, arguments, command):
    body = voice_tools.act_request(name, arguments, observe=_observe(), input_text={"query": "invoice"})
    assert body == {"frame_seq": 42, "table_id": "t42", "commands": [command]}
    # Every op is one the contract's act request uses.
    ops = {c["op"] for c in json.loads((CONTRACT / "act-request.json").read_text())["commands"]}
    assert command["op"] in ops


def test_done_and_ask_person_act_on_nothing_and_an_unknown_target_is_refused():
    assert voice_tools.act_request("done", {}, observe=_observe(), input_text={}) is None
    assert voice_tools.act_request("ask_person", {}, observe=_observe(), input_text={}) is None
    with pytest.raises(ValueError):
        voice_tools.act_request("click", {"target": "c9"}, observe=_observe(), input_text={})


def test_an_elements_only_observe_is_a_step_and_acts_on_its_own_frame():
    """Contract v1.1 ``frame: false``: the table alone, no picture; /act maps its seq."""
    observe = _observe("observe-elements-only.json")
    state = voice_tools.step_state_from_observe(objective="Mute the sound", observe=observe, inputs=[], steps=[])
    assert state["app"] == observe["elements"]["app"]
    assert len(state["controls"]) == len(observe["elements"]["items"])
    assert all(line.startswith("c") for line in state["controls"])
    n = observe["elements"]["items"][0]["n"]
    body = voice_tools.act_request("click", {"target": f"c{n}"}, observe=observe, input_text={})
    assert body == {"frame_seq": observe["frame"]["seq"], "table_id": observe["elements"]["table_id"],
                    "commands": [{"op": "el_press", "n": n}]}


def test_a_window_frame_without_elements_is_a_step_with_no_controls():
    """Contract v1.1 ``window: true, elements: false``: the window's picture alone (the step's frame)."""
    observe = _observe("observe-window.json")
    state = voice_tools.step_state_from_observe(objective="Mute the sound", observe=observe, inputs=[], steps=[])
    assert state["app"] == "System Settings" and state["controls"] == []
    assert [t["function"]["name"] for t in voice_tools.tools_for("voice_step", state)] == ["press_key", "done", "ask_person"]
    assert max(observe["frame"]["width"], observe["frame"]["height"]) <= 768


def test_a_typed_input_is_named_for_the_client_to_fill():
    body = voice_tools.act_request("type", {"target": "c3", "input": "query"}, observe=_observe())
    assert body["commands"] == [{"op": "el_type", "n": 3, "input": "query"}]


# ── which 25 controls a step sees (the client's ranking, now the server's) ──


def _item(n, name, role="button", path="", **extra):
    return {"n": n, "role": role, "name": name, "value": None, "enabled": True, "path": path,
            "x": 10, "y": 10, "w": 10, "h": 10, "secure": False, **extra}


def test_the_cut_keeps_25_with_the_objectives_words_and_no_container_over_a_third():
    sidebar = [_item(i, f"Pane {i}", "row", "Sidebar") for i in range(1, 41)]
    pane = [_item(100 + i, f"Option {i}", "checkbox", "Sound > Output") for i in range(1, 6)]
    pane.append(_item(200, "Mute", "checkbox", "Sound > Output"))
    cut = voice_tools.candidates_from_observe({"items": [*sidebar, *pane]}, "Mute the sound")
    ids = [c["id"] for c in cut]
    assert len(cut) == voice_tools.MAX_CONTROLS
    assert "c200" in ids  # shares the objective's words
    assert sum(1 for c in cut if c["path"] == "Sidebar") < 40  # the pane gets its turns
    assert all(f"c{100 + i}" in ids for i in range(1, 6))
    assert ids == sorted(ids, key=lambda i: [*map(lambda c: c["n"], sidebar + pane)].index(int(i[1:])))


def test_the_cut_drops_unlabelled_controls_but_not_fields_and_reads_each_once():
    items = [_item(1, ""), _item(2, "", "searchfield"), _item(3, "OK"), _item(4, "OK"),
             _item(5, "Password", "securetextfield", value="hunter2"), _item(6, "Code", "textfield", secure=True, value="1234")]
    cut = voice_tools.candidates_from_observe({"items": items})
    assert [c["id"] for c in cut] == ["c2", "c3", "c5", "c6"]
    assert all(c["value"] is None for c in cut)


def test_the_focused_control_is_kept_first():
    items = [_item(i, f"Row {i}", "row", "List") for i in range(1, 40)] + [_item(99, "Name", "textfield", "Form", focused=True)]
    cut = voice_tools.candidates_from_observe({"items": items}, "zzz")
    assert "c99" in [c["id"] for c in cut]


@pytest.mark.parametrize(("word", "stemmed"), [
    ("notifications", "notification"), ("muted", "mut"), ("mute", "mut"), ("libraries", "library"),
    ("boxes", "box"), ("running", "runn"), ("class", "class"),
])
def test_stems_match_the_clients(word, stemmed):
    assert voice_tools.stem(word) == stemmed


def test_synonyms_name_a_controls_place():
    assert {"mut", "sound"} <= voice_tools.hint_words("Mute it")
    assert voice_tools.relevance("Output volume Sound", voice_tools.hint_words("mute")) == 1


# ── /decide on the helper's observe answer ───────────────────────────────


async def test_decide_takes_the_helpers_observe_and_answers_the_act(jev):
    observe = _observe()
    jev.tool = "type"
    jev.answers = {
        "type__target": {"type": "choice", "choice": "c3", "probabilities": {"c3": 0.95}},
        "type__input": {"type": "choice", "choice": "query", "probabilities": {"query": 0.95}},
    }
    answered = await _decide({"purpose": "voice_step", "images": [PNG], "state": {
        "observe": observe, "objective": "Find the invoice", "inputs": ["query"], "last_steps": [],
    }})

    assert answered.status_code == 200, answered.text
    body = answered.json()
    assert body["act"] == {"frame_seq": 42, "table_id": "t42", "commands": [{"op": "el_type", "n": 3, "input": "query"}]}
    [call] = body["tool_calls"]
    assert call["function"]["name"] == "type"
    sent = jev.seen[0]
    assert sent["state"]["controls on screen"][2] == "c3: searchfield 'Search' in Inbox > Toolbar"
    # The observe answer's picture is never forwarded in the state.
    assert "jpeg_b64" not in json.dumps(sent["state"]) and "/9j/" not in json.dumps(sent["state"])


async def test_an_observe_step_without_a_sure_call_has_no_act(jev):
    jev.tool, jev.p = "click", 0.2
    jev.answers = {"click__target": {"type": "choice", "choice": "c1", "probabilities": {"c1": 0.9}}}
    body = (await _decide({"purpose": "voice_step", "state": {
        "observe": _observe(), "objective": "Send it", "inputs": [], "last_steps": []}})).json()
    assert body["tool_calls"] == [] and body["act"] is None


async def test_a_bad_observe_state_is_a_400(jev):
    answered = await _decide({"purpose": "voice_step", "state": {"observe": "nope", "objective": "x"}})
    assert answered.status_code == 400 and answered.json()["detail"]["code"] == "bad_state"
    assert jev.seen == []


async def test_a_large_element_table_is_taken_and_cut(jev):
    items = [_item(i, f"Row {i}", "row", "List") for i in range(1, 1500)]
    observe = {**_observe(), "elements": {"table_id": "t9", "app": "Finder", "items": items}}
    jev.tool = "done"
    answered = await _decide({"purpose": "voice_step", "state": {
        "observe": observe, "objective": "Open row 7", "inputs": [], "last_steps": []}})
    assert answered.status_code == 200, answered.text
    assert len(jev.seen[0]["state"]["controls on screen"]) == voice_tools.MAX_CONTROLS


async def test_a_big_page_with_long_labels_and_four_digit_ids_is_taken(jev):
    """Thousands of elements and paragraph-long labels: still a step, never 400 bad_state."""
    items = [_item(i, f"Row {i} " + "word " * 300, "row", "List") for i in range(1000, 1200)]
    observe = {**_observe(), "elements": {"table_id": "t9", "app": "Safari", "items": items}}
    jev.tool = "done"
    answered = await _decide({"purpose": "voice_step", "state": {
        "observe": observe, "objective": "Open row 1007", "inputs": [], "last_steps": []}})
    assert answered.status_code == 200, answered.text
    lines = jev.seen[0]["state"]["controls on screen"]
    assert all(len(line) <= voice_tools.MAX_CONTROL_CHARS for line in lines)
    assert any(line.startswith("c1007:") for line in lines)


@pytest.mark.parametrize("stopped", [True, {"reason": "person", "at": 1734500000}, None])
async def test_an_observe_answer_reporting_a_pending_stop_is_read_like_any_other(jev, stopped):
    """Contract v1.3: an /observe asked with keep_stop reports a pending stop in
    ``stopped``. The server reads answers only; the field changes nothing here."""
    jev.tool = "click"
    jev.answers = {"click__target": {"type": "choice", "choice": "c2", "probabilities": {"c2": 0.9}}}
    answered = await _decide({"purpose": "voice_step", "state": {
        "observe": {**_observe(), "stopped": stopped}, "objective": "Open row 2", "inputs": [], "last_steps": []}})
    assert answered.status_code == 200, answered.text
    assert answered.json()["act"]["commands"] == voice_tools.act_request(
        "click", {"target": "c2"}, observe=_observe())["commands"]


# ── reading tasks, browser tabs and keys (the owner's retest) ─────────────


@pytest.fixture
def reader(monkeypatch):
    """The operator's model reading a window out: answers ``read_out`` with ``args``; ``seen`` holds the requests."""
    from types import SimpleNamespace

    state = SimpleNamespace(seen=[], args={
        "items": [{"from": "Ana", "gist": "Q3 numbers are in"}, {"from": "Ben", "gist": "lunch at 1?"}],
        "summary": "Ana says the Q3 numbers are in, and Ben asks about lunch at one.",
    })

    async def handler(request: httpx.Request) -> httpx.Response:
        state.seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "", "tool_calls": [
            {"id": "r1", "type": "function", "function": {"name": "read_out", "arguments": json.dumps(state.args)}},
        ]}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(operator, "_http_client", lambda: client)
    return state


def _reading_observe() -> dict:
    observe = _observe()
    observe["elements"]["items"] += [
        {"n": 7, "role": "row", "name": "Ana — Q3 numbers are in", "value": "unread", "enabled": True, "x": 400,
         "y": 300, "w": 300, "h": 40, "secure": False, "path": "Inbox > Messages"},
        {"n": 8, "role": "textfield", "name": "Password", "value": "hunter2", "enabled": True, "x": 1, "y": 1, "w": 1,
         "h": 1, "secure": True, "path": "Inbox"},
    ]
    return observe


@pytest.mark.parametrize("tool", ["read", "done"])
async def test_a_reading_task_ends_with_what_it_read(jev, reader, tool):
    jev.tool = tool
    answered = await _decide({"purpose": "voice_step", "state": {
        "observe": _reading_observe(), "objective": "Read my latest unread emails", "inputs": [], "last_steps": [],
    }})
    assert answered.status_code == 200, answered.text
    body = answered.json()
    assert [c["function"]["name"] for c in body["tool_calls"]] == [tool] and body["act"] is None
    assert body["result"] == {
        "summary": "Ana says the Q3 numbers are in, and Ben asks about lunch at one.",
        "items": [{"from": "Ana", "gist": "Q3 numbers are in"}, {"from": "Ben", "gist": "lunch at 1?"}],
    }
    [asked] = reader.seen
    window = json.loads(asked["messages"][1]["content"])
    assert window["objective"] == "Read my latest unread emails"
    assert "row 'Ana — Q3 numbers are in' (unread) in Inbox \u203a Messages" in window["the window's text"]
    text = json.dumps(asked)
    assert "hunter2" not in text and "Password" not in text
    assert asked["tool_choice"]["function"]["name"] == "read_out"


async def test_done_on_a_task_that_reads_nothing_has_no_result(jev, reader):
    jev.tool = "done"
    body = (await _decide({"purpose": "voice_step", "state": {
        "observe": _observe(), "objective": "Find the invoice", "inputs": [], "last_steps": []}})).json()
    assert "result" not in body and reader.seen == []


async def test_a_read_the_model_cant_make_is_a_null_result(jev, reader):
    jev.tool = "read"
    reader.args = {"items": "nope", "summary": ""}
    body = (await _decide({"purpose": "voice_step", "state": {
        "observe": _reading_observe(), "objective": "Check my Slack messages", "inputs": [], "last_steps": []}})).json()
    assert body["result"] is None


def test_read_is_offered_only_for_an_objective_that_asks_for_content():
    names = lambda objective: [t["function"]["name"] for t in voice_tools.tools_for("voice_step", _step_state(objective=objective))]  # noqa: E731
    assert "read" in names("Read my latest unread Slack messages")
    assert "read" in names("check what's new in my email")
    assert "read" not in names("Start a Zoom call with Alejandro")


TABS = [
    {"window": 1, "tab": 1, "title": "Q3 plan - Google Docs", "active": True},
    {"window": 1, "tab": 2, "title": "Inbox (3) - Gmail"},
    {"window": 2, "tab": 1, "title": "general | Slack"},
]


def test_a_browsers_tabs_are_offered_by_title_and_list_tabs_only_without_them():
    with_tabs = voice_tools.tools_for("voice_step", _step_state(app="Google Chrome", tabs=TABS))
    [switch] = [t for t in with_tabs if t["function"]["name"] == "switch_tab"]
    choices = switch["function"]["parameters"]["properties"]["tab"]["oneOf"]
    assert [c["const"] for c in choices] == ["t1.1", "t1.2", "t2.1"]
    assert choices[1]["description"] == "tab 'Inbox (3) - Gmail' in window 1"
    assert "list_tabs" not in [t["function"]["name"] for t in with_tabs]
    browser = [t["function"]["name"] for t in voice_tools.tools_for("voice_step", _step_state(app="Safari"))]
    assert "list_tabs" in browser and "switch_tab" not in browser
    assert "list_tabs" not in [t["function"]["name"] for t in voice_tools.tools_for("voice_step", _step_state())]


async def test_the_decisions_model_picks_the_tab_and_the_client_gets_its_window_and_index(jev):
    jev.tool = "switch_tab"
    jev.answers = {"switch_tab__tab": {"type": "choice", "choice": "t1.2", "probabilities": {"t1.2": 0.95}}}
    body = (await _decide({"purpose": "voice_step", "state": {
        "observe": _observe(), "objective": "Find the tab for my email", "inputs": [], "last_steps": [], "tabs": TABS,
    }})).json()
    [call] = body["tool_calls"]
    assert call["function"]["name"] == "switch_tab"
    assert json.loads(call["function"]["arguments"]) == {"window": 1, "tab": 2}
    assert body["act"] is None
    assert "tab 'Inbox (3) - Gmail' in window 1" in json.dumps(jev.seen[0]["state"])


async def test_a_tab_that_isnt_listed_is_no_call(jev, monkeypatch):
    jev.tool = "switch_tab"
    jev.answers = {"switch_tab__tab": {"type": "choice", "choice": "t1.2", "probabilities": {"t1.2": 0.95}}}
    monkeypatch.setattr(voice_tools, "_TAB_ID", __import__("re").compile(r"^never$"))
    body = (await _decide({"purpose": "voice_step", "state": {
        "observe": _observe(), "objective": "Find the tab for my email", "inputs": [], "last_steps": [], "tabs": TABS,
    }})).json()
    assert body["tool_calls"] == [] and body["act"] is None


# ── switch_app: a task that moves between apps (ENG-5822) ────────────────

APPS = ["Google Chrome", "Terminal", "Slack", "Notes", "Contacts", "Finder", "Microsoft Edge"]


@pytest.mark.parametrize(("objective", "front", "offered"), [
    ("Open the Terminal app.", "Google Chrome", ["Terminal"]),
    ("Read the name and email in the terminal, then fill the form in Chrome", "Google Chrome", ["Terminal"]),
    ("Fill the form in my browser with the details from the terminal", "Terminal", ["Google Chrome", "Microsoft Edge"]),
    # Nothing points at another app: no switch_app at all.
    ("Start a Zoom call with Alejandro", "zoom.us", []),
    # The app it names is the one in front.
    ("Open the Terminal app.", "Terminal", []),
])
def test_switch_app_offers_the_apps_the_objective_points_at_but_never_the_one_in_front(objective, front, offered):
    assert voice_tools.switch_targets(objective, front, APPS) == offered
    tools = voice_tools.tools_for("voice_step", _step_state(objective=objective, app=front, apps=APPS))
    switch = [t for t in tools if t["function"]["name"] == "switch_app"]
    if offered:
        assert [c["const"] for c in switch[0]["function"]["parameters"]["properties"]["app"]["oneOf"]] == offered
        assert "use when the objective needs an app other than the one in front" in switch[0]["function"]["description"]
    else:
        assert switch == []


def test_switch_app_matches_a_pcs_apps_as_open_app_does():
    pc = ["Microsoft Edge", "Windows Terminal", "File Explorer", "Notepad"]
    assert voice_tools.switch_targets("Open my terminal on my computer", "Microsoft Edge", pc) == ["Windows Terminal"]
    assert voice_tools.switch_targets("go back to my browser", "Windows Terminal", pc) == ["Microsoft Edge"]


def test_a_step_with_no_apps_listed_offers_no_switch_and_a_bad_list_is_refused():
    names = [t["function"]["name"] for t in voice_tools.tools_for("voice_step", _step_state(objective="Open the Terminal app."))]
    assert "switch_app" not in names
    with pytest.raises(voice_tools.ToolSchemaError):
        voice_tools.tools_for("voice_step", _step_state(apps="Terminal"))


async def test_the_decisions_model_picks_the_app_to_switch_to_and_nothing_is_acted(jev):
    jev.tool = "switch_app"
    jev.answers = {"switch_app__app": {"type": "choice", "choice": "Google Chrome", "probabilities": {"Google Chrome": 0.9}}}
    observe = _observe()
    observe["elements"]["app"] = "Terminal"
    body = (await _decide({"purpose": "voice_step", "state": {
        "observe": observe, "objective": "Fill the form in my browser with the details from the terminal",
        "inputs": [], "last_steps": ['1. read "Terminal": found name, email'], "apps": APPS,
    }})).json()
    [call] = body["tool_calls"]
    assert call["function"]["name"] == "switch_app"
    assert json.loads(call["function"]["arguments"]) == {"app": "Google Chrome"}
    assert body["act"] is None
    # Asked as switch_tab's tab is: one choice among the listed apps.
    asked = jev.seen[0]["questions"]["switch_app__app"]
    assert asked["type"] == "choice" and set(asked["criteria"]) == {"Google Chrome", "Microsoft Edge"}
    assert "A task may move between apps" in json.dumps(jev.seen[0])


async def test_one_app_to_switch_to_is_taken_without_a_question(jev):
    jev.tool = "switch_app"
    observe = _observe()
    observe["elements"]["app"] = "Google Chrome"
    body = (await _decide({"purpose": "voice_step", "state": {
        "observe": observe, "objective": "Open the Terminal app.", "inputs": [], "last_steps": [], "apps": APPS,
    }})).json()
    [call] = body["tool_calls"]
    assert json.loads(call["function"]["arguments"]) == {"app": "Terminal"}
    assert "switch_app__app" not in jev.seen[0]["questions"]


def test_the_step_wording_says_a_task_may_move_between_apps_only_when_it_can():
    before = (
        "You operate an app on a person's computer, one step at a time, through its accessibility controls. "
        "Which one of these is the single next step toward the objective, given the steps so far and the "
        "controls on screen now?"
    )
    plain = voice_tools.tools_for("voice_step", _step_state())
    assert voice_tools.router_options("voice_step", "d1.3", plain)["instructions"] == before
    moving = voice_tools.tools_for("voice_step", _step_state(objective="Open the Terminal app.", app="Google Chrome", apps=APPS))
    said = voice_tools.router_options("voice_step", "d1.3", moving)["instructions"]
    assert said.startswith(before + " ") and '"the terminal", "my browser"' in said and "switches to it first" in said


@pytest.mark.parametrize(("key", "keys"), [
    ("cmd+1", ["cmd", "1"]), ("cmd+9", ["cmd", "9"]), ("cmd+opt+left", ["cmd", "alt", "left"]),
    ("cmd+opt+right", ["cmd", "alt", "right"]), ("cmd+l", ["cmd", "l"]), ("cmd+f", ["cmd", "f"]),
    ("cmd+k", ["cmd", "k"]), ("cmd+p", ["cmd", "p"]),
    ("pagedown", ["pagedown"]), ("pageup", ["pageup"]), ("space", ["space"]),
])
def test_the_new_keys_press_as_the_helper_takes_them(key, keys):
    assert key in voice_tools.KEYS
    act = voice_tools.act_request("press_key", {"key": key}, observe=_observe())
    assert act["commands"] == [{"op": "press", "keys": keys}]


@pytest.mark.parametrize("key", ["cmd+q", "cmd+w", "delete", "cmd+backspace", "cmd+shift+q", "cmd+e"])
def test_any_other_key_is_refused(key):
    assert key not in voice_tools.KEYS
    with pytest.raises(ValueError):
        voice_tools.act_request("press_key", {"key": key}, observe=_observe())


# ── contract v1.5: the helper's text read, and tabs with their host ──────


def _with_text(lines: list[dict], cut: bool = False) -> dict:
    observe = _reading_observe()
    observe["elements"]["text"] = {"lines": lines, "cut": cut}
    return observe


def test_a_read_takes_the_helpers_text_first_with_where_each_line_sits():
    observe = _with_text([
        {"text": "Ana Ruiz  2:14 PM", "path": "Slack > general"},
        {"text": "The Q3 numbers are in, and the churn chart needs a second look before Friday.", "path": "Slack > general"},
        {"text": "hunter2", "path": "Slack"},  # equal to a secure field's value: never read
        {"text": "   ", "path": "Slack"}, "junk", {"path": "no text"},
    ])
    lines = voice_tools.readable_lines(observe)
    assert lines == [
        "Ana Ruiz 2:14 PM (in Slack > general)",
        "The Q3 numbers are in, and the churn chart needs a second look before Friday. (in Slack > general)",
    ]


def test_without_text_the_read_falls_back_to_the_element_table():
    for observe in (_reading_observe(), _with_text([])):
        lines = voice_tools.readable_lines(observe)
        assert any("Ana — Q3 numbers are in" in line for line in lines)
        assert not any("hunter2" in line or "Password" in line for line in lines)


def test_a_text_read_keeps_to_250_lines_300_a_line_and_6000_in_all():
    many = voice_tools.readable_lines(_with_text([{"text": f"line {n}", "path": ""} for n in range(400)]))
    assert len(many) == 250
    long = voice_tools.readable_lines(_with_text([{"text": "x" * 1000, "path": "Mail"} for _ in range(40)]))
    assert all(len(line) <= 300 for line in long) and sum(map(len, long)) <= 6000 and len(long) == 20


async def test_decide_reads_out_the_helpers_text_and_never_steps_on_it(jev, reader):
    jev.tool = "read"
    observe = _with_text([{"text": "Ben: lunch at 1?", "path": "Slack > random"}])
    body = (await _decide({"purpose": "voice_step", "state": {
        "observe": observe, "objective": "Read my latest unread Slack messages", "inputs": [], "last_steps": []}})).json()
    assert body["result"]["summary"]
    window = json.loads(reader.seen[0]["messages"][1]["content"])["the window's text"]
    assert window == ["Ben: lunch at 1? (in Slack › random)"]
    # The step's own question reads the controls, never the text.
    assert "lunch" not in json.dumps(jev.seen[0]["state"])


def test_the_contract_fixtures_tolerate_a_text_read():
    observe = _observe("observe-elements-only.json")
    observe["elements"]["text"] = {"lines": [{"text": "Sound", "path": "System Settings"}], "cut": True}
    state, kept = voice_tools.observe_step_state({"observe": observe, "objective": "Mute the sound"})
    assert state["controls"] and kept is observe


HOSTED_TABS = [
    {"window": 1, "tab": 1, "title": "Q3 plan", "active": True, "host": "docs.google.com"},
    {"window": 1, "tab": 2, "title": "Inbox", "host": "mail.google.com"},
    {"id": "t2.4", "title": "Inbox", "host": "outlook.office.com"},
    {"window": 1, "tab": 3, "title": "Bad host", "host": "evil.com/</x>"},
]


def test_a_tabs_host_is_in_the_router_question_and_ids_are_read_too():
    state = _step_state(app="Google Chrome", tabs=HOSTED_TABS, objective="Find the tab for my email")
    [switch] = [t for t in voice_tools.tools_for("voice_step", state) if t["function"]["name"] == "switch_tab"]
    choices = {c["const"]: c["description"] for c in switch["function"]["parameters"]["properties"]["tab"]["oneOf"]}
    assert choices == {
        "t1.1": "tab 'Q3 plan' (docs.google.com) in window 1, active",
        "t1.2": "tab 'Inbox' (mail.google.com) in window 1",
        "t2.4": "tab 'Inbox' (outlook.office.com) in window 2",
        "t1.3": "tab 'Bad host' in window 1",
    }
    asked = voice_tools.model_state("voice_step", state)["the browser's open tabs"]
    assert "tab 'Inbox' (mail.google.com) in window 1" in asked


@pytest.mark.parametrize(("arguments", "finished"), [
    ({"tab": "t1.2"}, {"window": 1, "tab": 2}),
    ({"window": 2, "tab": 4}, {"window": 2, "tab": 4}),
])
def test_switch_tab_takes_an_id_or_a_window_and_tab(arguments, finished):
    assert voice_tools.finish_call("switch_tab", arguments) == finished


@pytest.mark.parametrize("arguments", [{"tab": "nope"}, {"window": True, "tab": 2}, {"window": "1", "tab": "2"}, {}])
def test_any_other_switch_tab_is_refused(arguments):
    with pytest.raises(ValueError):
        voice_tools.finish_call("switch_tab", arguments)


def test_press_key_points_a_go_to_at_the_apps_quick_switcher():
    """ENG-5770: Slack's sidebar rows ignore an accessibility press; its quick
    switcher (cmd+k) is the reliable way to a channel, VS Code's is cmd+p."""
    [press] = [t["function"] for t in voice_tools.step_tools(CONTROLS, ["channel"]) if t["function"]["name"] == "press_key"]
    assert {"cmd+k", "cmd+p"} <= set(press["parameters"]["properties"]["key"]["enum"])
    assert "cmd+e" not in press["parameters"]["properties"]["key"]["enum"]
    assert "use the app's quick switcher rather than a sidebar: cmd+k in Slack or Discord, cmd+p in VS Code" in press["description"]


# ── typing at a terminal's prompt, the clipboard, a browser's keys (cowork #2086) ──

_OBSERVE = {
    "frame": {"seq": 4},
    "elements": {"table_id": "t4", "app": "Terminal", "items": [
        {"n": 1, "role": "terminal", "name": "Terminal output", "enabled": True, "x": 10, "y": 10},
        {"n": 2, "role": "textfield", "name": "Email", "enabled": True, "x": 20, "y": 20},
    ]},
}


def _names(tools: list[dict]) -> list[str]:
    return [t["function"]["name"] for t in tools]


def test_a_client_that_cant_says_nothing_new_and_one_that_can_gets_keyboard_and_clipboard():
    before = voice_tools.step_tools([("c1", "terminal")], ["command"])
    assert voice_tools.COPY not in _names(before)
    assert next(t for t in before if t["function"]["name"] == "type")["function"]["parameters"]["required"] == ["target", "input"]
    can = voice_tools.step_can(["keyboard", "clipboard", "fly"])
    assert can == {"keyboard", "clipboard"}
    tools = voice_tools.step_tools([("c1", "terminal")], ["command"], can=can)
    assert {"copy", "paste", "clipboard_text"} <= set(_names(tools))
    typing = next(t for t in tools if t["function"]["name"] == "type")["function"]
    assert typing["parameters"]["required"] == ["input"] and "leave out target" in typing["description"]
    # With no controls at all, typing where the keyboard is still offered.
    assert "type" in _names(voice_tools.step_tools([], ["command"], can=frozenset({"keyboard"})))
    assert voice_tools.step_can("keyboard") == frozenset()


def test_type_with_no_target_is_keystrokes_where_the_keyboard_is():
    act = voice_tools.act_request("type", {"input": "command"}, observe=_OBSERVE)
    assert act == {"frame_seq": 4, "table_id": "t4", "commands": [{"op": "type", "input": "command"}]}
    act = voice_tools.act_request("type", {"target": "c1", "input": "command"}, observe=_OBSERVE, input_text={"command": "ls"})
    assert act["commands"] == [{"op": "el_type", "n": 1, "text": "ls"}]
    for name in ("copy", "paste", "clipboard_text"):
        assert voice_tools.act_request(name, {}, observe=_OBSERVE) is None


def test_the_browser_keys_only_in_a_browser():
    def keys(tools: list[dict]) -> list[str]:
        return next(t for t in tools if t["function"]["name"] == "press_key")["function"]["parameters"]["properties"]["key"]["enum"]
    assert "cmd+w" not in keys(voice_tools.step_tools([("c1", "x")], []))
    browser = keys(voice_tools.step_tools([("c1", "x")], [], browser=True))
    assert {"cmd+t", "cmd+w", "cmd+[", "cmd+]"} <= set(browser)
    assert {"ctrl+t", "ctrl+w", "alt+left"} <= set(keys(voice_tools.step_tools([("c1", "x")], [], browser=True, platform="win32")))
    in_chrome = {**_OBSERVE, "elements": {**_OBSERVE["elements"], "app": "Google Chrome"}}
    act = voice_tools.act_request("press_key", {"key": "cmd+["}, observe=in_chrome)
    assert act["commands"] == [{"op": "press", "keys": ["cmd", "["]}]
    assert voice_tools.act_request("press_key", {"key": "cmd+w"}, observe=in_chrome)["commands"] == [{"op": "press", "keys": ["cmd", "w"]}]
    # Outside a browser cmd+w would close a window: refused.
    with pytest.raises(ValueError):
        voice_tools.act_request("press_key", {"key": "cmd+w"}, observe=_OBSERVE)


def test_the_step_state_carries_can_from_the_client():
    built, _ = voice_tools.observe_step_state({"observe": _OBSERVE, "objective": "type ls", "inputs": ["command"], "can": ["clipboard"]})
    assert built["can"] == ["clipboard"]
    assert "copy" in _names(voice_tools.tools_for(voice_tools.VOICE_STEP, built))
    built, _ = voice_tools.observe_step_state({"observe": _OBSERVE, "objective": "type ls", "inputs": ["command"]})
    assert "can" not in built


def test_the_step_model_reads_where_the_person_was_looking_apart_from_the_steps():
    state = {
        "objective": "type Lighthouse here", "app": "Google Chrome", "controls": [], "inputs": ["text"],
        "last_steps": ['Attention: While saying it the person was looking at Google Chrome, the pointer over the textfield "Company".', '1. click "Name": ok'],
    }
    seen = voice_tools.model_state(voice_tools.VOICE_STEP, state)
    looking = next(v for k, v in seen.items() if k.startswith("where the person was looking"))
    assert looking.startswith("While saying it the person was looking at Google Chrome")
    assert seen["steps so far, oldest first"] == ['1. click "Name": ok']
    assert not any(k.startswith("where the person") for k in voice_tools.model_state(voice_tools.VOICE_STEP, {**state, "last_steps": []}))


async def test_route_many_asks_several_choices_in_one_call(monkeypatch):
    seen = []

    async def forward(target, payload, *, timeout_seconds):
        seen.append(payload["questions"])
        return {"answers": {
            "a____tool": {"type": "choice", "choice": "click", "probabilities": {"click": 0.9}},
            "a__click__target": {"type": "choice", "choice": "c2", "probabilities": {"c2": 0.9}},
            "b____tool": {"type": "choice", "choice": "none", "probabilities": {"none": 0.8}},
            "extra": {"type": "noul", "noul": 0.2}}}

    monkeypatch.setattr(jev_route, "forward_decision", forward)
    click = {"type": "function", "function": {"name": "click", "parameters": {
        "type": "object", "properties": {"target": {"type": "string", "enum": ["c1", "c2"]}}, "required": ["target"]}}}
    results, raw = await tool_router.route_many(
        target=jev_route.JevTarget(url="https://decisions.example", api_key="k"), model="jev-latest",
        asks={"a": tool_router.Ask([click]), "b": tool_router.Ask([click])},
        state={"say": "x"}, questions={"extra": {"type": "noul", "instructions": "?"}})
    assert len(seen) == 1 and set(seen[0]) == {"a____tool", "a__click__target", "b____tool", "b__click__target", "extra"}
    assert json.loads(results["a"].tool_calls[0]["function"]["arguments"]) == {"target": "c2"}
    assert results["b"].tool_calls == [] and raw["extra"]["noul"] == 0.2


async def test_route_many_refuses_more_questions_than_one_request_takes():
    tools = [{"type": "function", "function": {"name": f"t{i}", "parameters": {"type": "object", "properties": {
        "x": {"type": "string", "enum": ["a", "b"]}}}}} for i in range(24)]
    with pytest.raises(tool_router.ToolSchemaError):
        await tool_router.route_many(target=jev_route.JevTarget(url="https://decisions.example", api_key="k"),
                                     model="jev-latest", asks={n: tool_router.Ask(tools) for n in "abc"}, state={})
