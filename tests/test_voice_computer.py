"""Voice computer control over the world map (computer-map.1) and tool API (computer-api.1): the loop's decider, the
resolver and the vision fallback (voice_computer). Made-up names; the scenarios replay the owner's calls' shapes."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from cowork.server import create_app
from cowork.services import tool_router, voice_computer as vc

FIXTURES = Path(__file__).resolve().parents[1] / "evals/voice_agent/datasets/v2"
API_SHA = "4ac58e0e873400ff166efb5e57c79d8e8901ab7c20d5d2651a8a7ec23a009216"
MAP_SHA = "92d53b5df11f23757ef9bd87ac6a8ca02452602616fe0eb7784b27d763f1bd80"
JEV = "jev-1.13.0"
ACCESS = tool_router.Access(target=object(), model=JEV)  # type: ignore[arg-type]


def test_the_contracts_are_the_ones_the_client_vendors_and_the_api_table_matches():
    api_path, map_path = FIXTURES / "fixtures/computer_api.json", FIXTURES / "fixtures/computer_map.json"
    assert hashlib.sha256(api_path.read_bytes()).hexdigest() == API_SHA
    assert hashlib.sha256(map_path.read_bytes()).hexdigest() == MAP_SHA
    api = json.loads(api_path.read_text())
    assert api["version"] == vc.CONTRACT and json.loads(map_path.read_text())["version"] == "computer-map.1"
    assert {name: tuple(spec["args"]) for name, spec in api["tools"].items()} == vc.API
    assert {kind: tuple(words) for kind, words in api["guard_words"].items()} == vc.GUARD_WORDS


def test_a_guard_word_leads_the_label_as_a_whole_word():
    risky = ("Publish", "Share with team", "Pay now", "Book", "Archive", "Leave channel", "Don't Save", "Delete 3 files",
             "Send", "  Reply all", "Envía", "Move  to trash")
    for label in risky:
        assert vc._SENDS.match(label) or vc._DELETES.match(label), label
    for label in ("Booking details", "Shared drives", "Postal code", "Payroll", "Sender", "Okay", "Updates"):
        assert not (vc._SENDS.match(label) or vc._DELETES.match(label) or vc._COMMITS.match(label)), label
    assert vc._COMMITS.match("Save") and vc._COMMITS.match("OK") and vc._COMMITS.match("Guardar cambios")


def _row(ref, label, area="S1", **more):
    return {"ref": ref, "role": "row", "label": label, "in": area, "actions": ["press"], "enabled": True, **more}


def slack(title="all-team_general - Acme - Slack", elements=(), dialogs=()):
    return {"version": "computer-map.1", "today": "2026-12-23",
            "displays": [{"id": "D1", "desktops": [{"id": "S0", "index": 1, "current": True}]}],
            "apps": [{"ref": "A1", "name": "Slack", "running": True, "front": True,
                      "windows": [{"ref": "W1", "title": title, "focused": True, "desktop": "S0"}]},
                     {"ref": "A2", "name": "Terminal", "running": True, "windows": [{"ref": "W2", "title": "pebble-backend"}]}],
            "installed": ["Notes"], "focus": {"app": "A1", "window": "W1"},
            "window": {"ref": "W1", "structure": [
                {"ref": "S1", "kind": "sidebar", "label": "Channels", "name": "sidebar",
                 "scroll": {"first": "all-team_general", "last": "random", "can_up": False, "can_down": True}},
                {"ref": "S2", "kind": "scroll_area", "label": "Messages", "name": "main",
                 "scroll": {"first": "Today", "last": "standup notes", "can_up": True, "can_down": False}},
                *dialogs],
                "menus": [{"ref": "M1", "path": ["File", "New Message"], "enabled": True}],
                "elements": [
                    _row("E1", "all-team_general", selected=True), _row("E2", "acmehub_daily_stats"), _row("E3", "random"),
                    {"ref": "E4", "role": "textfield", "label": "Search Acme", "value": "", "actions": ["press"],
                     "settable": ["value"], "enabled": True},
                    {"ref": "E5", "role": "textarea", "label": "Message #all-team_general", "value": "", "settable": ["value"],
                     "enabled": True},
                    {"ref": "E6", "role": "button", "label": "Send now", "actions": ["press"], "enabled": True},
                    {"ref": "E7", "role": "divider", "label": "Today", "in": "S2", "date": "2026-12-23"},
                    {"ref": "E8", "role": "button", "label": "Archive", "actions": ["press"], "enabled": False},
                    *elements]}}


TERMINAL = {"version": "computer-map.1", "apps": [{"ref": "A2", "name": "Terminal", "front": True, "running": True,
                                                   "windows": [{"ref": "W2", "title": "pebble-backend — claude", "focused": True}]}],
            "focus": {"app": "A2", "window": "W2"},
            "window": {"ref": "W2", "structure": [], "elements": [
                {"ref": "E1", "role": "textarea", "label": "shell", "value": "ship it", "focused": True, "settable": ["value"]}]}}


def _ran(call, ok=True, verified=True, changed=True, changes=None, by="decisions", line=""):
    return {"call": call, "by": by, "result": {"ok": ok, "verified": verified, "changed": changed, "changes": changes or {}, "line": line}}


def browser_page(title, *elements, web_area=True):
    """A made-up page in a browser, where the app's name says nothing about the page."""
    return {"version": "computer-map.1", "apps": [{"ref": "A4", "name": "Google Chrome", "front": True, "running": True,
                                                   "windows": [{"ref": "W4", "title": title, "focused": True}]}],
            "focus": {"app": "A4", "window": "W4"},
            "window": {"ref": "W4", "title": title, "structure": [{"ref": "S7", "kind": "web_area"}] if web_area else [],
                       "elements": list(elements)}}


def _field(role, label="", value="", focused=True, ref="E1"):
    return {"ref": ref, "role": role, "label": label, "value": value, "focused": focused, "settable": ["value"]}


def test_return_asks_by_default_unless_the_field_only_searches_or_moves_on():
    # The --via-api live run: Return ran a line in a web terminal page unasked; the front app was the browser.
    ret = {"tool": "key", "args": {"keys": "return"}}

    def q(m):
        got, reason = vc.guarded(ret, vc.Map.of(m), [])
        return (reason, got["args"]["question"]) if reason else None

    box = browser_page("zsh — demo-box", _field("textarea", value="demo-box $ git log\ncommit 1a2b\ndemo-box $ "))
    assert q(box) == ("terminal_return", "Send that to the terminal in zsh — demo-box?")  # the value is scrollback
    typed = _ran({"tool": "type", "args": {"element": "E1", "text": "git status"}})
    assert vc.guarded(ret, vc.Map.of(box), [typed])[0]["args"]["question"] == 'Send "git status" to the terminal in zsh — demo-box?'
    web = browser_page("demo — zsh — 80×24 - Google Chrome", _field("textarea"))
    assert q(web) == ("terminal_return", "Send that to the terminal in demo — zsh — 80×24?")
    assert q(browser_page("Acme Chat", _field("textarea", value="ship it"))) == ("send", 'Send "ship it" in Acme Chat?')
    # A chat or mail app's search box or address bar sends nothing; a plain field there may be the composer.
    assert q(browser_page("Inbox - Gmail", _field("textfield", "Search mail", "budget"))) is None
    assert q(browser_page("Acme Chat", _field("searchfield", "", "budget"))) is None
    assert q(browser_page("Acme Chat", _field("textfield", "Address and search bar", "mail.example.com"))) is None
    assert q(browser_page("Acme Chat", _field("textfield", "Note", "budget")))[0] == "send"
    # Unnamed by the title: a web chat's text area and a web terminal's empty one still ask.
    assert q(browser_page("Acme Team", _field("textarea", value="ship it"))) == (
        "return", 'Press Return with "ship it" in Acme Team? It may send or run it.')
    assert q(browser_page("demo-box", _field("textarea"))) == ("return", "Press Return in demo-box? It may send or run it.")
    reply = _field("textfield", "Reply", "on my way")
    send = {"ref": "E2", "role": "button", "label": "Send", "actions": ["press"]}
    assert q(browser_page("Acme Team", reply, send))[0] == "return"
    assert q(browser_page("Acme Team", web_area=True)) == ("return", "Press Return in Acme Team? It may send or run it.")
    for no_ask in (browser_page("Docs", _field("searchfield", value="roadmap")),
                   browser_page("Docs", _field("textfield", "Search docs", "roadmap")),
                   browser_page("Docs", _field("textfield", "Address and search bar", "example.com")),
                   browser_page("Sheet", _field("cell", "B12", "42")),
                   browser_page("Sheet", _field("textfield", "Name box", "B12")),
                   browser_page("Form", _field("textfield", "City", "Lisbon")),
                   browser_page("Acme Team", _field("textfield", "Reply"), send),
                   browser_page("Acme Team", _field("button", "Open"), send),
                   browser_page("Docs", web_area=False)):
        assert q(no_ask) is None, no_ask["window"]


def test_a_control_holding_the_words_comes_before_text_that_reads_them():
    # APP-GMAIL-02: "open the email from kenzie" pressed the sender's text, not the row.
    inbox = slack(elements=[{"ref": "E30", "role": "statictext", "label": "Kenzie Example", "in": "S2"},
                            _row("E31", "Kenzie Example, Lunch on Friday?", area="S2"),
                            _row("E32", "Kenzie", area="S2")])
    m = vc.Map.of(inbox)
    order = [str(e["ref"]) for e in vc._ranked(m, m.elements, vc._words("open the email from kenzie example"), set())]
    assert order.index("E32") < order.index("E31") < order.index("E30")
    order = [str(e["ref"]) for e in vc._ranked(m, m.elements, vc._words("open the email from kenzie"), set())]
    assert order[:3] == ["E32", "E31", "E30"]


def test_a_tab_named_by_the_words_is_the_one_whose_label_is_them():
    # APP-GSEARCH-09: "go to the google tab" picked "Q3 plan – Google Docs" over "Google".
    page = slack(dialogs=[{"ref": "T1", "kind": "tab", "label": "Q3 plan – Google Docs"},
                          {"ref": "T2", "kind": "tab", "label": "Inbox"}, {"ref": "T3", "kind": "tab", "label": "Google"}])
    tools = vc.build_tools(vc.Map.of(page), "go to the google tab", [], [], choices=vc.DECIDE_CHOICES)
    tab = next(t for t in tools.tools if t["function"]["name"] == "tab_select")["function"]["parameters"]["properties"]["tab"]
    assert tab["enum"][:3] == ["T3", "T1", "T2"]


def test_replace_writes_over_only_a_one_line_field_that_holds_text():
    # DOCS-01: a replace in a document would have wiped it.
    page = slack(elements=[{"ref": "E30", "role": "textarea", "label": "Document", "value": "Q1 plan", "settable": ["value"]},
                           {"ref": "E31", "role": "textfield", "label": "Title", "value": "Draft", "settable": ["value"]}])
    m = vc.Map.of(page)
    tools = vc.build_tools(m, "write the title", [], [], choices=vc.PLAN_CHOICES)
    assert vc.as_call("replace", {"element": "E30", "text": "Q2"}, m, tools)[0] == {"tool": "type", "args": {"element": "E30", "text": "Q2"}}
    assert vc.as_call("replace", {"element": "E31", "text": "Final"}, m, tools)[0]["tool"] == "replace"


@pytest.mark.parametrize(("name", "args", "call"), [
    ("go_app", {"op": "open", "app": "Notes"}, {"tool": "app.open", "args": {"app": "Notes"}}),
    ("go_window", {"op": "tile_left", "window": "W2"}, {"tool": "window.tile", "args": {"window": "W2", "side": "left"}}),
    ("go_window", {"op": "minimize", "window": "W1"}, {"tool": "window.minimize", "args": {"window": "W1"}}),
    ("pane_focus", {"pane": "S1"}, {"tool": "pane.focus", "args": {"pane": "S1"}}),
    ("click", {"element": "E3", "how": "right"}, {"tool": "click", "args": {"element": "E3", "how": "right"}}),
    ("replace", {"element": "E4", "text": "acme\n"}, {"tool": "type", "args": {"element": "E4", "text": "acme"}}),  # empty
    ("edit", {"op": "select_all"}, {"tool": "select_all", "args": {}}),
    ("key", {"keys": "cmd+k"}, {"tool": "key", "args": {"keys": "cmd+k"}}),
    ("fail", {"why": "no such channel"}, {"tool": "fail", "args": {"why": "no such channel"}}),
])
def test_each_decider_tool_is_a_computer_api_call(name, args, call):
    m = vc.Map.of(slack())
    tools = vc.build_tools(m, "g", [], [], choices=vc.PLAN_CHOICES)
    got, why = vc.as_call(name, args, m, tools)
    assert why == "" and got == call and got["tool"] in vc.API


@pytest.mark.parametrize(("name", "args", "call"), [
    ("system", {"op": "volume_set", "level": "50"}, {"tool": "system.volume", "args": {"level": 50}}),
    ("system", {"op": "volume_up"}, {"tool": "system.volume", "args": {"step": "up"}}),
    ("system", {"op": "mute"}, {"tool": "system.volume", "args": {"mute": True}}),
    ("system", {"op": "dnd_on"}, {"tool": "system.do_not_disturb", "args": {"on": True}}),
    ("system", {"op": "screenshot_clipboard"}, {"tool": "system.screenshot", "args": {"to": "clipboard"}}),
    ("system", {"op": "dismiss_notification"}, {"tool": "notification.dismiss", "args": {}}),
    ("go_window", {"op": "all_desktops_on", "window": "W1"}, {"tool": "window.all_desktops", "args": {"window": "W1", "on": True}}),
    ("edit", {"op": "copy", "element": "E2"}, {"tool": "copy", "args": {"element": "E2"}}),
    ("edit", {"op": "copy_link"}, {"tool": "copy_link", "args": {}}),
    ("drag", {"element": "E3", "direction": "right", "amount": "some"},
     {"tool": "drag", "args": {"element": "E3", "direction": "right", "amount": "some"}}),
    ("ask", {"question": "Which one?", "options": ["budget_2026", "headcount_plan"]},
     {"tool": "ask", "args": {"question": "Which one?", "options": ["budget_2026", "headcount_plan"]}}),
])
def test_the_added_tools_are_computer_api_calls(name, args, call):
    m = vc.Map.of(slack())
    got, why = vc.as_call(name, args, m, vc.build_tools(m, "g", [], [], choices=vc.PLAN_CHOICES))
    assert why == "" and got == call and got["tool"] in vc.API


def test_the_decisions_model_gets_a_small_choice_set_and_the_rare_tools_only_when_asked():
    m = vc.Map.of(slack(elements=[_row(f"E{100 + i}", f"channel-{i}") for i in range(120)]))
    routine = vc.build_tools(m, "open acmehub_daily_stats", [], [], choices=vc.DECIDE_CHOICES)
    names = {t["function"]["name"] for t in routine.tools}
    assert not names & {"system", "edit", "drag"}
    press = next(t for t in routine.tools if t["function"]["name"] == "press")["function"]["parameters"]["properties"]["element"]
    assert len(press["enum"]) == vc.DECIDE_ELEMENTS and press["enum"][0] == "E2"
    asked = {t["function"]["name"] for t in vc.build_tools(m, "mute the sound and copy the link", [], [],
                                                            choices=vc.DECIDE_CHOICES).tools}
    assert {"system", "edit"} <= asked
    planner = {t["function"]["name"] for t in vc.build_tools(m, "open acmehub", [], [], choices=vc.PLAN_CHOICES).tools}
    assert {"system", "edit", "drag"} <= planner


def test_a_run_sends_its_map_once_and_then_its_digest():
    vc._MAPS.clear()
    full = {**slack(), "digest": "abc123"}
    assert vc.held_map("p:run1", full) is full
    assert vc.held_map("p:run1", {"digest": "abc123"}) is full
    for key, digest in (("p:run1", "other"), ("p:run2", "abc123"), ("p:run1", "")):
        with pytest.raises(vc.MapResend):
            vc.held_map(key, {"digest": digest})
    vc._MAPS["p:run1"] = ("abc123", full, time.monotonic() - vc.MAP_TTL_S - 1)  # expired
    with pytest.raises(vc.MapResend):
        vc.held_map("p:run1", {"digest": "abc123"})


def test_a_dialog_is_dismissed_by_its_button_and_its_elements_come_first():
    m = vc.Map.of(slack(dialogs=[{"ref": "S9", "kind": "dialog", "label": "Leave channel?"}],
                        elements=[{"ref": "E50", "role": "button", "label": "Cancel", "in": "S9", "actions": ["press"]}]))
    tools = vc.build_tools(m, "never mind", [], [], choices=vc.DECIDE_CHOICES)
    press = next(t for t in tools.tools if t["function"]["name"] == "press")["function"]["parameters"]["properties"]["element"]
    assert press["enum"][0] == "E50"
    assert vc.as_call("dialog_dismiss", {"choice": "E50"}, m, tools)[0] == {"tool": "dialog.dismiss", "args": {"dialog": "S9", "button": "E50"}}
    assert vc.as_call("dialog_dismiss", {"choice": "dialog:S9"}, m, tools)[0] == {"tool": "dialog.dismiss", "args": {"dialog": "S9"}}


@pytest.fixture
def loop_env(monkeypatch):
    from cowork.api.v1.endpoints import voice as voice_ep
    from cowork.services import computer
    from cowork.services.mindshub_zdr import ZdrState

    state = SimpleNamespace(desktop=True, usable=True, zdr=ZdrState.OFF, asked=0)

    async def zdr(request, scope):
        return state.zdr

    async def usable(scope, z):
        return state.usable

    async def access_for(scope, **kwargs):
        state.asked += 1
        return tool_router.Access(error="no_model")

    async def no_planning(scope):
        return None

    monkeypatch.setattr(voice_ep, "_zdr_state", zdr)
    monkeypatch.setattr(voice_ep, "_computer_usable", usable)
    monkeypatch.setattr(voice_ep, "_planning_backend", no_planning)
    monkeypatch.setattr(computer, "on_desktop", lambda: state.desktop)
    monkeypatch.setattr(tool_router, "access_for", access_for)
    return state


async def _post(path: str, body: dict) -> httpx.Response:
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.post(f"/api/v1/voice/{path}", headers={"X-MindsHub-Authorization": "Bearer t"}, json=body)


class SimpleModels:
    """The simple decider's two models: the decisions model's picks (route, bring_up) and the planning model's calls."""

    def __init__(self, monkeypatch, picks=(), plans=()):
        self.picks, self.plans = list(picks), list(plans)
        self.offered: list[list[str]] = []
        self.planned: list[tuple[list[str], dict, str]] = []
        self.images: list[list[dict]] = []

        async def fake_decide(access, tools, state, fill, timeout):
            self.offered.append([t["function"]["name"] for t in tools])
            got = self.picks.pop(0)
            if isinstance(got, Exception):
                raise got
            name = tools[0]["function"]["name"]
            arg = next(iter(tools[0]["function"]["parameters"]["properties"]))
            assert got in tools[0]["function"]["parameters"]["properties"][arg]["enum"]
            return name, {arg: got}, JEV, 0.9

        async def fake_plan(llm, tools, state, timeout, system=vc.SYSTEM, images=None):
            self.planned.append(([t["function"]["name"] for t in tools], json.loads(state), system))
            self.images.append(images or [])
            return (*self.plans.pop(0), "planner-y")

        monkeypatch.setattr(vc, "_decide", fake_decide)
        monkeypatch.setattr(vc, "_plan", fake_plan)

    async def planning(self):
        return SimpleNamespace()


async def _simple(models, goal, map_, history=(), access=ACCESS, screen=None):
    return await vc.next_call(goal=goal, corrections=[], map_=map_, history=list(history), access=access,
                              planning=models.planning, screen=screen)


async def test_the_simple_decider_brings_up_a_window_or_an_app_by_the_decisions_models_pick(monkeypatch):
    models = SimpleModels(monkeypatch, picks=["bring_up", "W2", "bring_up", "app:Notes", "bring_up", "ask"])
    got = await _simple(models, "go to the pebble terminal", slack())
    assert (got.branch, got.by, got.call["tool"], got.call["args"]) == ("bring_up", "decisions", "window.focus", {"window": "W2"})
    assert models.offered == [["route"], ["bring_up"]] and not models.planned
    got = await _simple(models, "open notes", slack())
    assert got.call["tool"] == "app.open" and got.call["args"] == {"app": "Notes"}
    got = await _simple(models, "bring up the other thing", slack())
    assert got.call["tool"] == "ask" and got.as_response()["branch"] == "bring_up"


async def test_the_simple_decider_acts_in_the_window_by_one_planning_call_with_the_whole_context(monkeypatch):
    models = SimpleModels(monkeypatch, picks=["act"] * 3, plans=[
        ("press", {"element": "E2"}), ("press", {"element": "E6"}), ("done", {"evidence": "title"})])
    ran = [_ran({"tool": "press", "args": {"element": "E1"}}, changed=False)]
    got = await _simple(models, "open acmehub_daily_stats", slack(), ran)
    assert (got.branch, got.by, got.model, got.call) == ("act", "planning", "planner-y", {"tool": "press", "args": {"element": "E2"}})
    names, state, system = models.planned[0]
    assert set(names) <= {*vc.IN_WINDOW, "note", "answer", "not_screen"} and {"press", "type", "scroll", "menu_select", "done", "ask"} <= set(names)
    assert not {"go_app", "go_window", "go_desktop", "system"} & set(names) and system == vc.SIMPLE_SYSTEM
    assert state["goal"] == "open acmehub_daily_stats" and state["history"][0]["result"]["changed"] is False
    assert state["window"]["elements"][1]["ref"] == "E2" and "apps" not in state
    # The guards stand: a send is asked first; a done needs evidence that changed.
    got = await _simple(models, "send it", slack())
    assert (got.by, got.reason, got.call["tool"]) == ("guard", "send", "ask")
    models.plans.append(("press", {"element": "E2"}))
    got = await _simple(models, "open acmehub_daily_stats", slack(), ran)
    assert got.call == {"tool": "press", "args": {"element": "E2"}} and got.reason == "evidence_unchanged"
    names, state, _ = models.planned[-1]
    assert "done" not in names and state["note"].startswith("Your done was refused (evidence_unchanged)")


async def test_the_simple_decider_routes_by_the_planning_model_without_a_decisions_model(monkeypatch):
    models = SimpleModels(monkeypatch, plans=[("route", {"where": "act"}), ("scroll", {"area": "S2", "direction": "up",
                                                                                             "amount": "page"})])
    got = await _simple(models, "scroll up", slack(), access=tool_router.Access(error="no_model"))
    assert got.branch == "act" and got.call == {"tool": "scroll", "args": {"area": "S2", "direction": "up", "amount": "page"}}
    assert [p[0] for p in models.planned][0] == ["route"]


async def test_the_route_runs_the_simple_decider_whatever_decider_is_named(loop_env, monkeypatch):
    seen = []

    async def simple(**kwargs):
        seen.append(kwargs["goal"])
        return vc.Next(call={"tool": "ask", "args": {"question": "?"}}, by="guard", branch="act")

    monkeypatch.setattr(vc, "next_call", simple)
    for other in ({"decider": "simple"}, {}, {"decider": "fancy"}):
        got = await _post("next", {"goal": "open acmehub", "map": slack(), **other})
        assert got.status_code == 200 and got.json()["branch"] == "act"
    assert seen == ["open acmehub"] * 3
    # A step-loop.1 body (a state, no map) is out of contract now.
    assert (await _post("next", {"goal": "open acmehub", "state": {"front_app": "Slack"}})).status_code == 422


async def test_the_simple_decider_sends_the_windows_screenshot_to_the_planning_model_only(monkeypatch, caplog):
    shot = {"jpeg_b64": "QUJD" * 10, "w": 800, "h": 600, "window_ref": "W1"}
    models = SimpleModels(monkeypatch, picks=["act"] * 3, plans=[("press", {"element": "E2"})] * 3)
    with caplog.at_level(logging.DEBUG):
        got = await _simple(models, "open acmehub_daily_stats", slack(), screen=shot)
    assert got.call == {"tool": "press", "args": {"element": "E2"}}
    assert models.images[0] == [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": shot["jpeg_b64"]}}]
    assert models.planned[0][1]["screenshot"] == {"w": 800, "h": 600, "window_ref": "W1"}
    assert "refs, roles and positions" in vc.SIMPLE_SYSTEM and shot["jpeg_b64"] not in caplog.text
    # Another window's screenshot, or one that isn't base64, is left out.
    await _simple(models, "open acmehub_daily_stats", slack(), screen={**shot, "window_ref": "W2"})
    await _simple(models, "open acmehub_daily_stats", slack(), screen={**shot, "jpeg_b64": "not base64!"})
    assert models.images[1:] == [[], []] and "screenshot" not in models.planned[1][1]


async def test_an_answered_ask_is_not_asked_again_and_the_prompt_prefers_pressing(monkeypatch):
    # The smoke test: menu.select to open a channel, then "I can't see that it's done yet" eight times.
    q = "Should I keep going?"
    answered = {"call": {"tool": "ask", "args": {"question": q}}, "by": "planning", "result": {"ok": True, "answer": "yeah"}}
    models = SimpleModels(monkeypatch, picks=["act"] * 2, plans=[
        ("ask", {"question": q}), ("scroll", {"area": "S1", "direction": "down", "amount": "page"}),
        ("ask", {"question": q}), ("done", {"evidence": "title"})])
    got = await _simple(models, "open the random channel", slack(), [answered])
    assert got.call["tool"] == "scroll" and got.reason == "asked_again"
    assert models.planned[1][1]["note"] == 'The person already answered that: "yeah". Keep going with the next step.'
    # Nothing left but a refused done after the answered ask: the run fails, it doesn't ask again.
    models.plans.append(("ask", {"question": q}))
    got = await _simple(models, "open the random channel", slack(), [answered])
    assert got.call["tool"] in ("fail", "ask") and got.call.get("args", {}).get("question") != q
    for words in ("press that element", "scroll the list", "Never ask again", '"yeah"'):
        assert words in vc.SIMPLE_SYSTEM


def test_a_title_change_that_is_only_a_count_is_no_evidence():
    assert vc.stable_title("Inbox (3) - user@example.com - Gmail") == "Inbox - user@example.com - Gmail"
    assert vc.stable_title("Slack | 2 new items | acme-example") == "Slack - acme-example"
    assert vc.stable_title("(12) Acme Chat") == vc.stable_title("Acme Chat") == "Acme Chat"
    m = vc.Map.of(slack())
    badge = [_ran({"tool": "press", "args": {"element": "E2"}}, changes={"title": ["Inbox (3) - Gmail", "Inbox (4) - Gmail"]})]
    moved = [_ran({"tool": "press", "args": {"element": "E2"}}, changes={"title": ["Inbox (3) - Gmail", "Pricing - Gmail"]})]
    assert not vc.evidence_moved("title", badge, m) and vc.evidence_moved("title", moved, m)


def test_each_round_goes_to_the_round_log_by_ref_and_role_only(tmp_path, monkeypatch):
    assert vc.round_log_path().parent.name == "logs"
    monkeypatch.setattr(vc, "round_log_path", lambda: tmp_path / vc.ROUND_LOG)
    m = vc.Map.of(slack())
    out = vc.Next(call={"tool": "type", "args": {"element": "E4", "text": "secret words"}}, by="planning", branch="in_window",
                  ms=42, reason="evidence_unchanged")
    out.target = vc._target(out.call, m)
    vc.record_round(out)
    row = json.loads((tmp_path / vc.ROUND_LOG).read_text().strip())
    assert {k: row[k] for k in ("branch", "tool", "by", "ms", "reason", "ref", "role")} == {
        "branch": "in_window", "tool": "type", "by": "planning", "ms": 42,
        "reason": "evidence_unchanged", "ref": "E4", "role": "textfield"}
    assert "secret" not in (tmp_path / vc.ROUND_LOG).read_text()


READ_ITEMS = [{"divider": "Yesterday"}, {"author": "statsbot", "time": "9:00", "text": "Daily stats: 1,204 signups, revenue $8,310"},
              {"divider": "Today"}, {"author": "statsbot", "time": "9:00", "text": "Daily stats: 1,388 signups, revenue $9,020"}]


async def test_a_total_that_doesnt_name_its_figures_is_asked_once_more_to_name_them(monkeypatch):
    """The owner's today-vs-yesterday question: an answer computed from figures it doesn't name is refused, and the
    planner gets one more try, the answer still offered, told to name the figures it used."""
    goal = "how did today compare to yesterday"
    done_read = {"call": {"tool": "read", "args": {"ref": "S2", "direction": "up"}}, "by": "planning",
                 "result": {"ok": True, "verified": True, "items": READ_ITEMS, "reached": "divider"}}
    assert "name the figures you used" in vc.READ_SYSTEM
    models = SimpleModels(monkeypatch, picks=["read"], plans=[
        ("answer", {"text": "Together the two days brought 2,592 signups."}),
        ("answer", {"text": "Signups up 184, from 1,204 to 1,388; 2,592 over the two days."})])
    got = await _simple(models, goal, slack(), [done_read])
    assert got.call == {"tool": "answer", "args": {"text": "Signups up 184, from 1,204 to 1,388; 2,592 over the two days."}}
    names, state, _ = models.planned[-1]
    assert "answer" in names and vc.NAME_FIGURES in json.dumps(state) and got.reason == "not_grounded"
    assert vc.NAME_FIGURES in next(t["function"]["description"] for t in vc._simple_extras(vc.Map.of(slack()), "read")
                                   if t["function"]["name"] == "answer")
    # Refused twice: the answer is no longer offered, so no made-up total is ever said.
    models = SimpleModels(monkeypatch, picks=["read"], plans=[("answer", {"text": "Together 2,592 signups."})] * 2 + [
        ("answer", {"text": "Together 2,592 signups."})])
    got = await _simple(models, goal, slack(), [done_read])
    assert got.call["tool"] != "answer" and len(models.planned) == 3 and "answer" not in models.planned[-1][0]


async def test_an_answer_stands_only_on_what_was_read(monkeypatch):
    goal = "how many signups today"
    m = vc.Map.of(slack())
    assert vc.grounded("1,388 signups today", [], [], m, screen=False) == "nothing_read"
    assert vc.grounded("2,000 signups today", READ_ITEMS, [], m, screen=False) == "not_grounded"
    assert vc.grounded("1,388 signups today", READ_ITEMS, [], m, screen=False) == ""
    assert vc.grounded("acmehub_daily_stats is there", [], [], m, screen=True) == ""  # acting: what the map shows
    # Answering before reading is refused and planned again without answer; nothing left fails rather than guessing.
    models = SimpleModels(monkeypatch, picks=["read"], plans=[
        ("answer", {"text": "About 1,400 signups."}), ("read", {"ref": "S2", "direction": "here"})])
    got = await _simple(models, goal, slack())
    assert got.call == {"tool": "read", "args": {"ref": "S2", "direction": "here", "max_items": 60, "max_ms": 8000}}
    assert got.reason == "nothing_read" and "answer" not in models.planned[1][0]
    assert models.planned[1][1]["note"].startswith("Your answer was refused (nothing_read)")


async def test_the_act_branch_keeps_notes_and_can_answer(monkeypatch):
    models = SimpleModels(monkeypatch, picks=["act", "act"], plans=[
        ("note", {"text": "acmehub_daily_stats posts the report"}), ("answer", {"text": "The report is in acmehub_daily_stats."})])
    got = await _simple(models, "find where the report is posted and tell me", slack())
    assert got.call == {"tool": "note", "args": {"text": "acmehub_daily_stats posts the report"}}
    assert {"note", "answer", "press"} <= set(models.planned[0][0]) and "read" not in models.planned[0][0]
    noted = {"call": got.call, "by": "planning", "result": {"ok": True}}
    got = await _simple(models, "find where the report is posted and tell me", slack(), [noted])
    assert got.call["tool"] == "answer" and models.planned[1][1]["notes"] == ["acmehub_daily_stats posts the report"]
    assert "stays until it's met or answered" in vc.SIMPLE_SYSTEM and "stays until it's answered" in vc.READ_SYSTEM


def test_a_reads_until_and_sizes_are_clamped():
    m = vc.Map.of(slack())
    tools = vc.Tools(tools=vc._simple_extras(m, "read"), facts={}, goal="")
    call = lambda args: vc.as_call("read", args, m, tools)[0]  # noqa: E731
    assert call({"ref": "S2", "direction": "up", "until": {"count": 900}, "max_items": 999, "max_ms": 99_999})["args"] == {
        "ref": "S2", "direction": "up", "until": {"count": 200}, "max_items": 200, "max_ms": 20_000}
    assert call({"ref": "S2", "direction": "down"})["args"]["until"] == {"edge": True}
    assert "until" not in call({"ref": "S2", "direction": "here"})["args"]
    route = vc._route_tool(m)["function"]["parameters"]["properties"]["where"]["enum"]
    assert route == ["bring_up", "act", "read"]


def test_a_comparison_answer_may_carry_figures_computed_from_the_two_reports():
    m = vc.Map.of(slack())
    # A computed figure stands with the figures it comes from named in the answer.
    ok = ["Signups are up 184 today, 1,388 against 1,204, about 15% more; revenue rose $710 from $8,310 to $9,020.",
          "Today's revenue of $9,020 is up 8.5% on yesterday's $8,310.",
          "Together the two days brought 2,592 signups: 1,388 today and 1,204 yesterday."]
    for answer in ok:
        assert vc.grounded(answer, READ_ITEMS, [], m, screen=False) == "", answer
    for invented in ["Signups are up 40% today.", "Revenue hit $12,500 today.", "Signups rose by 300.",
                     "Together the two days brought 2,592 signups."]:  # computed from figures it doesn't name
        assert vc.grounded(invented, READ_ITEMS, [], m, screen=False) == "not_grounded", invented
    # A made-up figure in a sentence about what was read is refused (the review: 98% of them passed).
    rng = __import__("random").Random(7)
    made_up = [rng.choice([rng.randint(2, 999), round(rng.uniform(1, 99), 1)]) for _ in range(300)]
    passed = sum(vc.grounded(f"Signups are {f} today.", READ_ITEMS, [], m, screen=False) == "" for f in made_up)
    assert passed / len(made_up) < 0.05
    # One shared word isn't enough to stand on what was read.
    assert vc.grounded("Signups.", READ_ITEMS, [], m, screen=False) == ""
    assert vc.grounded("Signups vanished overnight completely.", READ_ITEMS, [], m, screen=False) == "not_grounded"
    # The report's clock times aren't figures to compute from.
    assert vc._figures("statsbot 9:00 Daily stats: 1,388 signups, 4.5% churn") == [(1388.0, 0), (4.5, 1)]


def test_a_terminal_return_quotes_what_the_run_typed_never_the_scrollback():
    # Smoke test 3: Terminal's text area value is its whole scrollback, and the confirm quoted "Last login: ...".
    term = json.loads(json.dumps(TERMINAL))
    term["window"]["elements"][0]["value"] = "Last login: Mon on ttys001\nuser@host ~ % ls\nnotes  scratch\nuser@host ~ % "
    ret = {"tool": "key", "args": {"keys": "return"}}
    typed = _ran({"tool": "type", "args": {"element": "E1", "text": "what changed since yesterday?"}})
    asked, reason = vc.guarded(ret, vc.Map.of(term), [typed])
    assert (reason, asked["args"]["question"]) == ("terminal_return", 'Send "what changed since yesterday?" to the terminal?')
    asked, _ = vc.guarded(ret, vc.Map.of(term), [])
    assert asked["args"]["question"] == "Send that to the terminal?" and "Last login" not in json.dumps(asked)


def _sent_history(after, text="what's the build status?"):
    ret = {"tool": "key", "args": {"keys": "return"}}
    typed = _ran({"tool": "type", "args": {"element": "E1", "text": text}}, by="planning")
    asked = {"call": {"tool": "ask", "args": {"question": f'Send "{text}" to the terminal?', "confirm": ret}},
             "by": "guard", "result": {"ok": True, "answer": "yes", "yes": True}}
    sent = {"call": ret, "by": "confirmed", "result": {"ok": True, "verified": True, "changed": True, "after": after}}
    return [typed, asked, sent]


async def test_a_send_still_streaming_says_so_and_a_send_with_nothing_back_is_plain(monkeypatch):
    goal = "ask it what's the build status"
    streaming = {"settled": False, "cleared": True, "items": [{"author": "assistant", "text": "Checking the build logs"}]}
    models = SimpleModels(monkeypatch, plans=[("answer", {"text": "Sent. It's checking the build logs"})])
    got = await _simple(models, goal, TERMINAL, _sent_history(streaming))
    assert got.call["args"]["text"] == "Sent. It's checking the build logs. It's still running."
    models = SimpleModels(monkeypatch)
    for after, said in [({"settled": False}, "Sent; it's still running."), ({"settled": True, "cleared": True}, "Sent."),
                        ({"settled": True, "cleared": False}, "Sent, but I don't see a change yet.")]:
        got = await _simple(models, goal, TERMINAL, _sent_history(after))
        assert (got.call, got.reason) == ({"tool": "answer", "args": {"text": said}, "why": "sent"}, "sent_report")
    assert not models.planned and not models.offered
    # Only a confirmed send reports: a Return the decider ran on its own doesn't.
    plain = _ran({"tool": "key", "args": {"keys": "return"}})
    assert vc._after_send([_ran({"tool": "type", "args": {"element": "E1", "text": "ls"}}), plain]) is None


async def test_a_command_routes_to_act_and_a_reply_goal_leans_on_history(monkeypatch):
    for said in ["Yes, you need to press enter… the enter key", "press enter", "ok so just type it again",
                 "please send it", "you have to click Send"]:
        assert vc._IMPERATIVE.match(said), said
    for asked in ["tell me what it says", "how many messages are there", "what did it reply?"]:
        assert not vc._IMPERATIVE.match(asked), asked
    typed = _ran({"tool": "type", "args": {"element": "E1", "text": "what's the build status?"}}, by="planning")
    models = SimpleModels(monkeypatch, picks=["read"], plans=[("key", {"keys": "return"})])
    got = await vc.next_call(goal="ask it what's the build status", corrections=["Yes, you need to press enter… the enter key"],
                             map_=TERMINAL, history=[typed], access=ACCESS, planning=models.planning)
    assert (got.branch, got.reason) == ("act", "imperative_not_read; terminal_return") and models.planned[0][2] == vc.SIMPLE_SYSTEM
    assert got.call["tool"] == "ask" and got.call["args"]["question"] == 'Send "what\'s the build status?" to the terminal?'
    # A goal that arrives as a bare reply: the route is told the objective is what the calls so far worked toward.
    seen = []

    async def fake_pick(tool, state, *rest):
        seen.append(state)
        return "act", JEV, 0.9
    monkeypatch.setattr(vc, "_pick", fake_pick)
    models.plans = [("key", {"keys": "return"})]
    await _simple(models, "yes, the enter key", TERMINAL, [typed])
    assert "The goal reads like a reply" in seen[0]


async def test_the_send_report_is_one_short_sentence_and_a_terminal_that_moved_has_new_output(monkeypatch):
    reply = [{"author": "assistant", "text": "Here are four experiments: A, B, C and D, each with a short plan."}]
    models = SimpleModels(monkeypatch, plans=[("answer", {"text": "Sent. Claude replied with four experiments. A is first."})])
    got = await _simple(models, "ask it for experiments", TERMINAL, _sent_history({"settled": True, "items": reply}))
    assert got.call["args"]["text"] == "Sent. Claude replied with four experiments."
    # Terminal's text area value is capped from its start: the window moved, and no new items came through.
    got = await _simple(SimpleModels(monkeypatch), "ask it", TERMINAL, _sent_history({"settled": True, "moved": True, "items": []}))
    assert got.call["args"]["text"] == "Sent. There's new output on screen."


async def test_a_yes_said_before_the_question_confirms_it_and_an_ask_keeps_what_was_typed(monkeypatch):
    ret = {"tool": "key", "args": {"keys": "return"}}
    typed = _ran({"tool": "type", "args": {"element": "E1", "text": "what's the build status?"}}, by="planning")
    early = {"call": {"tool": "ask", "args": {"question": "Send it?", "confirm": ret}}, "by": "guard",
             "result": {"yes": True, "said_before": True, "answer": "and send it"}}
    got = await _simple(SimpleModels(monkeypatch), "type it and send it", TERMINAL, [typed, early])
    assert (got.by, got.call) == ("confirmed", ret)
    # Smoke test 4, n3: an ask with a correction in between made the next question "Send that to the terminal?".
    corrected = {"call": {"tool": "ask", "args": {"question": "Which window?"}}, "by": "planning",
                 "result": {"ok": True, "answer": "this one"}}
    noted = {"call": {"tool": "note", "args": {"text": "the CLI chat is in front"}}, "by": "planning", "result": {"ok": True}}
    asked, _ = vc.guarded(ret, vc.Map.of(TERMINAL), [typed, corrected, noted])
    assert asked["args"]["question"] == 'Send "what\'s the build status?" to the terminal?'


async def test_cowork_work_and_cowork_itself_are_handed_back_as_not_screen(monkeypatch):
    # The smoke test: "create a widget that checks my email ... connected apps and data ... connect Gmail first" asked
    # "Which app or window should I bring up?" twice: the Cowork window isn't driven.
    for goal, why in [("create a widget that checks my email", "cowork_work"), ("connect Gmail", "connect"),
                      ("go to connected apps and data on MindsHub", "cowork_work"), ("open Cowork settings", "cowork_work"),
                      ("open MindsHub Cowork", "cowork_app"), ("bring up anton", "cowork_app")]:
        models = SimpleModels(monkeypatch)
        got = await _simple(models, goal, slack())
        assert (got.branch, got.by, got.call) == ("not_screen", "rules", {
            "tool": "not_screen", "args": {"why": why}, "why": "not screen work"}), goal
        assert not models.offered and not models.planned
    # Screen work that only sounds like it stays on the screen.
    for goal in ["connect to the office wifi", "open the acmehub_daily_stats channel", "tell anton's channel I'm late"]:
        assert vc.not_screen_why(goal, []) == "", goal
    # A bring-up the route sends that names Cowork: handed back, never asked which window.
    models = SimpleModels(monkeypatch, picks=["bring_up", "ask"])
    got = await _simple(models, "show me what anton made", slack())
    assert (got.branch, got.call["tool"], got.reason) == ("not_screen", "not_screen", "cowork_app")
    # The planning model may hand it back too.
    models = SimpleModels(monkeypatch, picks=["act"], plans=[("not_screen", {"why": "Anton's work through the mail connector"})])
    got = await _simple(models, "file my receipts from mail", slack())
    assert got.call == {"tool": "not_screen", "args": {"why": "Anton's work through the mail connector"}}
    assert "not_screen" in models.planned[0][0]


async def test_a_sent_report_is_given_once_per_run(monkeypatch):
    after = {"settled": True, "cleared": True}
    history = _sent_history(after)
    models = SimpleModels(monkeypatch)
    first = await vc.next_call(goal="ask it", corrections=[], map_=TERMINAL, history=history, access=ACCESS,
                               planning=models.planning, run_key="owner-1:run-7")
    assert first.call["tool"] == "answer" and first.call["args"]["text"] == "Sent."
    later = await vc.next_call(goal="ask it", corrections=["what did it say"], map_=TERMINAL, history=history, access=ACCESS,
                               planning=models.planning, run_key="owner-1:run-7")
    assert (later.by, later.reason, later.call["tool"]) == ("guard", "already_reported", "done")
    other = await vc.next_call(goal="ask it", corrections=[], map_=TERMINAL, history=history, access=ACCESS,
                               planning=models.planning, run_key="owner-1:run-8")
    assert other.call["tool"] == "answer"


async def test_the_operate_endpoint_merges_the_clients_cowork_context(monkeypatch):
    from cowork.api.v1.endpoints import voice as endpoint
    from cowork.api.v1.endpoints.connectors import connections

    endpoint._connectors_seen.clear()

    async def listed(scope, request):
        return [SimpleNamespace(engine="gmail", label="Gmail", name="me@example.com")]
    monkeypatch.setattr(connections, "list_connections", listed)
    sent = {"connectors": [{"name": "Warehouse", "kind": "postgres", "connected": True},
                           {"name": "Slack", "kind": "slack", "connected": False}], "widgets": False}
    got = await endpoint._voice_connectors(SimpleNamespace(org_id="o", user_id="u"), SimpleNamespace(), sent)
    assert [c["id"] for c in got["connected"]] == ["gmail", "postgres"] and got["widgets"] is False
    assert "me@example.com" not in json.dumps(got)

    async def unread(scope, request):
        raise TimeoutError
    monkeypatch.setattr(connections, "list_connections", unread)
    endpoint._connectors_seen.clear()
    assert await endpoint._voice_connectors(SimpleNamespace(org_id="o", user_id="v"), SimpleNamespace()) is None
    assert endpoint.VoiceOperateRequest.model_fields["cowork"].default is None


@pytest.mark.parametrize(("answer", "yes"), [
    ("yes", True), ("Yeah, go ahead.", True), ("ok send it", True), ("Sí, dale", True), ("yes please", True),
    ("yeah no", None), ("ok wait, don't send it", None), ("yes but not to Dana", None), ("sure, after lunch", None),
    ("no", False), ("don't send it", False), ("hmm", False), ("", False),
])
def test_a_confirm_runs_only_on_a_whole_yes(answer, yes):
    assert vc.said_yes({"answer": answer}) is yes
    assert vc.said_yes({"answer": answer, "yes": False}) is False and vc.said_yes({"answer": "no", "yes": True}) is True


async def test_an_answer_that_starts_like_a_yes_and_holds_is_asked_again():
    send = {"tool": "press", "args": {"element": "e1"}}
    ask = {"tool": "ask", "args": {"question": 'Send "hi"?', "confirm": send}}
    nxt = await vc.next_call(goal="send hi", corrections=[], access=None, map_={"elements": []},
                             history=[{"call": ask, "result": {"ok": True, "answer": "ok wait, don't send it"}}])
    assert nxt.call["tool"] == "ask" and nxt.call["args"]["confirm"] == send and nxt.by == "guard"
    nxt = await vc.next_call(goal="send hi", corrections=[], access=None, map_={"elements": []},
                             history=[{"call": ask, "result": {"ok": True, "answer": "yes"}}])
    assert nxt.call == send and nxt.by == "confirmed"


@pytest.mark.parametrize(("call", "kind"), [
    ({"tool": "menu.select", "args": {"menu": "M1", "path": ["File", "Move to Trash"]}}, "delete"),
    ({"tool": "menu.select", "args": {"menu": "M1", "path": ["Message", "Send"]}}, "send"),
    ({"tool": "menu.select", "args": {"menu": "M2"}}, "delete"),
    ({"tool": "menu.select", "args": {"menu": "M1", "path": ["File", "Save"]}}, ""),
    ({"tool": "choose", "args": {"element": "E30", "option": "Delete"}}, "delete"),
    ({"tool": "choose", "args": {"element": "E30", "option": "Mark as read"}}, ""),
    ({"tool": "select", "args": {"element": "E31"}}, "delete"),
    ({"tool": "key", "args": {"keys": "cmd+backspace"}}, "delete"),
    ({"tool": "key", "args": {"keys": "Command + Delete"}}, "delete"),
    ({"tool": "key", "args": {"keys": "cmd+shift+d"}}, "send"),
    ({"tool": "key", "args": {"keys": "cmd+k"}}, ""),
])
def test_menu_paths_choices_and_shortcuts_that_send_or_delete_are_asked_first(call, kind):
    m = vc.Map.of(slack(elements=[
        {"ref": "M1", "role": "menu", "label": "File", "actions": ["select"], "enabled": True},
        {"ref": "M2", "role": "menuitem", "label": "Delete Conversation", "actions": ["select"], "enabled": True},
        {"ref": "E30", "role": "combobox", "label": "Action", "actions": ["choose"], "enabled": True},
        {"ref": "E31", "role": "menuitem", "label": "Delete", "actions": ["select"], "enabled": True}]))
    got, why = vc.guarded(call, m, [])
    assert why == kind
    assert (got["tool"] == "ask" and got["args"]["confirm"] == call) if kind else got == call


def test_a_line_break_typed_into_a_chat_composer_is_asked_as_a_send():
    m = vc.Map.of(slack())
    composer = next(e["ref"] for e in m.elements if "Message" in str(e.get("label")))
    call = {"tool": "type", "args": {"element": composer, "text": "lunch at noon\nsee you there"}}
    asked, why = vc.guarded(call, m, [])
    assert why == "send" and asked["args"]["confirm"] == call and '"lunch at noon see you there"' in asked["args"]["question"]
    one_line = {"tool": "type", "args": {"element": composer, "text": "lunch at noon\n"}}  # a trailing break: Return's guard
    assert vc.guarded(one_line, m, []) == (one_line, "")
    mail = slack()
    mail["apps"][0]["name"], mail["window"]["title"] = "Mail", "New Message"
    assert vc.guarded(call, vc.Map.of(mail), []) == (call, "")  # a mail body takes new lines


async def test_one_deadline_bounds_the_whole_round_and_every_later_call_gets_what_is_left(monkeypatch):
    """A slow decisions model and a slow planner can't add up past the round's deadline (worst case was over 54 s)."""
    import asyncio

    asked: list[float] = []

    async def slow_route(**kwargs):
        asked.append(kwargs["timeout_seconds"])
        await asyncio.sleep(kwargs["timeout_seconds"])
        raise asyncio.TimeoutError

    class SlowPlanner:
        async def plan(self, **kwargs):
            await asyncio.sleep(60)

    async def planning():
        return SlowPlanner()

    monkeypatch.setattr(tool_router, "route", slow_route)
    started = time.monotonic()
    with vc.round_deadline(0.6):
        got = await vc.next_call(goal="search for acmehub", corrections=[], map_=slack(), history=[], access=ACCESS,
                                 planning=planning)
    assert time.monotonic() - started < 1.5 and got.call is not None
    assert asked and all(t <= 0.6 for t in asked)
    assert vc.left(6.0) == 6.0  # outside a round: the call's own timeout
    with vc.round_deadline(0.0):
        assert vc.left(6.0) == 0.01


async def test_the_loop_needs_no_setting_only_the_desktop_computer_control_and_no_zdr(loop_env, monkeypatch):
    from cowork.common.settings.app_settings import get_app_settings
    from cowork.services.mindshub_zdr import ZdrState

    # The experiment switches are gone: one left set in an old environment changes nothing.
    for name in ("COWORK_VOICE_V2_ENABLED", "COWORK_VOICE_LOOP", "COWORK_VOICE_V2_PLAN_PATH",
                 "COWORK_VOICE_ANTON_DESKTOP_TOOL", "COWORK_VOICE_ANTON_COMPUTER"):
        monkeypatch.setenv(name, "false")
    get_app_settings.cache_clear()
    fields = type(get_app_settings()).model_fields
    assert not {"voice_v2_enabled", "voice_loop", "voice_v2_plan_path", "voice_anton_desktop_tool",
                "voice_anton_computer"} & set(fields)
    body = {"goal": "open acmehub", "map": slack()}
    assert (await _post("next", body)).status_code == 200
    loop_env.usable = False
    got = await _post("next", body)
    assert got.status_code == 403 and got.json()["detail"]["code"] == "computer_unavailable"
    loop_env.usable, loop_env.zdr = True, ZdrState.ON
    assert (await _post("next", body)).status_code == 403
    loop_env.zdr, loop_env.desktop = ZdrState.OFF, False  # cloud and web never get it
    assert (await _post("next", body)).status_code == 404
    get_app_settings.cache_clear()


@pytest.mark.parametrize("path", ["v2/route", "v2/resolve", "v2/turn", "v2/think", "v2/next", "consult",
                                  "consult/outcome", "extract"])
async def test_an_earlier_apps_voice_routes_answer_410_with_a_sentence_to_say(loop_env, path):
    got = await _post(path, {"say": "x"})
    assert got.status_code == 410 and got.json()["detail"] == {
        "code": "gone", "message": "Computer control in calls needs a Cowork app update."}


async def test_decide_answers_410_for_an_earlier_app():
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        got = await client.post("/api/v1/decide", headers={"X-MindsHub-Authorization": "Bearer t"}, json={})
    assert got.status_code == 410 and got.json()["detail"]["code"] == "gone"
