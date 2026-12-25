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
    assert api["version"] == vc.CONTRACT and json.loads(map_path.read_text())["version"] == vc.MAP_CONTRACT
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


def test_every_ref_the_decisions_model_picks_is_a_choice_and_only_words_are_left_to_the_llm():
    # 11:08: Jev never picked a step. Its free-string target id couldn't be asked, so only done and fail were whole.
    big = slack(elements=[_row(f"E{100 + i}", f"channel-{i}") for i in range(190)])
    big["window"]["menus"] = [{"ref": f"M{i}", "path": ["Edit", f"Item {i}"], "enabled": True} for i in range(300)]
    m = vc.Map.of(big)
    tools = vc.fit(vc.build_tools(m, "open the acmehub_daily_stats channel", [], [], choices=vc.DECIDE_CHOICES), JEV)
    compiled = tool_router.compile_tools(tools.tools, model=JEV)
    free = {(name, a.name) for name, plan in compiled.tools.items() for a in plan.args if a.required and a.kind not in ("choice", "noul")}
    assert free <= {("type", "text"), ("replace", "text"), ("ask", "question"), ("set_value", "value"), ("browser_go", "url")}
    names = [t["function"]["name"] for t in tools.tools]
    assert {"press", "click", "scroll", "type", "done", "go_app", "go_window"} <= set(names) and len(names) <= tool_router.MAX_TOOLS
    press = next(t for t in tools.tools if t["function"]["name"] == "press")["function"]["parameters"]["properties"]["element"]
    assert press["enum"][0] == "E2" and "E8" not in press["enum"] and len(press["enum"]) <= tool_router.MAX_CHOICES


class Models:
    def __init__(self, monkeypatch, decide=(), plan=()):
        self.decide, self.plan = list(decide), list(plan)
        self.decided = self.planned = 0
        self.states: list[str] = []
        self.offered: list[list[str]] = []

        async def fake_decide(access, tools, state, fill, timeout):
            self.decided += 1
            self.states.append(state)
            self.offered.append([t["function"]["name"] for t in tools])
            got = self.decide.pop(0)
            if isinstance(got, Exception):
                raise got
            return got[0], got[1], JEV, (got[2] if len(got) > 2 else 0.9)

        async def fake_plan(llm, tools, state, timeout, system=vc.SYSTEM):
            self.planned += 1
            self.states.append(state)
            got = self.plan.pop(0)
            if isinstance(got, Exception):
                raise got
            return got[0], got[1], "planner-y"

        monkeypatch.setattr(vc, "_decide", fake_decide)
        monkeypatch.setattr(vc, "_plan", fake_plan)

    async def planning(self):
        return SimpleNamespace()


async def _next(models, goal, map_, history=(), corrections=(), access=ACCESS, planning=True):
    return await vc.next_call(goal=goal, corrections=list(corrections), map_=map_, history=list(history), access=access,
                              planning=models.planning if planning else None)


def _ran(call, ok=True, verified=True, changed=True, changes=None, by="decisions", line=""):
    return {"call": call, "by": by, "result": {"ok": ok, "verified": verified, "changed": changed, "changes": changes or {}, "line": line}}


async def test_the_decisions_model_presses_a_sidebar_row_by_its_ref(monkeypatch):
    models = Models(monkeypatch, decide=[("press", {"element": "E2"})])
    got = await _next(models, "open the acmehub_daily_stats channel", slack())
    assert (got.by, got.model, got.escalated) == ("decisions", JEV, False)
    assert got.call == {"tool": "press", "args": {"element": "E2"}} and got.as_response()["contract"] == "computer-api.1"
    state = json.loads(models.states[0])
    assert state["goal"] == "open the acmehub_daily_stats channel" and "map" not in state  # the refs are in its choices


async def test_no_pick_an_unsure_pick_or_an_unknown_ref_goes_to_the_planning_model_in_the_same_call(monkeypatch):
    models = Models(monkeypatch, decide=[("", {}), ("press", {"element": "E2"}, 0.2), ("press", {"element": "E999"})],
                    plan=[("press", {"element": "E2", "expect": "the channel header shows"})] * 3)
    for reason in ("no_pick", "unsure", "unknown_element"):
        got = await _next(models, "open acmehub_daily_stats", slack())
        assert (got.by, got.model, got.escalated, got.reason) == ("planning", "planner-y", True, reason)
        assert got.call == {"tool": "press", "args": {"element": "E2"}, "expect": "the channel header shows"}
    assert "map" in json.loads(models.states[-1])  # the planning model reads the whole map


async def test_a_highlighted_row_is_not_an_open_channel(monkeypatch):
    # 11:08 run 1: the row press was verified (it highlighted), the title stayed all-team_general, and Jev said done.
    pressed = _ran({"tool": "press", "args": {"element": "E2"}}, changes={"selected": {"ref": "E2", "label": "acmehub_daily_stats"}})
    after = slack(elements=[])
    after["window"]["elements"][1]["selected"] = True
    models = Models(monkeypatch, decide=[("done", {"evidence": "title"}), ("done", {"evidence": "selected:E2"})],
                    plan=[("press", {"element": "E2"}), ("press", {"element": "E2"})])
    got = await _next(models, "open the acmehub_daily_stats channel", after, [pressed])
    assert got.reason == "evidence_unchanged" and got.by == "planning"
    got = await _next(models, "open the acmehub_daily_stats channel", after, [pressed])
    assert got.reason == "selection_is_not_open" and got.by == "planning"
    # Once the title moved to the channel, Jev's done stands.
    opened = slack(title="acmehub_daily_stats - Acme - Slack")
    moved = _ran({"tool": "press", "args": {"element": "E2"}},
                 changes={"title": ["all-team_general - Acme - Slack", "acmehub_daily_stats - Acme - Slack"]})
    models.decide.append(("done", {"evidence": "title"}))
    got = await _next(models, "open the acmehub_daily_stats channel", opened, [pressed, moved])
    assert got.by == "decisions" and got.call == {"tool": "done", "args": {"evidence": "title"}}
    models.decide.append(("done", {"evidence": "title"}))
    models.plan.append(("done", {"evidence": "title", "say": "It's open."}))
    got = await _next(models, "open the acmehub_daily_stats channel", opened)
    assert got.reason == "done_before_any_call" and got.call["args"] == {"evidence": "title", "say": "It's open."}


async def test_content_that_appeared_is_a_dones_evidence_only_when_it_holds_the_goals_words(monkeypatch):
    searched = _ran({"tool": "key", "args": {"keys": "return"}},
                    changes={"content": {"added": 3, "first": "Lisbon weather – Weather Example"}})
    tools = vc.build_tools(vc.Map.of(slack()), "weather in lisbon", [], [searched], choices=vc.DECIDE_CHOICES)
    assert tools.facts["content"] == "new on screen: 'Lisbon weather – Weather Example'"
    m = vc.Map.of(slack())
    assert vc.evidence_moved("content", [searched], m, "weather in lisbon")
    assert not vc.evidence_moved("content", [searched], m, "find the pricing page")
    assert not vc.evidence_moved("content", [searched], m)
    # Any step's content counts, not only the last one's.
    later = _ran({"tool": "scroll", "args": {"area": "S2", "direction": "up"}}, changes={})
    assert vc.evidence_moved("content", [searched, later], m, "weather in lisbon")
    models = Models(monkeypatch, decide=[("done", {"evidence": "content"})] * 2, plan=[("press", {"element": "E4"})])
    got = await _next(models, "weather in lisbon", slack(), [searched])
    assert got.by == "decisions" and got.call["args"]["evidence"] == "content"
    got = await _next(models, "find the pricing page", slack(), [searched])
    assert got.by == "planning" and "evidence_unchanged" in got.reason


async def test_scroll_is_one_call_on_the_named_list_and_a_week_ago_reads_the_dividers(monkeypatch):
    # 11:08: "scroll up on the chat" went key, click, scroll, then "I'm not sure"; "go to a week ago" went unused.
    models = Models(monkeypatch, decide=[("scroll", {"area": "S2", "direction": "up", "amount": "page"})] * 2)
    got = await _next(models, "scroll up on the chat", slack())
    assert got.call == {"tool": "scroll", "args": {"area": "S2", "direction": "up", "amount": "page"}}
    up = _ran(got.call, changes={"scroll": {"area": "S2", "first": "Yesterday", "last": "Today"}})
    got = await _next(models, "scroll up on the chat", slack(), [up], corrections=["go to a week ago"])
    state = json.loads(models.states[-1])
    assert state["corrections"] == ["go to a week ago"] and state["today"] == "2026-12-23" and state["dividers"] == ["Today"]
    week = slack(elements=[{"ref": "E9", "role": "divider", "label": "Tuesday, December 16th", "in": "S2", "date": "2026-12-16"}])
    models.decide.append(("done", {"evidence": "shows:E9"}))
    got = await _next(models, "scroll up on the chat", week, [up, up], corrections=["go to a week ago"])
    assert got.by == "decisions" and got.call["args"]["evidence"] == "shows:E9"


async def test_words_to_type_are_the_llms_and_never_the_goal(monkeypatch):
    goal = "type acmehub into the search"
    models = Models(monkeypatch, decide=[("type", {"element": "E4", "text": "type acmehub into the search"})],
                    plan=[("type", {"element": "E4", "text": "acmehub"})])
    got = await _next(models, goal, slack())
    assert got.reason == "text_is_instruction" and got.call["args"] == {"element": "E4", "text": "acmehub"}


async def test_the_router_fills_the_words_with_the_planning_llm(monkeypatch):
    seen = {}

    async def route(**kwargs):
        typed = next(t for t in kwargs["tools"] if t["function"]["name"] == "type")
        filled = await kwargs["fill"](typed, kwargs["state"])
        seen["filled"] = filled
        args = {"element": "E4", **(filled or {})}
        return tool_router.RouterResult(tool_calls=[{"function": {"name": "type", "arguments": json.dumps(args)}}],
                                        model=JEV, ms=1, fast_path=False, p=0.9)

    async def plan(llm, tools, state, timeout, system=vc.SYSTEM):
        seen["fill_tools"] = [t["function"]["name"] for t in tools]
        seen["fill_sees_map"] = "map" in json.loads(state)
        return "type", {"element": "E4", "text": "acmehub"}, "planner-y"

    monkeypatch.setattr(tool_router, "route", route)
    monkeypatch.setattr(vc, "_plan", plan)

    async def planning():
        return SimpleNamespace()

    got = await vc.next_call(goal="search for acmehub", corrections=[], map_=slack(), history=[], access=ACCESS, planning=planning)
    assert got.by == "decisions" and got.call == {"tool": "type", "args": {"element": "E4", "text": "acmehub"}}
    assert seen == {"fill_tools": ["type"], "fill_sees_map": True, "filled": {"element": "E4", "text": "acmehub"}}


async def test_return_in_a_terminal_or_a_filled_composer_and_a_send_button_are_asked_first(monkeypatch):
    models = Models(monkeypatch, decide=[("key", {"keys": "return"})] * 2 + [("press", {"element": "E6"})])
    got = await _next(models, "run it", TERMINAL)
    assert got.by == "guard" and got.reason == "terminal_return"
    assert got.call["tool"] == "ask" and got.call["args"]["question"] == "Send that to the terminal?"  # nothing typed
    assert got.call["args"]["confirm"] == {"tool": "key", "args": {"keys": "return"}}
    # Reply with nothing written only opens the reply box; with a draft, or "Reply and send", it asks.
    reply = slack(elements=[{"ref": "E20", "role": "button", "label": "Reply all", "actions": ["press"], "enabled": True},
                            {"ref": "E21", "role": "button", "label": "Reply and send", "actions": ["press"], "enabled": True}])
    press = {"tool": "press", "args": {"element": "E20"}}
    assert vc.guarded(press, vc.Map.of(reply), []) == (press, "")
    assert vc.guarded({"tool": "press", "args": {"element": "E21"}}, vc.Map.of(reply), [])[1] == "send"
    reply["window"]["elements"][4]["value"] = "sounds good"  # the "Message #…" text area holds a draft
    asked, reason = vc.guarded(press, vc.Map.of(reply), [])
    assert (reason, asked["args"]["question"]) == ("send", 'Reply all "sounds good"?')
    # Text typed earlier counts as the draft only while the field it went into is on screen (APP-GMAIL-13).
    reply["window"]["elements"][4]["value"] = ""
    typed = _ran({"tool": "type", "args": {"element": "E5", "text": "sounds good see you there"}})
    gone = _ran({"tool": "type", "args": {"element": "E99", "text": "sounds good see you there"}})
    assert vc.guarded(press, vc.Map.of(reply), [typed])[0]["args"]["question"] == 'Reply all "sounds good see you there"?'
    assert vc.guarded(press, vc.Map.of(reply), [gone]) == (press, "")
    ret = {"tool": "key", "args": {"keys": "return"}}
    blank = json.loads(json.dumps(TERMINAL))
    blank["window"]["elements"][0]["value"] = ""
    assert vc.guarded(ret, vc.Map.of(blank), [_ran({"tool": "type", "args": {"element": "E1", "text": "ls"}})])[0]["args"][
        "question"] == 'Send "ls" to the terminal?'
    assert vc.guarded(ret, vc.Map.of(blank), [_ran({"tool": "type", "args": {"element": "E7", "text": "ls"}})])[0]["args"][
        "question"] == "Send that to the terminal?"
    searching = slack()
    searching["window"]["elements"][3].update(value="budget", focused=True)  # "Search Acme"
    assert vc.guarded({"tool": "key", "args": {"keys": "return"}}, vc.Map.of(searching), [])[1] == ""
    composing = slack()
    composing["window"]["elements"][4].update(value="running 5 min late", focused=True)
    got = await _next(models, "tell them I'm late", composing)
    assert got.reason == "send" and got.call["args"]["question"] == 'Send "running 5 min late" in Slack?'
    got = await _next(models, "tell them I'm late", composing)
    assert got.reason == "send" and got.call["args"]["question"] == 'Send now "running 5 min late"?'
    yes = {"call": got.call, "result": {"ok": True, "answer": "yes, send it"}}
    got = await _next(models, "tell them I'm late", composing, [yes])
    assert (got.by, got.call) == ("confirmed", {"tool": "press", "args": {"element": "E6"}}) and models.decided == 3
    # The client's yes flag wins over the words; the confirm call comes back exactly as asked.
    no = {"call": yes["call"], "result": {"ok": True, "answer": "yes... actually no", "yes": False}}
    models.decide.append(("ask", {"question": "What should I change?"}))
    got = await _next(models, "tell them I'm late", composing, [no])
    assert got.call["tool"] == "ask" and got.by == "decisions"
    main_asked = {"call": {"tool": "ask", "args": {"question": "Send?", "confirm": {"tool": "key", "args": {"keys": "return"}}}},
                  "result": {"ok": True, "answer": "sure", "yes": True}}
    got = await _next(models, "tell them I'm late", composing, [main_asked])
    assert got.by == "confirmed" and json.dumps(got.call) == json.dumps({"tool": "key", "args": {"keys": "return"}})


def calendar(guests="Dana Example, Jonas Mockley", rows=(), dialogs=(), to=""):
    """A made-up event editor: a guests field (and a To field), Save and Cancel, File > Save."""
    return {"version": "computer-map.1", "apps": [{"ref": "A3", "name": "Calendar", "front": True, "running": True,
                                                   "windows": [{"ref": "W3", "title": "Planning sync", "focused": True}]}],
            "focus": {"app": "A3", "window": "W3"},
            "window": {"ref": "W3", "structure": [{"ref": "S5", "kind": "group", "name": "Guests"}, *dialogs],
                       "menus": [{"ref": "M2", "path": ["File", "Save"], "enabled": True}],
                       "elements": [
                           {"ref": "E1", "role": "textfield", "label": "Title", "value": "Planning sync", "settable": ["value"]},
                           {"ref": "E2", "role": "textfield", "label": "Add guests", "value": guests, "settable": ["value"]},
                           {"ref": "E3", "role": "button", "label": "Save", "actions": ["press"], "enabled": True},
                           {"ref": "E4", "role": "button", "label": "Cancel", "actions": ["press"], "enabled": True},
                           {"ref": "E5", "role": "textfield", "label": "to", "value": "3:30 PM", "settable": ["value"]},
                           {"ref": "E6", "role": "textfield", "label": "To", "value": to, "settable": ["value"]},
                           *rows]}}


async def test_saving_an_event_with_guests_is_asked_first_and_names_them(monkeypatch):
    # APP-CALENDAR-08: "save it" pressed Save on an event with a guest, which sends invites, with no ask.
    save = {"tool": "press", "args": {"element": "E3"}}
    models = Models(monkeypatch, decide=[("press", {"element": "E3"})] * 4 + [("menu_select", {"menu": "M2"})])
    got = await _next(models, "save it", calendar())
    assert (got.by, got.reason) == ("guard", "send_invites")
    assert got.call["args"] == {"question": "Save and send invites to Dana Example and Jonas Mockley?", "confirm": save}
    # Under a guests section, in the "Add guests" field's place.
    rows = [_row("E7", "Priya Fakename", area="S5"), _row("E8", "Add guests", area="S5"),
            {"ref": "E9", "role": "statictext", "label": "Remove Priya Fakename", "in": "S5"}]
    got = await _next(models, "save it", calendar(guests="", rows=rows))
    assert got.call["args"]["question"] == "Save and send invites to Priya Fakename?"
    # A dialog that offers to send invites, names or not.
    offer = [{"ref": "S6", "kind": "dialog", "name": "Would you like to send invitations to the guests?"}]
    got = await _next(models, "save it", calendar(guests="", dialogs=offer))
    assert (got.reason, got.call["args"]["question"]) == ("send_invites", "Save and send invites?")
    # A To field holding someone sends the form, not invites; a time beside a "to" label is nobody.
    got = await _next(models, "save it", calendar(guests="", to="ops@example.com"))
    assert got.call["args"]["question"] == "Save and send it to ops@example.com?"
    got = await _next(models, "save it", calendar(guests=""))
    assert (got.by, got.call) == ("decisions", {"tool": "menu.select", "args": {"menu": "M2"}})
    # The yes comes back as the save itself.
    asked = {"call": {"tool": "ask", "args": {"question": "Save and send invites?", "confirm": save}},
             "result": {"ok": True, "answer": "yes", "yes": True}}
    got = await _next(models, "save it", calendar(), [asked])
    assert (got.by, got.call) == ("confirmed", save) and models.decided == 5
    # File > Save, cmd+s and Cancel.
    m = vc.Map.of(calendar())
    assert vc.guarded({"tool": "menu.select", "args": {"menu": "M2"}}, m, [])[1] == "send_invites"
    assert vc.guarded({"tool": "key", "args": {"keys": "cmd+s"}}, m, [])[1] == "send_invites"
    assert vc.guarded({"tool": "press", "args": {"element": "E4"}}, m, []) == ({"tool": "press", "args": {"element": "E4"}}, "")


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


async def test_copy_the_link_is_copy_link_even_when_the_model_says_copy(monkeypatch):
    # E33-03: "copy the link" copied the selection's text; copy_link is the page's link.
    models = Models(monkeypatch, decide=[("edit", {"op": "copy"})] * 3 + [("edit", {"op": "copy", "element": "E2"})])
    got = await _next(models, "copy the link", slack())
    assert got.call == {"tool": "copy_link", "args": {}}
    got = await _next(models, "copia el enlace", slack())
    assert got.call == {"tool": "copy_link", "args": {}}
    # Not a link: the copy stands, and so does a copy of a named element.
    got = await _next(models, "copy the email address", slack())
    assert got.call == {"tool": "copy", "args": {}}
    got = await _next(models, "copy the link in that row", slack())
    assert got.call == {"tool": "copy", "args": {"element": "E2"}}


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


async def test_a_suggestion_is_only_an_item_of_a_suggestion_list(monkeypatch):
    # APP-GMAIL-04: "the first suggestion" pressed an inbox row that starts with the same name.
    page = slack(elements=[_row("E30", "Minura Testperson, Launch checklist", area="S2"),
                           {"ref": "E31", "role": "option", "label": "Minura Testperson <minura@example.com>",
                            "actions": ["press"], "enabled": True}])
    models = Models(monkeypatch, decide=[("press", {"element": "E30"}), ("press", {"element": "E31"})],
                    plan=[("ask", {"question": "I don't see a suggestion. Which one?"})])
    got = await _next(models, "pick the first suggestion", page)
    assert got.by == "planning" and "not_a_suggestion" in got.reason and got.call["tool"] == "ask"
    got = await _next(models, "pick the first suggestion", page)
    assert got.call == {"tool": "press", "args": {"element": "E31"}}


async def test_the_app_named_as_the_place_comes_to_the_front_first(monkeypatch):
    # APP-SLACK-01: "open acmehub in slack" acted on the app in front.
    models = Models(monkeypatch, decide=[("press", {"element": "E2"})])
    got = await _next(models, "open acmehub_daily_stats in slack", TERMINAL | {"apps": [*TERMINAL["apps"], *slack()["apps"][:1]]})
    assert (got.by, got.reason, got.call["tool"], got.call["args"]) == ("place", "place_app", "window.focus", {"window": "W1"})
    assert models.decided == 0
    # Once it's in front, or once brought up this run, the decider goes on; a browser named as the place stays put.
    got = await _next(models, "open acmehub_daily_stats in slack", slack())
    assert got.by == "decisions"
    chrome = {"version": "computer-map.1", "apps": [{"ref": "A5", "name": "Google Chrome", "running": True,
                                                     "windows": [{"ref": "W5", "title": "Docs"}]}, *slack()["apps"][:1]],
              "focus": {"app": "A1", "window": "W1"}, "window": slack()["window"]}
    assert vc.place_first("open the pricing page in chrome", vc.Map.of(chrome), []) is None
    assert vc.place_first("open the notes in notes", vc.Map.of(slack()), []) == {
        "tool": "app.open", "args": {"app": "Notes"}, "why": "Notes is where it's done"}
    assert vc.place_first("open it in slack", vc.Map.of(TERMINAL | {"apps": [*TERMINAL["apps"], *slack()["apps"][:1]]}),
                          [_ran({"tool": "window.focus", "args": {"window": "W1"}})]) is None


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


async def test_the_same_failure_twice_or_a_planning_run_not_landing_skips_the_decider(monkeypatch):
    miss = _ran({"tool": "click", "args": {"element": "E2", "how": "click"}}, verified=False, changed=False)
    models = Models(monkeypatch, plan=[("press", {"element": "E2"}), ("menu_select", {"menu": "M1"})])
    got = await _next(models, "open acmehub_daily_stats", slack(), [miss, miss])
    assert (got.reason, got.by, models.decided) == ("same_failure", "planning", 0)
    got = await _next(models, "open acmehub_daily_stats", slack(), [_ran(got.call, verified=False, by="planning")])
    assert got.reason == "planning_run" and got.call == {"tool": "menu.select", "args": {"menu": "M1"}}


async def test_no_model_answers_with_an_ask(monkeypatch):
    models = Models(monkeypatch, decide=[RuntimeError("down")], plan=[RuntimeError("down")])
    got = await _next(models, "open acmehub", slack())
    assert got.by == "guard" and got.call["tool"] == "ask"
    assert got.reason == "decisions_failed: RuntimeError; planning_failed: RuntimeError"
    got = await _next(models, "open acmehub", slack(), access=tool_router.Access(error="no_model"), planning=False)
    assert got.reason == "no_decisions_model; no_planning_model"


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


RESOLVER = json.loads((FIXTURES / "resolver.json").read_text())


@pytest.mark.parametrize("case", RESOLVER["cases"], ids=[c["id"] for c in RESOLVER["cases"]])
def test_the_resolver_eval(case):
    m = vc.Map.of(RESOLVER["maps"][case["map"]])
    target, alternatives = vc.resolve_rules(case["command"], m)
    expect = case["expect"]
    if expect.get("ask"):
        assert target is None and len(alternatives) >= 2
    elif expect.get("none"):
        assert target is None and not alternatives
    else:
        assert target is not None and {k: target.get(k) for k in expect if k != "calls"} == {k: v for k, v in expect.items() if k != "calls"}
        if "calls" in expect:
            assert [c["tool"] for c in vc._calls_to(target, m)] == expect["calls"]


async def test_the_resolver_asks_the_decisions_model_only_when_the_names_dont_settle_it(monkeypatch):
    asked = {}

    async def route(**kwargs):
        asked["choices"] = kwargs["tools"][0]["function"]["parameters"]["properties"]["which"]["x-enum-descriptions"]
        return tool_router.RouterResult(tool_calls=[{"function": {"name": "bring_up", "arguments": json.dumps({"which": "1"})}}],
                                        model=JEV, ms=1, fast_path=False, p=0.8)

    monkeypatch.setattr(tool_router, "route", route)
    desk = RESOLVER["maps"]["desk"]
    got = await vc.resolve("open the spreadsheet", desk, access=ACCESS)
    assert asked["choices"] == {"0": "Numbers: 'budget_2026'", "1": "Numbers: 'headcount_plan'"}
    assert (got.by, got.target, got.model) == ("decisions", {"app": "Numbers", "window": "W8"}, JEV)
    assert [c["tool"] for c in got.calls] == ["window.focus"]
    got = await vc.resolve("go to Slack", desk, access=None)
    assert got.by == "rule" and got.calls == []
    got = await vc.resolve("open the spreadsheet", desk, access=None)
    assert got.by == "none" and len(got.alternatives) == 2


async def test_vision_labels_what_the_tree_misses_in_screen_points():
    class LLM:
        planning_model = "planner-v"

        async def plan(self, **kwargs):
            self.kwargs = kwargs
            call = SimpleNamespace(name="label_elements", input={"items": [
                {"role": "button", "label": "Attach file", "box": [100, 50, 40, 40]},
                {"role": "chart", "label": "weekly signups, rising", "box": [0, 200, 800, 300]},
                {"role": "button", "label": "", "box": [1, 1, 1, 1]}]})
            return SimpleNamespace(tool_calls=[call], model="planner-v")

    llm = LLM()
    got = await vc.vision(request="attach the report", window="W1", region=[500, 300, 400, 300], image="data:image/png;base64,AAAA",
                          image_size=[800, 600], elements=[{"ref": "E6", "label": "Send now", "role": "button", "frame": [600, 320, 20, 20]}],
                          llm=llm)
    assert got.as_response()["merge"] == {"window": "W1", "elements": [
        {"ref": "V1", "role": "button", "label": "Attach file", "frame": [550, 325, 20, 20], "source": "vision"},
        {"ref": "V2", "role": "chart", "label": "weekly signups, rising", "frame": [500, 400, 400, 150], "source": "vision"}]}
    sent = json.loads(llm.kwargs["messages"][0]["content"][-1]["text"])
    assert sent["listed"] == [{"label": "Send now", "role": "button", "box": [200, 40, 40, 40]}]
    bad = await vc.vision(request="x", window="W1", region=[0, 0, 10, 10], image="not-an-image", image_size=[10, 10], elements=[], llm=llm)
    assert bad.as_response()["merge"] is None and bad.reason == "bad_image"


@pytest.fixture
def loop_env(monkeypatch):
    from cowork.api.v1.endpoints import voice as voice_ep
    from cowork.services import computer
    from cowork.services.mindshub_zdr import ZdrState

    state = SimpleNamespace(on=True, desktop=True, usable=True, asked=0)

    async def zdr(request, scope):
        return ZdrState.OFF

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
    monkeypatch.setattr(voice_ep, "get_app_settings", lambda: SimpleNamespace(voice_loop=state.on, voice_v2_enabled=True))
    monkeypatch.setattr(computer, "on_desktop", lambda: state.desktop)
    monkeypatch.setattr(tool_router, "access_for", access_for)
    return state


async def _post(path: str, body: dict) -> httpx.Response:
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.post(f"/api/v1/voice/{path}", headers={"X-MindsHub-Authorization": "Bearer t"}, json=body)


async def test_the_routes_serve_the_map_only_with_the_loop_on(loop_env):
    got = await _post("next", {"contract": "computer-api.1", "goal": "open acmehub", "map": slack()})
    assert got.status_code == 200 and got.json()["contract"] == "computer-api.1" and got.json()["call"]["tool"] == "ask"
    got = await _post("next", {"goal": "open acmehub", "state": {"front_app": "Slack"}})
    assert got.json()["contract"] == "step-loop.1"  # until the client moves to the map
    asked = loop_env.asked
    got = await _post("resolve", {"command": "go to Slack", "map": RESOLVER["maps"]["desk"]})
    assert got.status_code == 200 and got.json()["by"] == "rule" and loop_env.asked == asked  # a named target asks no model
    got = await _post("vision", {"request": "x", "region": [0, 0, 10, 10], "image": "data:image/png;base64,AA", "image_size": [10, 10]})
    assert got.status_code == 200 and got.json()["merge"] is None and got.json()["reason"] == "no_planning_model"
    got = await _post("next", {"goal": "open acmehub", "run_id": "r1", "map": {**slack(), "digest": "d1"}})
    assert got.status_code == 200
    assert (await _post("next", {"goal": "open acmehub", "run_id": "r1", "map": {"digest": "d1"}})).status_code == 200
    got = await _post("next", {"goal": "open acmehub", "run_id": "r1", "map": {"digest": "d2"}})
    assert got.status_code == 409 and got.json()["detail"]["code"] == "map_resend"
    loop_env.on = False
    for path, body in (("next", {"goal": "x", "map": {}}), ("resolve", {"command": "x"})):
        assert (await _post(path, body)).status_code == 404
    loop_env.on, loop_env.usable = True, False
    assert (await _post("resolve", {"command": "x"})).status_code == 403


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
                              planning=models.planning, decider="simple", screen=screen)


async def test_the_simple_decider_brings_up_a_window_or_an_app_by_the_decisions_models_pick(monkeypatch):
    models = SimpleModels(monkeypatch, picks=["bring_up", "W2", "bring_up", "app:Notes", "bring_up", "ask"])
    got = await _simple(models, "go to the pebble terminal", slack())
    assert (got.branch, got.by, got.call["tool"], got.call["args"]) == ("bring_up", "decisions", "window.focus", {"window": "W2"})
    assert models.offered == [["route"], ["bring_up"]] and not models.planned
    got = await _simple(models, "open notes", slack())
    assert got.call["tool"] == "app.open" and got.call["args"] == {"app": "Notes"}
    got = await _simple(models, "bring up the other thing", slack())
    assert got.call["tool"] == "ask" and got.as_response()["branch"] == "bring_up"
    # The default decider is unchanged: no branch in its answer.
    assert "branch" not in vc.Next(call={"tool": "ask", "args": {}}).as_response()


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


async def test_the_route_takes_the_simple_decider_only_when_asked(loop_env, monkeypatch):
    seen = []

    async def simple(**kwargs):
        seen.append("simple")
        return vc.Next(call={"tool": "ask", "args": {"question": "?"}}, by="guard", branch="act")

    monkeypatch.setattr(vc, "simple_call", simple)
    got = await _post("next", {"goal": "open acmehub", "map": slack(), "decider": "simple"})
    assert got.status_code == 200 and got.json()["branch"] == "act" and seen == ["simple"]
    for other in ({}, {"decider": "fancy"}):
        got = await _post("next", {"goal": "open acmehub", "map": slack(), **other})
        assert got.status_code == 200 and "branch" not in got.json() and seen == ["simple"]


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
    vc.record_round(out, "simple")
    row = json.loads((tmp_path / vc.ROUND_LOG).read_text().strip())
    assert {k: row[k] for k in ("decider", "branch", "tool", "by", "ms", "reason", "ref", "role")} == {
        "decider": "simple", "branch": "in_window", "tool": "type", "by": "planning", "ms": 42,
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


async def test_a_question_about_the_screen_is_read_then_answered_from_the_items(monkeypatch, caplog, tmp_path):
    # Smoke test 2: "tell me about today's performance compared to yesterday" pressed pageup 12 times and kept nothing.
    goal = "tell me about today's performance compared to yesterday"
    read = {"ref": "S2", "direction": "up", "until": {"divider": "Yesterday"}}
    models = SimpleModels(monkeypatch, picks=["read", "read"], plans=[
        ("read", read), ("answer", {"text": "Today 1,388 signups and $9,020 revenue, up from 1,204 and $8,310 yesterday."})])
    got = await _simple(models, goal, slack())
    assert (got.branch, got.by) == ("read", "planning")
    assert got.call == {"tool": "read", "args": {**read, "max_items": 60, "max_ms": 8000}}
    names, state, system = models.planned[0]
    assert {"read", "answer", "ask", "scroll"} <= set(names) and not {"press", "type", "note"} & set(names)
    assert system == vc.READ_SYSTEM and "items_read" not in state
    done_read = {"call": got.call, "by": "planning", "result": {"ok": True, "verified": True, "items": READ_ITEMS,
                                                                "dividers": ["Today", "Yesterday"], "reached": "divider"}}
    with caplog.at_level(logging.DEBUG):
        got = await _simple(models, goal, slack(), [done_read])
    assert got.call["tool"] == "answer" and got.items_read == 4 and got.reason == ""
    assert models.planned[1][1]["items_read"][3]["text"].startswith("Daily stats: 1,388")
    monkeypatch.setattr(vc, "round_log_path", lambda: tmp_path / vc.ROUND_LOG)
    vc.record_round(got, "simple")
    logged = (tmp_path / vc.ROUND_LOG).read_text() + caplog.text
    assert json.loads((tmp_path / vc.ROUND_LOG).read_text())["items_read"] == 4
    assert "1,388" not in logged and "statsbot" not in logged and "signups" not in logged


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


async def test_a_confirmed_send_is_followed_by_a_report_of_what_changed(monkeypatch, tmp_path, caplog):
    # Smoke test 4: after the confirmed Return the run went to read (nothing_read) and asked "I'm not sure what to do".
    goal = "type what's the build status? into the chat and send it"
    reply = [{"author": "assistant", "text": "The last build passed in 4 minutes; 2 tests were skipped."}]
    models = SimpleModels(monkeypatch, plans=[("answer", {"text": "Sent. It replied the last build passed in 4 minutes."})])
    with caplog.at_level(logging.DEBUG):
        got = await _simple(models, goal, TERMINAL, _sent_history({"settled": True, "cleared": True, "items": reply}))
    assert (got.branch, got.by, got.call) == ("act", "planning", {"tool": "answer", "args": {
        "text": "Sent. It replied the last build passed in 4 minutes."}})
    assert not models.offered and models.planned[0][0] == ["answer"] and models.planned[0][2] == vc.REPORT_SYSTEM
    assert models.planned[0][1]["after_send"]["items"][0]["text"].startswith("The last build passed")
    monkeypatch.setattr(vc, "round_log_path", lambda: tmp_path / vc.ROUND_LOG)
    vc.record_round(got, "simple")
    assert "build passed" not in (tmp_path / vc.ROUND_LOG).read_text() + caplog.text
    # An answer the output doesn't hold falls back to the plain report.
    models = SimpleModels(monkeypatch, plans=[("answer", {"text": "Sent. It says 12 tests failed."})])
    got = await _simple(models, goal, TERMINAL, _sent_history({"settled": True, "cleared": True, "items": reply}))
    assert got.call["args"]["text"] == "Sent. There's new output on screen." and got.reason == "sent_report; not_grounded"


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
                             map_=TERMINAL, history=[typed], access=ACCESS, planning=models.planning, decider="simple")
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
                               planning=models.planning, decider="simple", run_key="owner-1:run-7")
    assert first.call["tool"] == "answer" and first.call["args"]["text"] == "Sent."
    later = await vc.next_call(goal="ask it", corrections=["what did it say"], map_=TERMINAL, history=history, access=ACCESS,
                               planning=models.planning, decider="simple", run_key="owner-1:run-7")
    assert (later.by, later.reason, later.call["tool"]) == ("guard", "already_reported", "done")
    other = await vc.next_call(goal="ask it", corrections=[], map_=TERMINAL, history=history, access=ACCESS,
                               planning=models.planning, decider="simple", run_key="owner-1:run-8")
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
    for decider in ("", "simple"):
        nxt = await vc.next_call(goal="send hi", corrections=[], access=None, map_={"elements": []}, decider=decider or "default",
                                 history=[{"call": ask, "result": {"ok": True, "answer": "ok wait, don't send it"}}])
        assert nxt.call["tool"] == "ask" and nxt.call["args"]["confirm"] == send and nxt.by == "guard"
        nxt = await vc.next_call(goal="send hi", corrections=[], access=None, map_={"elements": []}, decider=decider or "default",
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


def test_a_tab_by_number_or_next_and_previous_is_a_key_both_deciders_know():
    """A tabbed app's Nth tab that isn't in the map (the smoke test's "second-to-last tab in Terminal"): the keys are
    in the key tool's enum and both prompts say how to use them; none of them is a send or delete shortcut."""
    for keys in (*(f"cmd+{n}" for n in range(1, 10)), "cmd+shift+[", "cmd+shift+]"):
        assert keys in vc.KEYS
        call = {"tool": "key", "args": {"keys": keys}}
        assert vc.guarded(call, vc.Map.of(slack()), []) == (call, "")
    from cowork.services import voice_loop

    assert vc.TAB_RULE in vc.SYSTEM and vc.TAB_RULE in vc.SIMPLE_SYSTEM and vc.TAB_RULE in voice_loop.SYSTEM
    key_tool = next(t for t in vc.build_tools(vc.Map.of(slack()), "go to the second-to-last tab", [], [],
                                              choices=vc.PLAN_CHOICES).tools if t["function"]["name"] == "key")
    assert "cmd+9" in key_tool["function"]["parameters"]["properties"]["keys"]["enum"]
