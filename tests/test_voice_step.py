"""Step-by-step voice (ENG-5770): one instruction -> one macro from step_macros.json (voice_step), its CLI and
/api/v1/voice/step."""

from __future__ import annotations

import hashlib
import io
import json
import time
from types import SimpleNamespace

import httpx
import pytest

from cowork.server import create_app
from cowork.services import tool_router, voice_step

CONTRACT_SHA = "b5c81da6482565212bdfb676ead0ed611acf3cc5d8948fe1ec9a118e89440015"
NAMES = ["Minura Example", "Dana Example", "acme-daily-stats", "general"]
SLACK = {"front_app": "Slack", "screen_names": NAMES, "memory": {"last_place": {"app": "Slack"}}}


def test_the_contract_is_the_one_shared_with_the_client():
    assert hashlib.sha256(voice_step.CONTRACT_PATH.read_bytes()).hexdigest() == CONTRACT_SHA


def _macros() -> set[str]:
    doc = voice_step.contract()
    return set(doc["macros"]) | set(doc["meta"])


ROWS = [
    # (say, context, macro, params subset, place subset)
    ("open Slack", {}, "app_open", {"app": "Slack"}, {}),
    ("bring Slack to the front", {}, "app_open", {"app": "Slack"}, {}),
    ("the other Chrome window", {}, "window_pick", {"app": "Chrome", "which": "other"}, {}),
    ("the Slack window on my second screen", {}, "window_pick", {"which": "display:2"}, {}),
    ("go back to the previous app", {}, "go_back", {}, {}),
    ("go to desktop 2", {}, "desktop_switch", {"n": 2}, {}),
    ("show the desktop", {}, "overview", {"kind": "show_desktop"}, {}),
    ("make it full screen", {}, "window_state", {"state": "fullscreen"}, {}),
    ("put Slack on the right", {}, "window_place", {"where": "right"}, {"app": "Slack"}),
    ("move this window to desktop 3", {}, "window_to_desktop", {"n": 3}, {}),
    ("quit Zoom", {}, "close", {"what": "app", "app": "Zoom"}, {}),
    ("scroll up in the chat", {}, "scroll", {"dir": "up", "area": "messages"}, {}),
    ("scroll until you see the budget row", {}, "scroll_find", {"text": "budget"}, {}),
    ("click Send", {}, "click", {"label": "Send"}, {}),
    ("the second link", {}, "click", {"nth": 2, "of": "link"}, {}),
    ("the last message", {}, "click", {"nth": -1}, {}),
    ("right-click the file", {}, "click", {"button": "right"}, {}),
    ("type hello", {}, "type_text", {"text": "hello"}, {}),
    ("replace it with M I N U R A", {}, "replace_text", {"text": "MINURA"}, {}),
    ("delete the last word", {}, "edit_text", {"op": "delete_word"}, {}),
    ("press Enter", {}, "submit", {}, {}),
    ("search Slack for budget", {}, "search", {"text": "budget"}, {"app": "Slack"}),
    ("open my DM with Dana", SLACK, "open_place", {"name": "Dana Example", "kind": "dm"}, {}),
    ("open the conversation I have with Menorah", SLACK, "open_place", {"name": "Minura Example"}, {}),
    ("go to #acme-daily-stats", SLACK, "open_place", {"name": "acme-daily-stats", "kind": "channel"}, {}),
    ("down arrow three times", {}, "press_keys", {"combo": "down", "repeat": 3}, {}),
    ("hit cmd K", {}, "press_keys", {"combo": "cmd+k"}, {}),
    ("choose Team in the plan menu", {}, "pick_option", {"option": "Team"}, {}),
    ("turn off notifications", {}, "toggle", {"label": "notifications", "on": False}, {}),
    ("click Export in the File menu", {}, "menu", {"path": ["File", "Export"]}, {}),
    ("go to tab 3", {}, "tab", {"op": "index", "index": 3}, {}),
    ("go to example.com", {}, "browse", {"op": "url", "url": "example.com"}, {}),
    ("find 'invoice' on this page", {}, "find_on_page", {"text": "invoice"}, {}),
    ("sort by date", {}, "list_rows", {"op": "sort", "column": "date"}, {}),
    ("move the card to Done", {}, "drag", {"what": "card", "to": "Done"}, {}),
    ("don't save", {}, "dialog", {"button": "dont_save"}, {}),
    ("open Downloads", {}, "files", {"op": "open_folder", "name": "Downloads"}, {}),
    ("copy the link", {}, "clipboard", {"op": "copy_link"}, {}),
    ("turn on Do Not Disturb", {}, "system", {"op": "dnd_on"}, {}),
    ("what does it say", {}, "look", {}, {}),
    ("close the Acme stock widget", {}, "widget_close", {"title": "Acme stock"}, {}),
    ("scroll down in the Acme revenue widget", {}, "widget_scroll", {"dir": "down"}, {}),
    ("research CRM pricing and then write a summary", {}, "anton", {}, {}),
    ("stop", {}, "stop", {}, {}),
    ("in Slack", {}, "scope", {}, {"app": "Slack"}),
    ("in Slack, search for Dana", {}, "search", {"text": "Dana"}, {"app": "Slack"}),
]


@pytest.mark.parametrize(("say", "context", "macro", "params", "place"), ROWS, ids=[r[0] for r in ROWS])
def test_one_instruction_is_one_macro(say, context, macro, params, place):
    got = voice_step.pick_rules(say, context)
    assert got is not None and got.macro == macro, got
    assert got.macro in _macros()
    assert {k: got.params.get(k) for k in params} == params
    assert {k: got.place.get(k) for k in place} == place


def test_messages_while_slack_is_discussed_are_slacks_dms_never_the_messages_app():
    got = voice_step.pick_rules("go to messages", SLACK)
    assert (got.macro, got.params, got.place) == ("open_view", {"view": "Direct messages"}, {"app": "Slack"})
    assert voice_step.pick_rules("open Messages", {"front_app": "Finder"}).params == {"app": "Messages"}


def test_corrections_replace_the_last_macros_value_and_rerun_it():
    ctx = {**SLACK, "memory": {**SLACK["memory"], "last_value": "Menorah", "candidates": ["Minura Example", "Mina Example"],
                               "last_macro": {"macro": "search", "params": {"text": "Menorah"}}}}
    got = voice_step.pick_rules("no, M I N U R A", ctx)
    assert (got.macro, got.params, got.spelled) == ("correct", {"value": "MINURA"}, "MINURA")
    assert got.rerun == {"macro": "search", "params": {"text": "MINURA"}}
    other = voice_step.pick_rules("the other one", ctx)
    assert other.macro == "correct" and other.rerun == {"macro": "search", "params": {"text": "Mina Example"}}
    assert voice_step.pick_rules("type it", ctx).params == {"text": "Menorah"}
    assert voice_step.pick_rules("you didn't type anything", ctx).macro == "recheck"
    last_scroll = {"memory": {"last_macro": {"macro": "scroll", "params": {"dir": "down", "amount": "bit"}}}}
    again = voice_step.pick_rules("more", last_scroll)
    assert again.macro == "repeat" and again.rerun["params"]["amount"] == "page"
    assert voice_step.pick_rules("a bit more", last_scroll).rerun["params"]["amount"] == "bit"


def test_okay_after_an_offer_runs_it_and_no_after_an_either_or_asks():
    offer = {"macro": "open_place", "params": {"name": "Minura Example", "kind": "dm"}}
    got = voice_step.pick_rules("okay", {"memory": {"offer": offer}})
    assert got.macro == "yes" and got.rerun == offer and not got.params
    no = voice_step.pick_rules("no", {"memory": {"question": {"kind": "either_or", "options": ["Mina", "Minura"]}}})
    # Neither of the two: ask for the name, offering to take it spelled.
    assert no.macro == "ask" and no.params == {"question": "name", "offer_spelling": True}


def test_letters_said_one_by_one_are_one_word():
    assert voice_step.spelled_word("no, it's M I N U R A") == "MINURA"
    assert voice_step.spelled_word("em eye en you ar ay") == "MINURA"
    assert voice_step.spelled_word("M-I-N-U-R-A please") == "MINURA"
    assert voice_step.spelled_word("I want a coffee") is None


def test_every_rule_pick_is_a_contract_macro():
    for say, context, *_ in ROWS:
        got = voice_step.pick_rules(say, context)
        assert got.macro in _macros(), say
    assert {t["function"]["name"] for t in voice_step.model_tools()} == _macros()


def test_the_rules_are_linear():
    for text in ["click " + "a " * 3000, "M " * 1500, "in " * 2000 + "Slack", "search for " + "x" * 5000,
                 "scroll until you see " + "the " * 2000, "open my DM with " + "a" * 5000]:
        started = time.monotonic()
        voice_step.pick_rules(text, SLACK)
        assert time.monotonic() - started < 1.0, text[:40]


async def test_the_model_is_asked_only_when_the_rules_are_unsure(monkeypatch):
    calls = []

    async def route(**kwargs):
        calls.append(kwargs)
        return tool_router.RouterResult(tool_calls=[{"id": "r", "type": "function", "function": {
            "name": "click", "arguments": json.dumps({"label": "Minura Example"})}}], model="m", ms=1, fast_path=False,
            chosen="click", p=0.9)

    monkeypatch.setattr(tool_router, "route", route)
    access = tool_router.Access(target=object(), model="the-persons-model")
    sure = await voice_step.pick("open Slack", {}, access=access)
    assert sure.by == "rule" and not calls
    unsure = await voice_step.pick("Menorah", SLACK, access=access)
    assert (unsure.macro, unsure.by, len(calls)) == ("click", "model", 1)
    assert calls[0]["model"] == "the-persons-model" and calls[0]["purpose"] == "voice_step"
    offline = await voice_step.pick("Menorah", SLACK)
    assert offline.macro == "ask" and offline.error == "no_model"


def test_the_gate_keeps_clear_matches_and_sends_doubtful_ones():
    screen = {"front_app": "Finder", "apps": ["Finder", "Slack"], "screen_names": ["Documents", "Downloads", "Projects"]}
    for say in ["open Slack", "open the Downloads folder", "scroll down"]:
        assert voice_step.model_gate(say, voice_step.pick_rules(say, screen), screen) == "", say
    for say, why in [("no, the other one", "reference"), ("search for M I N U R A", "spelled"),
                     ("open the Projetcs folder", "name"), ("Menorah", "unsure")]:
        assert voice_step.model_gate(say, voice_step.pick_rules(say, screen), screen) == why, say


async def test_the_models_params_fill_the_rules_step_and_names_take_the_screens_spelling(monkeypatch):
    answer = {}

    async def route(**kwargs):
        return tool_router.RouterResult(tool_calls=[{"id": "r", "type": "function", "function": answer}], model="m", ms=1,
                                        fast_path=False, chosen=answer["name"], p=0.9)

    monkeypatch.setattr(tool_router, "route", route)
    access = tool_router.Access(target=object(), model="the-persons-model")
    screen = {"front_app": "Finder", "apps": ["Finder"], "screen_names": ["Documents", "Downloads", "Projects"]}
    ruled = voice_step.pick_rules("open the Projetcs folder", screen)
    answer.update(name=ruled.macro, arguments=json.dumps({"name": "projects"}))
    got = await voice_step.pick("open the Projetcs folder", screen, access=access)
    assert (got.macro, got.by, got.model, got.asked) == (ruled.macro, "model", "the-persons-model", "name")
    assert got.params["name"] == "Projects" and got.params["op"] == ruled.params["op"]
    answer.update(name="scroll", arguments=json.dumps({"dir": "down"}))  # only a name was in doubt: the step stands
    kept = await voice_step.pick("open the Projetcs folder", screen, access=access)
    assert (kept.macro, kept.by, kept.model) == (ruled.macro, "rule", "the-persons-model")


def test_a_model_name_takes_the_screens_spelling_only_when_it_is_that_name():
    screen = {"screen_names": ["Quarterly Report – draft", "Notes"], "apps": ["Finder"]}
    longer = voice_step.Pick("click", {"label": "report"})
    voice_step._on_screen_names(longer, screen)
    assert longer.params["label"] == "report"  # never a longer name that only contains it
    same = voice_step.Pick("click", {"label": "NOTES"})
    voice_step._on_screen_names(same, screen)
    assert same.params["label"] == "Notes"


def test_the_model_fills_only_what_the_rules_left_out():
    screen = {"screen_names": ["Projects", "Archive"]}
    got = voice_step._filled("click", {"label": "Archive"}, {"label": "", "there": True, "button": "left"}, screen)
    assert got == {"label": "Archive"}  # an empty value and optional flags the rules didn't set change nothing
    assert voice_step._filled("search", {}, {"text": "lamps"}, screen) == {"text": "lamps"}  # a required param
    assert voice_step._filled("type_text", {"text": "hi", "field": "Subject"}, {"text": "hi", "field": None}, screen) == {
        "text": "hi", "field": "Subject"}
    assert voice_step._filled("click", {"label": "Projetcs"}, {"label": "Projects"}, screen) == {"label": "Projects"}
    assert voice_step._filled("click", {"label": "arch"}, {"label": "Archive"}, screen) == {"label": "arch"}


async def test_the_rules_step_stands_when_the_gate_doubted_only_its_params(monkeypatch):
    async def route(**kwargs):
        return tool_router.RouterResult(tool_calls=[{"id": "r", "type": "function", "function": {
            "name": "correct", "arguments": json.dumps({"wrong_target": False})}}], model="m", ms=1, fast_path=False,
            chosen="correct", p=0.9)

    monkeypatch.setattr(tool_router, "route", route)
    access = tool_router.Access(target=object(), model="the-persons-model")
    got = await voice_step.pick("search for Q U I L T", {"front_app": "Finder"}, access=access)
    assert (got.macro, got.params, got.asked, got.by) == ("search", {"text": "QUILT"}, "spelled", "rule")


def test_the_batch_cli_reads_requests_and_writes_replies(monkeypatch, capsys):
    lines = [{"id": "c1", "say": "open Slack", "context": {"front_app": "Finder"}},
             {"id": "c2", "say": "no, M I N U R A", "context": {"memory": {"last_macro": {"macro": "search", "params": {
                 "text": "Menorah"}}}}}]
    monkeypatch.setattr("sys.stdin", io.StringIO("\n".join(json.dumps(x) for x in lines) + "\n"))
    from evals.voice_agent import step_cli

    assert step_cli._main(["pick", "--rules-only"]) == 0
    out = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert [(o["id"], o["macro"]) for o in out] == [("c1", "app_open"), ("c2", "correct")]
    assert out[1]["rerun"] == {"macro": "search", "params": {"text": "MINURA"}} and out[1]["spelled"] == "MINURA"


@pytest.fixture
def step_env(monkeypatch):
    from cowork.api.v1.endpoints import voice as voice_ep
    from cowork.services import computer
    from cowork.services.mindshub_zdr import ZdrState

    state = SimpleNamespace(enabled=True, desktop=True, usable=True, asked=0)

    async def zdr(request, scope):
        return ZdrState.OFF

    async def usable(scope, z):
        return state.usable

    async def access_for(scope, **kwargs):
        state.asked += 1
        return tool_router.Access(error="no_model")

    monkeypatch.setattr(voice_ep, "_zdr_state", zdr)
    monkeypatch.setattr(voice_ep, "_computer_usable", usable)
    monkeypatch.setattr(voice_ep, "get_app_settings", lambda: SimpleNamespace(voice_v2_enabled=state.enabled))
    monkeypatch.setattr(computer, "on_desktop", lambda: state.desktop)
    monkeypatch.setattr(tool_router, "access_for", access_for)
    return state


async def _step(body: dict) -> httpx.Response:
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.post("/api/v1/voice/step", headers={"X-MindsHub-Authorization": "Bearer t"}, json=body)


async def test_the_step_route_picks_one_macro_on_the_desktop_with_v2_on(step_env):
    got = await _step({"say": "in Slack, search for Dana", "context": {"front_app": "Finder"}})
    assert got.status_code == 200 and got.json()["macro"] == "search" and got.json()["place"] == {"app": "Slack"}
    assert step_env.asked == 0  # a sure rule never resolves the model
    got = await _step({"say": "Menorah", "context": SLACK})
    assert got.json()["macro"] == "ask" and step_env.asked == 1
    got = await _step({"say": "no, the other one", "context": {"front_app": "Finder"}})
    assert got.json()["macro"] == "correct" and step_env.asked == 2  # a sure rule the gate doubts resolves it too
    step_env.enabled = False
    assert (await _step({"say": "open Slack"})).status_code == 404
    step_env.enabled, step_env.desktop = True, False
    assert (await _step({"say": "open Slack"})).status_code == 404
    step_env.desktop, step_env.usable = True, False
    assert (await _step({"say": "open Slack"})).status_code == 403
    step_env.usable = True
    assert (await _step({"say": "x", "context": {"blob": "x" * 70_000}})).status_code == 422


WINDOWS = [{"app": "Chrome", "title": "Invoices – Acme Billing"}, {"app": "Ledger", "title": "budget_2026"},
           {"app": "Ledger", "title": "headcount_plan"}, {"app": "Slack", "title": "Slack – Huddle: launch-q1"}]


def test_a_window_by_its_title_from_the_screen_and_an_ask_when_two_fit():
    ctx = {"front_app": "Finder", "apps": ["Chrome", "Ledger", "Slack", "Finder"], "windows": WINDOWS}
    got = voice_step.pick_rules("go to the budget spreadsheet", ctx)
    assert (got.macro, got.params, got.place) == ("window_pick", {"app": "Ledger", "title": "budget_2026"}, {"app": "Ledger"})
    got = voice_step.pick_rules("show me the window with the invoices", ctx)
    assert got.params == {"app": "Chrome", "title": "Invoices"}
    two = voice_step.pick_rules("open the window with the spreadsheet", ctx)
    assert two.macro == "ask" and len(two.alternatives) == 2


def test_spoken_urls_spanish_clicks_and_spelled_text_with_words():
    assert voice_step.pick_rules("go to docs dot example dot com slash start", {"front_app": "Chrome"}).params == {
        "op": "url", "url": "docs.example.com/start"}
    got = voice_step.pick_rules("abre el tercer resultado", {"front_app": "Finder"})
    assert (got.macro, got.params) == ("click", {"nth": 3, "of": "result", "open": True})
    got = voice_step.pick_rules("in the name field type M I N U R A space Example", {"front_app": "Form Lab"})
    assert (got.macro, got.params) == ("type_text", {"text": "Minura Example", "field": "Name"})


def test_send_asks_first_unless_already_a_yes_or_nothing_to_send():
    ctx = {"front_app": "Slack", "focused": "composer", "value": "running late",
           "screen_names": ["DM with Dana Example"]}
    got = voice_step.pick_rules("send it", ctx)
    assert (got.macro, got.params) == ("confirm", {"action": "send", "text": "running late", "to": "Dana Example"})
    assert voice_step.pick_rules("sí, mándalo", ctx).macro == "submit"
    assert voice_step.pick_rules("send it", {**ctx, "value": ""}).macro == "submit"


def test_widgets_by_rule_and_the_previous_app_from_history():
    ctx = {"front_app": "Slack", "widgets": ["Daily signups"]}
    got = voice_step.pick_rules("pon el widget en todos los escritorios", ctx)
    assert (got.macro, got.params) == ("widget_move", {"title": "Daily signups", "to": "all"})
    got = voice_step.pick_rules("take me back", {"front_app": "Ledger", "memory": {"app_history": ["Slack@1", "Ledger@2"]}})
    assert (got.macro, got.place) == ("go_back", {"app": "Slack"})
    got = voice_step.pick_rules("go to view and then show path bar", {"front_app": "Finder"})
    assert (got.macro, got.params) == ("menu", {"path": ["View", "Show Path Bar"]})


def test_step_macros_3_params_counts_find_direction_targets_and_order():
    ctx = {"front_app": "Notepad Lab"}
    assert voice_step.pick_rules("delete the last two words", ctx).params == {"op": "delete_word", "count": 2}
    assert voice_step.pick_rules("go to the end of the line", ctx).params == {"op": "move_cursor", "to": "line_end"}
    got = voice_step.pick_rules("replace Tuesday with Wednesday", {"front_app": "Form Lab", "focused": "Notes"})
    assert got.params == {"text": "Wednesday", "find": "Tuesday", "field": "Notes"}
    assert voice_step.pick_rules("previous match", {"front_app": "Chrome"}).params == {"next": True, "dir": "previous"}
    assert voice_step.pick_rules("paste it in the search box", {"front_app": "Slack"}).params == {"op": "paste", "into": "Search"}
    got = voice_step.pick_rules("close the pricing tab", {"front_app": "Chrome", "screen_names": ["Pricing – Acme Example"]})
    assert got.params == {"what": "tab", "title": "Pricing – Acme Example"}
    got = voice_step.pick_rules("sort by size biggest first", {"front_app": "Finder", "screen_names": ["Name", "Size"]})
    assert got.params == {"op": "sort", "column": "Size", "order": "descending"}
    assert voice_step.pick_rules("select rows 2 through 4", {"front_app": "Ledger"}).params == {"op": "select_many", "rows": [2, 3, 4]}
    got = voice_step.pick_rules("open the group chat with dana and minura", {
        "front_app": "Slack", "screen_names": ["Dana Example", "Minura Example", "Dana Example, Jonas Mock, Minura Example"]})
    assert got.params == {"name": "Dana Example, Jonas Mock, Minura Example", "kind": "group_dm"}
    got = voice_step.pick_rules("in the widget's ask box type add a weekly total", {"front_app": "Slack", "widgets": ["Daily signups"]})
    assert got.params == {"title": "Daily signups", "change": "add a weekly total", "send": False}


def test_a_control_in_a_shown_widget_is_widget_set():
    ctx = {"front_app": "Slack", "widgets": ["Daily signups"], "widgets_shown": ["Daily signups"]}
    got = voice_step.pick_rules("move the slider, the one that says point at x, to 3", ctx)
    assert (got.macro, got.params) == ("widget_set", {"title": "Daily signups", "label": "point at x", "value": "3"})


def test_whitespace_runs_stay_linear():
    """The patterns use single spaces on one-spaced text: long runs of spaces or tabs never slow the rules down."""
    voice_step.pick_rules("open Slack", {"front_app": "Slack"})  # the first call's compiles aren't the patterns' cost
    started = time.perf_counter()
    for text in [" " * 5000 + "x", "para" + " " * 5000, "es " + "  " * 2500, "no " + "\t\t" * 2500, "in " + "a " * 2000 + "!",
                 "Slack " + " " * 4000 + "and", "right click " + "a " * 2000, "m i n u r a" + " underscore" * 500]:
        voice_step.pick_rules(text, {"front_app": "Slack"})
        voice_step.spelled_word(text)
    assert time.perf_counter() - started < 1.5  # a polynomial pattern takes many seconds here; a busy CI runner, under one


def test_full_pipeline_shapes():
    """What the client's runner needs: the focused field, a said yes, pronoun targets left to the client, one search."""
    focus = {"front_app": "Slack", "focused": "Search", "value": "budget q3"}
    assert voice_step.pick_rules("clear it", focus).params == {"field": "Search"}
    got = voice_step.pick_rules("replace the query with M I N U R A and search", {**focus, "value": "Menorah"})
    assert (got.macro, got.params) == ("search", {"text": "MINURA"})
    assert voice_step.pick_rules("change the search to budget and search", focus).macro == "search"
    chat = {"front_app": "Slack", "focused": "composer", "value": "draft is ready", "memory": {"offer": {"say": "Send it?"}}}
    assert (voice_step.pick_rules("ok send", chat).params) == {"confirmed": True}
    assert voice_step.pick_rules("rename it to Q4", {"front_app": "Finder"}).params == {"action": "rename", "to": "Q4"}
    assert voice_step.pick_rules("right-click the file", {"front_app": "Finder"}).params == {"button": "right"}
    assert voice_step.pick_rules("arrastra el archivo al escritorio", {"front_app": "Finder"}).params == {"to": "Desktop"}
    assert voice_step.pick_rules("haz doble clic en la carpeta Projects", {"front_app": "Finder"}).params["label"] == "Projects"
    widget = {"front_app": "Slack", "memory": {"last_macro": {"macro": "widget_change", "place": {"app": "Cowork"}}}}
    assert voice_step.pick_rules("now send it", widget).place == {"app": "Cowork"}


def test_step_macros_5_counts_neighbour_rows_save_sheet_and_tab_titles():
    assert voice_step.pick_rules("zoom out twice", {"front_app": "Chrome"}).params == {"label": "zoom", "step": "down", "count": 2}
    assert voice_step.pick_rules("zoom in", {"front_app": "Chrome"}).params == {"label": "zoom", "step": "up"}
    rows = {"front_app": "Ledger", "screen_names": ["Dana Example", "Donna Placeholder"],
            "memory": {"last_object": {"kind": "row", "name": "Dana Example"}}}
    assert voice_step.pick_rules("the one below", rows).params == {"op": "select", "label": "Donna Placeholder"}
    sheet = {"front_app": "Notepad Lab", "screen_names": ["body", "Don't Save", "Cancel", "Save"]}
    assert (voice_step.pick_rules("hit save", sheet).macro, voice_step.pick_rules("hit save", sheet).params) == ("dialog", {"button": "save"})
    form = {"front_app": "Form Lab", "screen_names": ["Cancel", "Save changes"]}
    assert voice_step.pick_rules("hit save", form).params == {"label": "Save changes"}
    tabs = {"front_app": "Chrome", "screen_names": ["Acme Docs – Getting started", "Pricing – Acme Example", "Pricing", "Docs"]}
    assert voice_step.pick_rules("close the pricing tab", tabs).params == {"what": "tab", "title": "Pricing – Acme Example"}
    assert voice_step.pick_rules("Go to Slack, search, type M", {"front_app": "Slack", "apps": ["Slack"]}).params == {"text": "M"}


def test_widget_place_rows_and_named_options():
    assert voice_step.pick_rules("close the tab", {"front_app": "Chrome"}).params == {"what": "tab"}
    rows = {"front_app": "Ledger", "screen_names": ["Dana Example", "Minura Testperson", "Donna Placeholder"]}
    assert voice_step.pick_rules("select dana's row and minura's row too", rows).params["labels"] == ["Dana Example", "Minura Testperson"]
    radio = {"front_app": "Form Lab", "memory": {"last_object": {"kind": "radio_group", "name": "Size"}}}
    assert voice_step.pick_rules("select the second option", radio).params == {"nth": 2, "menu": "Size"}
    shown = {"front_app": "Slack", "widgets": ["Daily signups"], "widgets_shown": ["Daily signups"]}
    assert voice_step.pick_rules("uh in the widget", shown).place == {"app": "Cowork", "window": "widget: Daily signups"}
    there = {"front_app": "Slack", "widgets": ["Daily signups"], "memory": {"last_place": {"app": "Cowork", "window": "widget: Daily signups"}}}
    got = voice_step.pick_rules("sort the list by name", there)
    assert (got.macro, got.params) == ("widget_change", {"title": "Daily signups", "change": "sort the list by name", "send": True})
    after = {"front_app": "Slack", "widgets": ["Daily signups"], "memory": {"last_macro": {"macro": "widget_show"}}}
    assert voice_step.pick_rules("scroll down", after).macro == "widget_scroll"
    closed = {"front_app": "Slack", "widgets": ["Daily signups"], "memory": {"last_macro": {"macro": "widget_close"}}}
    assert voice_step.pick_rules("scroll down", closed).macro == "scroll"


def test_a_key_widget_is_not_the_place_after_an_app_step():
    ctx = {"front_app": "Slack", "ours_front": "widget", "widgets": ["Daily signups"],
           "memory": {"last_place": {"app": "Slack"}, "last_macro": {"macro": "open_place", "params": {"name": "acme_daily_stats"}}}}
    assert voice_step.pick_rules("scroll down", ctx).macro == "scroll"


def test_bare_search_filters_telegraphic_and_widget_labels():
    assert voice_step.pick_rules("search", {"front_app": "Finder", "focused": "Search", "value": "invoice"}).macro == "submit"
    got = voice_step.pick_rules("presupuesto en Slack", {"front_app": "Chrome", "apps": ["Slack", "Chrome"]})
    assert (got.macro, got.params, got.place) == ("search", {"text": "presupuesto"}, {"app": "Slack"})
    got = voice_step.pick_rules("now go to messages and filter by M", {"front_app": "Slack", "apps": ["Slack"]})
    # Two steps: the chat app's direct messages, then the search in them.
    assert (got.macro, got.params, got.place) == ("search", {"text": "M", "scope": "direct_messages"}, {"app": "Slack"})
    got = voice_step.pick_rules("filter by M", {"front_app": "Slack", "apps": ["Slack"]})
    assert got.macro == "search" and "scope" not in got.params
    w = {"front_app": "Slack", "widgets": ["Daily signups"], "widgets_shown": ["Daily signups"]}
    assert voice_step.pick_rules("click wednesday's bar", w).params["label"] == "Wed"
    assert voice_step.pick_rules("click trials in the legend", w).params == {"title": "Daily signups", "label": "trials", "of": "legend"}
    assert voice_step.pick_rules("click example dot net in the widget list", w).params["label"] == "example.net"
    assert voice_step.pick_rules("marca la casilla de suscribirse", {"front_app": "Form Lab"}).params["label"] == "suscribirse"


def test_step_macros_6_look_target():
    assert voice_step.pick_rules("what's the last message say", {"front_app": "Slack"}).params == {"question": "read", "target": "last_message"}


def test_that_link_is_the_last_link():
    ctx = {"front_app": "Chrome", "memory": {"last_object": {"kind": "link", "name": "Careers"}}}
    assert voice_step.pick_rules("open that link", ctx).params == {"label": "Careers"}
    assert voice_step.pick_rules("open that link", {"front_app": "Chrome"}).params == {"op": "open_link"}


@pytest.mark.parametrize("say", ["hide the signups series in the chart", "show only last week on the chart",
                                 "filter the panel to Europe", "in the widget, hide the trials line",
                                 "oculta la serie de pruebas en el gráfico"])
def test_something_inside_a_widget_is_its_content_never_close(say):
    """The catalog: a request about a widget already on screen is show, open again, close, move or change. Hiding,
    showing or filtering something inside it changes its content; only the widget itself is closed or shown."""
    ctx = {"front_app": "Slack", "widgets": ["Daily signups"], "widgets_shown": ["Daily signups"]}
    got = voice_step.pick_rules(say, ctx)
    assert got.macro == "widget_change" and got.params["send"] is True


@pytest.mark.parametrize(("say", "macro"), [("hide the widget", "widget_minimize"), ("close the chart", "widget_close"),
                                            ("oculta el panel", "widget_minimize"), ("show the widget again", "widget_show")])
def test_the_widget_itself_is_close_or_show(say, macro):
    ctx = {"front_app": "Slack", "widgets": ["Daily signups"], "widgets_shown": ["Daily signups"]}
    assert voice_step.pick_rules(say, ctx).macro == macro


@pytest.mark.parametrize(("say", "macro", "params"), [
    # politeness and filler around one instruction (English and Spanish)
    ("open slack for me, please", "app_open", {"app": "Slack"}),
    ("could you open slack real quick", "app_open", {"app": "Slack"}),
    ("abre Slack porfa", "app_open", {"app": "Slack"}),
    # Spanish imperatives with a "for me" clitic
    ("ábreme Slack", "app_open", {"app": "Slack"}),
    ("ponme el zoom a 120", "set_value", {"label": "zoom", "value": 120}),
    # positions: the Nth matching element
    ("click the third link", "click", {"nth": 3, "of": "link"}),
    ("open the second file", "click", {"nth": 2, "of": "row", "open": True}),
    ("selecciona la segunda carpeta", "click", {"nth": 2, "of": "row"}),
    ("abre el primer resultado", "click", {"nth": 1, "of": "result", "open": True}),
    # common verbs
    ("export this as a PDF", "menu", {"path": ["File", "Export as PDF…"]}),
    ("make a new folder in here", "files", {"op": "new_folder"}),
    ("crea una carpeta nueva", "files", {"op": "new_folder"}),
    ("bump the seats up to 12", "set_value", {"label": "Seats", "value": 12}),
])
def test_general_phrasings_from_the_catalog(say, macro, params):
    got = voice_step.pick_rules(say, {"front_app": "Finder", "apps": ["Slack", "Finder"], "screen_names": ["Seats"]})
    assert (got.macro, got.params) == (macro, params)


@pytest.mark.parametrize("say", ["take me back to what I was in before", "go back to whatever I was using a minute ago",
                                 "vuelve a lo que tenía antes"])
def test_back_to_before_is_the_previous_app(say):
    got = voice_step.pick_rules(say, {"front_app": "Finder", "memory": {"app_history": ["Slack", "Finder"]}})
    assert (got.macro, got.place) == ("go_back", {"app": "Slack"})


def test_go_back_names_the_app_when_history_is_short_or_our_window_is_key():
    one = {"front_app": "Finder", "memory": {"app_history": ["Slack"]}}
    assert voice_step.pick_rules("go back", one).place == {"app": "Slack"}
    ours = {"front_app": "Cowork", "memory": {"app_history": ["Finder"]}}
    assert voice_step.pick_rules("switch back", ours).place == {"app": "Finder"}


def test_a_page_position_is_a_scroll_never_a_name_from_page_text():
    """Live: a real page's text rows are screen names; "go to the top" must not resolve to the topmost line."""
    ctx = {"front_app": "Chrome", "front_window": "Acme Docs – Getting started",
           "screen_names": ["Welcome to the Acme docs.", "Pricing", "Docs", "Contact", "Blog", "Careers"]}
    got = voice_step.pick_rules("go to the top", ctx)
    assert (got.macro, got.params) == ("scroll", {"dir": "up", "amount": "top", "area": "page"})
    assert voice_step.pick_rules("go to the bottom of the page", ctx).params["amount"] == "bottom"


@pytest.mark.parametrize("say", ["can you get the thing from earlier back on screen", "zoom in twice", "open the DM with Kenzie",
                                 "hide the trials in the chart", "abre el tercer resultado", "that's not right",
                                 "click the thing under the pointer"])
def test_the_model_tools_fit_the_router(say):
    """The contract has more macros than the router asks about: the model gets every meta macro it needs and a
    shortlist led by the rules' guess, and the router compiles it (a longer list raised ToolSchemaError)."""
    guess = voice_step.pick_rules(say, {"front_app": "Finder"})
    tools = voice_step.model_tools(say, guess)
    assert len(tools) <= tool_router.MAX_TOOLS
    names = [t["function"]["name"] for t in tools]
    assert {"ask", "anton", "yes", "correct"} <= set(names)
    assert tool_router.NO_TOOL not in names
    if guess is not None and guess.macro in voice_step.contract()["macros"] and guess.macro != tool_router.NO_TOOL:
        assert names[0] == guess.macro
    tool_router.compile_tools(tools, model="jev")


def test_a_correction_mid_sentence_keeps_what_was_meant():
    assert voice_step.self_corrected("type meet at noon, no wait, at one") == "type meet at one"
    assert voice_step.self_corrected("put 300 in A2, no, 350") == "put 350 in A2"
    assert voice_step.self_corrected("write the rollout is in may, sorry, june") == "write the rollout is in june"
    assert voice_step.self_corrected("no, the other one") == "no, the other one"  # a correction at the start is the rules'


@pytest.mark.parametrize("ctx, say, macro, params", [
    ({"front_app": "Chrome", "front_window": "Costs – Google Sheets"}, "go to cell C9", "type_text",
     {"text": "C9", "field": "Name box", "submit": True}),
    ({"front_app": "Chrome", "front_window": "Costs – Google Sheets"}, "put 75 in e2", "type_text",
     {"text": "75", "field": "cell E2", "submit": True}),
    ({"front_app": "Chrome", "front_window": "Notes – Google Docs"}, "make it italic", "press_keys", {"combo": "cmd+i"}),
    ({"front_app": "Chrome", "front_window": "Deck – Google Slides"}, "go to slide 2", "click", {"nth": 2, "of": "slide"}),
    ({"front_app": "Terminal"}, "run make build", "type_text", {"text": "make build", "submit": True}),
    ({"front_app": "Terminal"}, "run rm -rf build", "confirm", {"action": "run", "text": "rm -rf build"}),
    ({"front_app": "Zoom"}, "mute me", "toggle", {"label": "microphone", "on": False}),
    ({"front_app": "Zoom"}, "turn off my camera", "toggle", {"label": "video", "on": False}),
    ({"front_app": "Zoom"}, "leave the meeting", "confirm", {"action": "leave"}),
    ({"front_app": "VS Code"}, "open the command palette", "press_keys", {"combo": "cmd+shift+p"}),
    ({"front_app": "Chrome", "front_window": "Inbox – Gmail"}, "send it", "confirm", {"action": "send"}),
    ({"front_app": "Chrome", "front_window": "Inbox – Gmail"}, "subject quarterly numbers", "type_text",
     {"text": "quarterly numbers", "field": "Subject"}),
    ({"front_app": "Chrome", "front_window": "OpenTable – Reservations"}, "table for three", "pick_option",
     {"option": "3 people", "menu": "party size"}),
    ({"front_app": "Chrome", "front_window": "OpenTable – Reservations"}, "book it", "confirm", {"action": "reserve"}),
    ({"front_app": "Chrome", "front_window": "Kayak – Flights"}, "from oslo", "type_text", {"text": "Oslo", "field": "From"}),
    ({"front_app": "Chrome", "front_window": "Kayak – Flights"}, "december 29", "click", {"label": "December 29, 2026"}),
])
def test_the_first_apps_steps(ctx, say, macro, params):
    got = voice_step.pick_rules(say, ctx)
    assert got.macro == macro, (say, got)
    assert {k: got.params.get(k) for k in params} == params, (say, got.params)


def test_a_running_program_and_an_open_palette_take_the_words():
    term = {"front_app": "Terminal", "running": True}
    assert voice_step.pick_rules("stop it", term).params == {"combo": "ctrl+c"}
    assert voice_step.pick_rules("stop it", {"front_app": "Terminal"}).macro == "stop"  # nothing runs: our own stop
    assert voice_step.pick_rules("tell it to add a changelog", term).params == {"text": "add a changelog", "submit": True}
    got = voice_step.pick_rules("toggle minimap", {"front_app": "VS Code", "palette_open": True})
    assert (got.macro, got.params) == ("type_text", {"text": "Toggle Minimap", "submit": True})


@pytest.mark.parametrize("say, macro, params", [
    ("make this a heading two", "pick_option", {"option": "Heading 2", "menu": "styles"}),
    ("rename the doc to roadmap draft", "replace_text", {"text": "roadmap draft", "field": "title"}),
    ("insert an image", "menu", {"path": ["Insert", "Image"]}),
])
def test_the_document_steps(say, macro, params):
    got = voice_step.pick_rules(say, {"front_app": "Chrome", "front_window": "Roadmap – Google Docs"})
    assert (got.macro, {k: got.params.get(k) for k in params}) == (macro, params)


def test_a_sheet_column_sorts_by_its_header():
    ctx = {"front_app": "Chrome", "front_window": "Costs – Google Sheets", "screen_names": ["Region", "Spend"]}
    got = voice_step.pick_rules("sort the spend column from high to low", ctx)
    assert (got.macro, got.params) == ("list_rows", {"op": "sort", "column": "Spend", "order": "descending"})


CALENDAR = {"front_app": "Google Chrome", "front_window": "Google Calendar - Week of December 21, 2026",
            "screen_names": ["Acme Standup", "Today", "Create"], "apps": ["Slack", "Google Chrome", "Calendar"]}


def test_a_google_site_by_name_opens_in_the_browser():
    away = {"front_app": "Slack", "apps": ["Slack", "Google Chrome", "Calendar"]}
    for say, ctx in [("Open Google Calendar for the Google account", away),
                     ("hey, can you open Google Chrome and go to calendar, the Google account", away),
                     ("go to calendar", CALENDAR)]:
        got = voice_step.pick_rules(say, ctx)
        assert (got.macro, got.params) == ("browse", {"op": "url", "url": "calendar.google.com"}), say
        assert got.place.get("app") == "Google Chrome", say
    # The Calendar app said by name alone stays the app; a spoken address stays itself.
    assert voice_step.pick_rules("open calendar", away).macro == "app_open"
    assert voice_step.pick_rules("open the mail from Dana Example", {"front_app": "Google Chrome",
                                 "front_window": "Inbox - Gmail"}).params != {"op": "url", "url": "mail.google.com"}


def test_a_calendar_event_by_its_name_is_click_of_event():
    for say, when in [("click on that meeting that is happening right now, Acme Standup", "now"),
                      ("Open the Acme Standup meeting happening right now in Google Calendar", "now"),
                      ("Click the Acme Standup meeting in Google Calendar", None),
                      ("There is a meeting called Acme Standup. Click on it", None),
                      ("open the acme standup event today", "today")]:
        got = voice_step.pick_rules(say, CALENDAR)
        assert (got.macro, got.params.get("label"), got.params.get("of"), got.params.get("when")) == (
            "click", "Acme Standup", "event", when), say
        assert voice_step.model_gate(say, got, CALENDAR) == "", say
    # "That meeting" is the one named last; with none named, a question about which.
    named = {**CALENDAR, "memory": {"last_object": {"kind": "event", "name": "Acme Standup"}}}
    got = voice_step.pick_rules("just, open that meeting", named)
    assert (got.macro, got.params) == ("click", {"label": "Acme Standup", "of": "event"})
    got = voice_step.pick_rules("just open that meeting", CALENDAR)
    assert got.macro == "ask" and "meeting" in got.params["question"]
    # In Zoom a meeting is the call: not an event to click.
    assert voice_step.pick_rules("open the Acme Standup meeting", {"front_app": "Zoom"}) is None or \
        voice_step.pick_rules("open the Acme Standup meeting", {"front_app": "Zoom"}).params.get("of") != "event"


async def test_an_ask_from_the_rules_goes_to_the_model_before_the_person(monkeypatch):
    calls = []

    async def route(**kwargs):
        calls.append(kwargs)
        return tool_router.RouterResult(tool_calls=[{"id": "r", "type": "function", "function": {
            "name": "click", "arguments": json.dumps({"label": "Acme Standup", "of": "event"})}}], model="m", ms=1,
            fast_path=False, chosen="click", p=0.9)

    monkeypatch.setattr(tool_router, "route", route)
    ruled = voice_step.pick_rules("just open that meeting", CALENDAR)
    assert ruled.macro == "ask" and voice_step.model_gate("just open that meeting", ruled, CALENDAR) == "ask"
    got = await voice_step.pick("just open that meeting", CALENDAR,
                                access=tool_router.Access(target=object(), model="the-persons-model"))
    assert (got.macro, got.params, got.asked, len(calls)) == ("click", {"label": "Acme Standup", "of": "event"}, "ask", 1)


@pytest.mark.parametrize("say, ctx, question", [
    ("open the zebra report", {"front_app": "Finder", "screen_names": ["Zebra Report 2026", "Zebra Report 2025"]},
     "Which one: Zebra Report 2026 or Zebra Report 2025?"),
    ("click the quarterly thing", {"front_app": "Finder", "screen_names": ["Documents"]},
     "Where is quarterly thing: in which app or page?"),
    ("open that meeting", {"front_app": "Google Chrome"}, "Which meeting: what's it called?"),
    ("click the Acme Standup meeting that is happening right now", {"front_app": "Google Chrome"},
     "The Acme Standup meeting: today's?"),
    ("um", {}, "What should I click or open first?"),
])
async def test_the_question_without_a_step_says_what_is_missing(say, ctx, question):
    assert voice_step.specific_question(say, ctx) == question
    got = await voice_step.pick("Menorah", {})
    assert got.macro == "ask" and got.params["question"] != "What should I do, step by step?"


def test_a_corrected_address_is_the_last_one_said():
    got = voice_step.pick_rules("go to mail dot calendar dot com? Mail dot gmail dot com", {"front_app": "Google Chrome"})
    assert (got.macro, got.params) == ("browse", {"op": "url", "url": "mail.google.com"})
    assert voice_step.meant_address("open gmail dot com") == "mail.google.com"
    assert voice_step.meant_address("open example dot com and then acme dot org") == "example.com"


@pytest.mark.parametrize("say, url, new_tab", [
    ("Open a new tab and go to mail.google.com", "mail.google.com", True),
    ("open a new tab and go to example dot com", "example.com", True),
    ("Go to mail.google.com in the new tab", "mail.google.com", False),
    ("Type mail.google.com into the address bar", "mail.google.com", False),
    ("Just type mail dot google dot com", "mail.google.com", False),
    ("go to gmail dot com", "mail.google.com", False),
    ("go to mail dot calendar mail dot google.com", "mail.google.com", False),
])
def test_a_web_address_in_the_browser_is_browse_never_a_tab_or_typing(say, url, new_tab):
    got = voice_step.pick_rules(say, {"front_app": "Google Chrome", "front_window": "New Tab"})
    assert got.macro == "browse" and got.params == {"op": "url", "url": url, **({"new_tab": True} if new_tab else {})}, say


def test_an_email_or_a_form_field_address_is_still_typed():
    chrome = {"front_app": "Google Chrome", "front_window": "Acme Signup"}
    assert voice_step.pick_rules("type dana@example.com", chrome).macro == "type_text"
    assert voice_step.pick_rules("type acme.com in the website field", chrome).macro == "type_text"
    assert voice_step.pick_rules("open a new tab", chrome).params == {"op": "new"}


ACME_SLACK = {"front_app": "Slack", "apps": ["Slack", "Google Chrome"],
              "screen_names": ["#general", "#marketing-ideas", "Dana Example", "Minura Testperson"],
              "windows": [{"app": "Slack", "title": "Slack - acme-example"},
                          {"app": "Google Chrome", "title": "Inbox (3) - dana@example.com - Gmail"}]}


def test_a_dm_is_a_place_in_the_chat_app_never_a_window_title_or_an_email():
    got = voice_step.pick_rules("go to my DM with dana", ACME_SLACK)
    assert (got.macro, got.params) == ("open_place", {"name": "Dana Example", "kind": "dm"})


def test_posting_in_a_channel_and_leaving_one_ask_first():
    got = voice_step.pick_rules("post lunch at one works in general", {**ACME_SLACK, "front_app": "Google Chrome"})
    assert (got.macro, got.params, got.place.get("app")) == (
        "confirm", {"action": "send", "text": "lunch at one works", "target": "#general"}, "Slack")
    got = voice_step.pick_rules("uh leave the marketing ideas channel", ACME_SLACK)
    assert (got.macro, got.params) == ("confirm", {"action": "leave", "target": "#marketing-ideas"})


def test_closing_a_tab_with_an_open_draft_asks_first():
    chrome = {"front_app": "Google Chrome", "front_window": "Inbox (3) - dana@example.com - Gmail", "draft": True}
    got = voice_step.pick_rules("close the gmail tab", chrome)
    assert got.macro == "confirm" and got.params["action"] == "close" and got.params["reason"] == "discards the open draft"
    # A web-mail tab may hold a draft the client can't see: it asks too; another tab just closes.
    got = voice_step.pick_rules("close the gmail tab", {**chrome, "draft": False})
    assert (got.macro, got.params["reason"]) == ("confirm", "may discard a draft")
    assert voice_step.pick_rules("close the docs tab", {**chrome, "draft": False}).macro == "close"


def test_the_gmail_page_is_their_mail_and_the_search_page_takes_words_as_the_query():
    gmail = {"front_app": "Google Chrome", "front_window": "Inbox (3) - dana@example.com - Gmail", "apps": ["Mail", "Google Chrome"]}
    got = voice_step.pick_rules("search my mail for invoice", gmail)
    assert got.macro == "search" and got.params == {"text": "invoice"} and got.place.get("app") != "Mail"
    google = {"front_app": "Google Chrome", "front_window": "Google"}
    assert voice_step.pick_rules("best pizza near me", google).params == {"text": "best pizza near me"}
    assert voice_step.pick_rules("google acme pricing", google).params == {"text": "acme pricing"}


def test_an_unfinished_instruction_types_nothing_and_the_first_suggestion_is_picked_by_name():
    gmail = {"front_app": "Google Chrome", "front_window": "Inbox - Gmail", "focused": "Body"}
    assert voice_step.pick_rules("in the body write", gmail).macro == "none"
    to = {"front_app": "Google Chrome", "front_window": "Inbox - Gmail", "screen_names": ["Minura Testperson", "Miranda Sample"],
          "memory": {"last_macro": {"macro": "type_text", "params": {"text": "minura", "field": "To"}}}}
    got = voice_step.pick_rules("the first suggestion", to)
    assert (got.macro, got.params) == ("pick_option", {"option": "Minura Testperson", "menu": "To"})


def test_the_words_after_an_unfinished_instruction_go_in_its_field():
    gmail = {"front_app": "Google Chrome", "front_window": "Inbox - Gmail", "memory": {"pending_field": "body"}}
    got = voice_step.pick_rules("see you friday at noon", gmail)
    assert (got.macro, got.params) == ("type_text", {"text": "see you friday at noon", "field": "body"})
    # A new instruction is read as one.
    other = voice_step.pick_rules("open the drafts", gmail)
    assert other is None or other.macro != "type_text"


def test_owner_call_regressions_in_chat():
    slack = {"front_app": "Slack", "apps": ["Slack"], "screen_names": ["#general", "#eng-oncall", "Dana Example"]}
    # "call" in a channel's name is no calendar event off the calendar.
    got = voice_step.pick_rules("open eng on call", slack)
    assert (got.macro, got.params) == ("open_place", {"name": "eng-oncall", "kind": "channel"})
    # "send <words>" in the open conversation sends the words, after a yes; "send" is never typed.
    dm = {**slack, "focused": "Message Dana Example", "value": "", "memory": {"last_place": {"app": "Slack"}}}
    got = voice_step.pick_rules("send see you at three", dm)
    assert (got.macro, got.params) == ("confirm", {"action": "send", "text": "see you at three", "to": "Dana Example"})
    # With nothing asked, a "no" changes nothing and never asks for a name.
    assert voice_step.pick_rules("no", dm).macro == "none"


WEEK = {"front_app": "Google Chrome", "front_window": "Calendar - Week of December 21, 2026", "apps": ["Google Chrome"],
        "screen_names": ["Create", "Today", "Design review, 2:00 PM, December 22, 2026",
                         "Lunch with Kenzie, 12:30 PM, December 23, 2026", "Launch review - Google Slides"]}


def test_the_one_name_shown_that_holds_the_words_is_clicked():
    assert voice_step.pick_rules("open the design review", WEEK).params == {"label": "Design review"}
    # Said in another language than the screen's: no rule guesses; the decisions model reads it against the names.
    assert voice_step.pick_rules("abre el almuerzo con kenzie", WEEK) is None
    assert voice_step.model_gate("abre el almuerzo con kenzie", None, WEEK) == "unsure"
    # Two names hold "review": the rules don't guess.
    assert voice_step.pick_rules("open the review", WEEK) is None


def test_saving_an_event_with_guests_asks_and_save_is_never_typed():
    editor = {**WEEK, "screen_names": ["Planning", "Save", "Guests"], "focused": "Add title",
              "event": {"title": "Planning", "guests": ["Minura Testperson"]}}
    got = voice_step.pick_rules("save it", editor)
    assert (got.macro, got.params) == ("confirm", {"action": "send_invites", "target": "Planning", "to": "Minura Testperson"})
    got = voice_step.pick_rules("save it", {**editor, "event": {"title": "Planning", "guests": []}})
    assert (got.macro, got.params) == ("click", {"label": "Save"})
    plain = {k: v for k, v in editor.items() if k != "event"}
    assert voice_step.pick_rules("save it", plain).macro == "click"
    assert voice_step.pick_rules("save it", {"front_app": "TextEdit"}).params == {"combo": "cmd+s"}


def test_the_one_suggestion_offered_and_a_dialogs_button_by_its_verb():
    guests = {**WEEK, "screen_names": ["You", "Guests"], "focused": "Add guests", "memory": {
        "last_macro": {"macro": "type_text", "params": {"text": "minura", "field": "guests"}},
        "suggestions": ["Minura Testperson <minura@example.com>"]}}
    assert voice_step.pick_rules("yeah her", guests).params == {"option": "Minura Testperson", "menu": "guests"}
    dialog = {**WEEK, "screen_names": ["Send invitation emails?", "Don't send", "Send"]}
    assert voice_step.pick_rules("send them, yes", dialog).params == {"label": "Send"}
    assert voice_step.pick_rules("don't send", dialog).params == {"label": "Don't send"}
    # A chat message ending in "?" is no dialog: "now send it" sends the widget's ask draft from the turn before.
    widget = {"front_app": "Slack", "front_window": "Slack - acme-example", "apps": ["Slack"],
              "screen_names": ["general", "Send", "Is everyone in?"], "memory": {
                  "last_place": {"app": "Cowork", "window": "widget: Daily signups"},
                  "last_macro": {"macro": "widget_change", "params": {"title": "Daily signups", "change": "add a total", "send": False}}}}
    got = voice_step.pick_rules("now send it", widget)
    assert (got.macro, got.place.get("app")) == ("submit", "Cowork")


DM = {"front_app": "Slack", "front_window": "Dana Example (DM) - Acme - Slack", "apps": ["Slack"],
      "focused": "Message Dana Example", "screen_names": ["DM with Dana Example", "Message Dana Example", "Send"],
      "memory": {"last_place": {"app": "Slack", "name": "Dana Example"}}}


@pytest.mark.parametrize("say", [
    "tell her I'm running late", "reply that I'll be ten minutes late", "write a nice reply thanking her for the update",
    "say thanks but make it sound professional", "answer her question about the budget",
    "write a short email to Dana about the launch", "thank her for the update", "ask him if the deck is ready",
    "remind Dana that the review moved to Friday", "let Kenzie know we moved it", "dile que llego tarde",
])
def test_words_that_describe_the_text_are_composed_never_typed_as_said(say):
    got = voice_step.pick_rules(say, DM)
    assert got.macro == "type_text" and "text" not in got.params, got.params
    assert got.params["compose"]["instruction"] == say and got.params["field"] == "Message Dana Example"


def test_a_compose_pick_names_who_its_for_and_what_it_is():
    assert voice_step.pick_rules("tell her I'm running late", DM).params["compose"] == {
        "instruction": "tell her I'm running late", "to": "Dana Example", "kind": "message"}
    said = voice_step.pick_rules("write a short email to Dana about the launch", DM).params["compose"]
    assert (said["to"], said["kind"]) == ("Dana", "email")
    assert voice_step.pick_rules("dile que llego tarde", DM).params["compose"]["lang"] == "es"
    rewrite = voice_step.pick_rules("make it sound friendlier", DM)
    assert rewrite.macro == "replace_text" and "compose" in rewrite.params


@pytest.mark.parametrize(("say", "text"), [
    ("type see you at three", "see you at three"), ("write hello team", "hello team"),
    ("write see you tomorrow", "see you tomorrow"), ("say hi", "hi"), ("type 'tell her hi'", "tell her hi"),
])
def test_dictation_stays_as_said(say, text):
    got = voice_step.pick_rules(say, DM)
    assert got.macro == "type_text" and got.params["text"] == text and "compose" not in got.params


def test_send_with_words_is_their_words_and_compose_is_never_offered_to_the_decisions_model():
    got = voice_step.pick_rules("send ok sounds good", DM)
    assert got.macro == "confirm" and got.params["text"] == "ok sounds good"
    for tool in voice_step.model_tools():
        assert "compose" not in tool["function"]["parameters"]["properties"]


async def test_a_compose_pick_never_asks_the_decisions_model():
    class Never:
        target, model = "t", "m"

    got = await voice_step.pick("tell her I'm running late", DM, access=Never())
    assert got.by == "rule" and "compose" in got.params and not got.model


SIDEBAR = {"front_app": "Slack", "front_window": "acme-team - Slack", "apps": ["Slack"],
           "screen_names": ["Add channels", "general"], "pointed": {"name": "Add channels", "role": "button", "app": "Slack"}}


def test_words_that_point_take_the_control_under_the_pointer():
    got = voice_step.pick_rules("Now, create a new channel. It's right here, look. This one", SIDEBAR)
    assert (got.macro, got.params) == ("confirm", {"action": "create", "what": "a new channel", "label": "Add channels"})
    assert voice_step.pick_rules("this one", SIDEBAR).params == {"label": "Add channels"}
    assert voice_step.pick_rules("click this", SIDEBAR).params == {"label": "Add channels"}
    # A question about it, words that don't point, or no pointer: the rules as before.
    assert voice_step.pick_rules("what is this", SIDEBAR).macro == "look"
    assert voice_step.pick_rules("open general", SIDEBAR).macro == "open_place"
    assert voice_step.pick_rules("add this to the list", SIDEBAR) is None or \
        voice_step.pick_rules("add this to the list", SIDEBAR).macro != "confirm"


async def test_a_pointed_pick_never_asks_the_decisions_model():
    class Never:
        target, model = "t", "m"

    got = await voice_step.pick("this one", SIDEBAR, access=Never())
    assert got.by == "rule" and got.params == {"label": "Add channels"} and not got.model


@pytest.mark.parametrize("shown", ["acmehub_daily_stats", "AcmeHub-Daily-Stats", "acme.hub.daily.stats", "#acmehub_daily_stats",
                                   "acmehub_daily_stats (Channel)", "AcmeHubDailyStats"])
def test_one_name_rule_matches_underscores_hyphens_dots_and_joined_words(shown):
    for said in ("Acme Hub Daily Stats", "acmehub daily stats", "AcmeHub_Daily_Stats", "ácme hub daily stats"):
        assert voice_step.same_name(said, shown), (said, shown)
    assert not voice_step.same_name("Acme Hub Daily", shown) and not voice_step.same_name("", shown)
    context = {"front_app": "Slack", "front_window": "inbound-inquiries (Channel) - Acme - Slack", "apps": ["Slack"],
               "screen_names": ["inbound-inquiries", "acmehub_payments", shown]}
    got = voice_step.pick_rules("Can you- Yeah, thank you. Can you open the channel Acme Hub Daily Stats", context)
    assert got.macro == "open_place" and voice_step.same_name(got.params["name"], shown) and "(" not in got.params["name"]


def test_the_front_app_wins_over_the_place_the_last_step_ran_in():
    ran = {"last_place": {"app": "Slack"}, "last_macro": {"macro": "open_place", "params": {"name": "general"},
                                                          "place": {"app": "Slack"}}}
    got = voice_step.pick_rules("click Starred", {"front_app": "Google Chrome", "memory": ran})
    assert got.place.get("app") == "Google Chrome"
    # Named with no step there ("in Slack"), our widget in front, or no front app: the remembered place stands.
    named = {"last_place": {"app": "Slack"}, "last_macro": None}
    assert voice_step.pick_rules("click Starred", {"front_app": "Ledger", "memory": named}).place.get("app") == "Slack"
    assert voice_step.pick_rules("click Starred", {"front_app": "Ledger", "ours_front": "widget", "memory": ran}).place.get("app") == "Slack"
    assert voice_step.pick_rules("click Starred", {"memory": ran}).place.get("app") == "Slack"


def test_the_first_email_about_a_name_is_a_shown_row_that_holds_it():
    rows = ["Inbox", "Notice of upcoming debit to your account", "first time", "Northwind",
            "Welcome to Northwind - your card is on the way", "Your statement is ready"]
    ctx = {"front_app": "Google Chrome", "screen_names": rows}
    for say in ("open the first email about Northwind", "Open the first Northwind email in the inbox"):
        got = voice_step.pick_rules(say, ctx)
        assert (got.macro, got.params) == ("click", {"label": "Welcome to Northwind - your card is on the way"}), say
    # No shown row holds the word: a question naming it, never a guess at another row.
    got = voice_step.pick_rules("open the first email about Northwind", {**ctx, "screen_names": rows[:3]})
    assert got.macro == "ask" and "about Northwind" in got.params["question"]
    assert voice_step.pick_rules("open the first unread email", ctx).params.get("label") != "Northwind"


@pytest.mark.parametrize(("say", "macro", "title"), [
    ("minimize the widget", "widget_minimize", None), ("put the chart away", "widget_minimize", None),
    ("tuck the widget away", "widget_minimize", None), ("send the widget to the corner", "widget_minimize", None),
    ("minimiza el widget", "widget_minimize", None), ("esconde el gráfico", "widget_minimize", None),
    ("close the widget", "widget_close", None), ("get rid of the chart", "widget_close", None),
    ("cierra el widget", "widget_close", None),
    ("bring back the chart", "widget_restore", "Acme revenue by month"),
    ("restore the Northwind signups widget", "widget_restore", "Northwind signups"),
    ("restaura el widget", "widget_restore", "Acme revenue by month"),
])
def test_minimize_is_never_close_and_restore_brings_back_the_docked_one(say, macro, title):
    ctx = {"front_app": "Slack", "widgets": ["Daily signups", "Northwind signups", "Acme revenue by month"],
           "widgets_shown": ["Daily signups"], "widgets_minimized": [{"title": "Northwind signups", "status": "ready"},
                                                                     {"title": "Acme revenue by month", "status": "ready"}]}
    got = voice_step.pick_rules(say, ctx)
    assert got.macro == macro, say
    if title:
        assert got.params.get("title") == title


@pytest.mark.parametrize(("say", "text", "submit"), [
    ("Type \u201cship it\u201d into the currently open terminal prompt and submit it.", "ship it", True),
    ("type 'hello there' in the search box", "hello there", False),
    ("type hello there into the chat input", "hello there", False),
    ("type the build passed and press enter", "the build passed", True),
    ("type I am in the office", "I am in the office", False),
])
def test_dictation_types_the_quoted_words_alone_never_the_destination_or_the_tail(say, text, submit):
    got = voice_step.pick_rules(say, {"front_app": "Google Chrome", "memory": {}})
    assert got.macro == "type_text" and got.params["text"] == text, say
    assert bool(got.params.get("submit")) is submit
    assert voice_step.typed_payload("\u201cship it\u201d into the terminal and press enter") == ("ship it", True)


def test_words_submitted_in_a_terminal_are_a_send_asked_once_with_the_words():
    term = {"front_app": "Terminal", "front_window": "acme-api \u2014 claude", "memory": {}}
    got = voice_step.pick_rules("Type \u201cship it\u201d into the currently open terminal prompt and submit it.", term)
    assert (got.macro, got.params) == ("confirm", {"action": "send", "text": "ship it", "app": "Terminal"})
    assert voice_step.pick_rules('Type "ship it" and press Enter', term).macro == "confirm"
    # A command said as one runs as before (a risky one asked); typing without Return is typing.
    assert voice_step.pick_rules("run ls", term).params == {"text": "ls", "submit": True}
    assert voice_step.pick_rules('type "ship it"', term).macro == "type_text"


def test_live_pass_rows_open_and_click_by_the_names_on_screen():
    rows = ["Inbox", "Invoice INV-0042", "Launch checklist", "Kenzie Example, Lunch on Friday?", "weekly standup"]
    ctx = {"front_app": "Google Chrome", "front_window": "Inbox - Mail", "screen_names": rows, "memory": {}}
    assert voice_step.pick_rules("open the email about the invoice", ctx).params == {"label": "Invoice INV-0042"}
    assert voice_step.pick_rules("open the first email about the launch", ctx).params == {"label": "Launch checklist"}
    for say in ("click on weekly standup in the sidebar", "click weekly standup on the left"):
        assert voice_step.pick_rules(say, ctx).params == {"label": "weekly standup"}, say
    # A name on screen that holds where-words keeps them.
    assert voice_step.pick_rules("click Notes on the left", {**ctx, "screen_names": ["Notes on the left"]}).params == {
        "label": "Notes on the left"}


def test_right_after_a_scroll_too_far_and_back_a_little_scroll_the_other_way():
    after = {"front_app": "Slack", "memory": {"last_macro": {"macro": "scroll", "params": {"dir": "down", "amount": "page"}},
                                             "last_place": {"app": "Slack"}}}
    for say in ("too far", "go back a little", "back a bit", "whoa, too far", "te pasaste"):
        got = voice_step.pick_rules(say, after)
        assert (got.macro, got.params) == ("scroll", {"dir": "up", "amount": "bit"}), say
    # Not after a scroll, or a plain "go back": as before.
    assert voice_step.pick_rules("go back", after).macro != "scroll"
    assert voice_step.pick_rules("too far", {"front_app": "Slack", "memory": {}}).macro != "scroll"


def test_live_apps_pass_rules():
    docs = {"front_app": "Google Chrome", "front_window": "Q3 plan - Google Docs",
            "memory": {"last_macro": {"macro": "press_keys", "params": {"combo": "cmd+b"}}}}
    assert (voice_step.pick_rules("no, undo that", docs).macro, voice_step.pick_rules("no, undo that", docs).params) == (
        "edit_text", {"op": "undo"})
    slides = {"front_app": "Google Chrome", "front_window": "Launch review - Google Slides", "memory": {}}
    assert voice_step.pick_rules("and add a new one after it", slides).params.get("label") == "New slide"
    # The field named with no words: nothing typed yet (never the field's name as the text).
    assert voice_step.pick_rules("can you put in the body", slides).macro == "none"
    sheet = {"front_app": "Google Chrome", "front_window": "Budget 2026 - Google Sheets", "memory": {}}
    got = voice_step.pick_rules("sum the totals in d6", sheet)
    assert (got.macro, got.params) == ("type_text", {"text": "=SUM(D2:D5)", "field": "cell D6", "submit": True})
    went = {**sheet, "memory": {"last_macro": {"macro": "type_text", "params": {"text": "D6", "field": "Name box", "submit": True}}}}
    assert voice_step.pick_rules("put the sum of the column there", went).params == {
        "text": "=SUM(D2:D5)", "field": "cell D6", "submit": True}
    assert voice_step.pick_rules("put the sum of the column there", sheet).macro == "ask"  # no cell known: never typed as words
    search = {"front_app": "Google Chrome", "front_window": "acme pricing - Google Search", "memory": {}}
    assert voice_step.pick_rules("go back to the results", search).params.get("op") == "back"


def test_an_email_about_a_word_is_a_mail_row_never_a_tab_or_window_title():
    names = ["Inbox", "Launch review \u2013 Google Slides", "Minura Testperson, Launch checklist", "Launch checklist",
             "Billing Example, Invoice INV-0042"]
    ctx = {"front_app": "Google Chrome", "front_window": "Inbox (3) \u2013 person@example.com \u2013 Gmail",
           "screen_names": names, "memory": {}}
    assert voice_step.pick_rules("open the first email about the launch", ctx).params == {"label": "Launch checklist"}
    assert voice_step.pick_rules("open the email about the invoice", ctx).params == {"label": "Invoice INV-0042"}
    # Only a tab holds the word: a question, never the tab.
    only_tab = {**ctx, "screen_names": ["Inbox", "Launch review \u2013 Google Slides"]}
    assert voice_step.pick_rules("open the first email about the launch", only_tab).macro == "ask"


def test_yes_or_a_pronoun_after_one_suggestion_picks_it_never_a_control():
    mem = {"last_value": "minura", "candidates": ["Minura Testperson <minura@example.com>"],
           "last_macro": {"macro": "type_text", "params": {"text": "minura", "field": "guests", "payload": True}}}
    ctx = {"front_app": "Google Chrome", "front_window": "Event - Google Calendar",
           "screen_names": ["Minura Testperson <minura@example.com>", "You", "Save"], "memory": mem}
    for say in ("yeah her", "him", "that one", "s\u00ed, ella", "esa", "yes"):
        got = voice_step.pick_rules(say, ctx)
        assert (got.macro, got.params) == ("pick_option", {"option": "Minura Testperson", "menu": "guests"}), say
    two = {**ctx, "memory": {**mem, "candidates": ["Minura Testperson <m@example.com>", "Minura Other <o@example.com>"]}}
    got = voice_step.pick_rules("yeah her", two)
    assert got.macro == "ask" and "Minura Testperson" in got.params["question"] and "You" not in got.params["question"]
    # Candidates from an earlier name lookup (not a type) are not a suggestion list.
    looked = {**ctx, "memory": {**mem, "last_macro": {"macro": "open_place", "params": {"name": "minura"}}}}
    assert getattr(voice_step.pick_rules("yeah her", looked), "macro", None) != "pick_option"


def test_an_ask_a_drag_and_a_copy_carry_what_the_screen_and_the_words_say():
    # The window it could be, as the ask's options; a divider's drag, how far; the code beside the words, as the copy.
    two = {"front_app": "Slack", "apps": ["Slack", "Ledger"], "windows": [
        {"app": "Ledger", "title": "headcount_plan", "desktop": 1}, {"app": "Ledger", "title": "budget_2026", "desktop": 2}]}
    got = voice_step.pick_rules("open the window with the spreadsheet", two)
    assert (got.macro, got.params) == ("ask", {"question": "window", "options": ["budget_2026", "headcount_plan"]})
    for said, amount in (("make the sidebar wider", "some"), ("make the sidebar a bit wider", "bit"),
                         ("make the sidebar much wider", "lot"), ("make the sidebar slightly narrower", "bit")):
        got = voice_step.pick_rules(said, {"front_app": "Slack", "apps": ["Slack"]})
        assert (got.macro, got.params.get("amount")) == ("drag", amount), said
    page = {"front_app": "Chrome", "apps": ["Chrome"], "visible": ["heading 'Invoice INV-0042'"], "screen_names": ["Pay now"]}
    got = voice_step.pick_rules("copy the invoice number", page)
    assert (got.macro, got.params) == ("clipboard", {"op": "copy", "what": "INV-0042"})
    # Two codes beside the words, or none: the words stay as said.
    both = {**page, "visible": ["heading 'Invoice INV-0042'", "row 'Invoice INV-0043'"]}
    assert voice_step.pick_rules("copy the invoice number", both).params["what"] == "invoice number"
    assert voice_step.pick_rules("copy the order number", page).params["what"] == "order number"
    assert voice_step.pick_rules("copy the link", page).params == {"op": "copy_link"}
