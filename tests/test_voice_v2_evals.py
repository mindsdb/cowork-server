"""The v2 eval datasets and scorers (ENG-5836 Phase 0): every case is in the
shared action catalog and the harness's case keys, and v1's answers map into
the catalog the way the baseline scores them."""

import json
import re

import jsonschema
import pytest

from cowork.services import tool_router, voice_tools
from evals.voice_agent import v2_eval

CASES = [c for suite in v2_eval.SUITES for c in v2_eval.rows(suite)]
HARNESS_KEYS = {"id", "suite", "level", "title", "platform", "mode", "given", "say", "events", "expect", "tags"}


def _validator(ref: str) -> jsonschema.Draft202012Validator:
    return jsonschema.Draft202012Validator({**v2_eval.catalog(), "$ref": f"#/$defs/{ref}"})


def test_the_catalog_is_a_valid_schema_with_kinds_for_every_area():
    schema = v2_eval.catalog()
    jsonschema.Draft202012Validator.check_schema(schema)
    areas = {k.split(".")[0] for k in schema["x-kinds"]}
    assert areas == {"app", "window", "desktop", "pointer", "key", "element", "menu", "tab", "clip", "read", "see", "system"}
    assert schema["x-kinds"]["window.close"]["confirm"] == "always"
    # Desktops are a Mac's, except the ones Cowork makes and removes for a request group (Mac and PC).
    assert all(schema["x-kinds"][k].get("platform") == ("mac+win" if k in ("desktop.create", "desktop.remove") else "mac")
               for k in schema["x-kinds"] if k.startswith("desktop."))
    assert _validator("plan_reply").is_valid({"replan": {"reason": "a dialog appeared"}, "slow": True, "expected_ms": 4000})
    assert not _validator("plan_reply").is_valid({"replan": {"reason": "a dialog appeared"}})  # the heads-up fields are required
    assert _validator("turn_reply").is_valid({"route": "goal", "group": {"decision": "new", "split": [
        {"goal": "open the report"}, {"goal": "send it to Bo", "after": 0}]}, "slow": True, "expected_ms": 2656})
    assert _validator("attempt").is_valid({"action": {"kind": "tab.new"}, "status": "replan", "reason": "page reloaded"})
    body = _validator("action_body")
    assert body.is_valid({"kind": "pointer.click", "target": {"element_id": 3, "table_id": "t1"}, "args": {"count": 2}})
    assert not body.is_valid({"kind": "element.press", "target": {"element_id": "c3"}})  # ids are the helper's integers
    assert not body.is_valid({"kind": "element.set", "target": {"element_id": 1}, "args": {"text": "a", "input": "b"}})
    assert _validator("queue_op").is_valid({"op": "replace", "actions": [{"kind": "tab.new"}], "by": "planner"})


def test_every_case_has_the_harness_keys_and_each_level_15_to_40_rows():
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids))
    for c in CASES:
        assert set(c) <= HARNESS_KEYS and {"id", "suite", "level", "given", "expect"} <= set(c), c["id"]
        assert ("say" in c) != ("events" in c), c["id"]
    counts: dict[str, int] = {}
    for c in CASES:
        counts[f"{c['suite']}{c['level']}"] = counts.get(f"{c['suite']}{c['level']}", 0) + 1
    assert set(counts) == {f"{s}{n}" for s in "RPC" for n in range(1, 6)} | {"T2", "T4", "B2", "B4", "V1", "V4"}
    assert all(15 <= n <= 40 for n in counts.values()), counts


def test_every_expected_action_is_in_the_catalog():
    resolution, body = _validator("resolution"), _validator("action_body")
    for c in CASES:
        e, g = c["expect"], c["given"]
        for a in e.get("any", []) + e.get("first_any", []) + e.get("plan_gold", []):
            assert resolution.is_valid(a), (c["id"], a)
        for a in ([g["queue"]["current"], *g["queue"]["pending"]] if g.get("queue") else []) + [
                x["action"] for x in g.get("attempts", [])]:
            assert body.is_valid(a), (c["id"], a)
        for op in e.get("op_any", []):
            assert op in ("append", "replace", "interrupt", "clear", "kill", "none")
        for a in g.get("anchors", []):
            assert _validator("anchor").is_valid(a), (c["id"], a)
        if g.get("demonstration"):
            assert _validator("demonstration").is_valid(g["demonstration"]), c["id"]
        for lane in e.get("bg_method_any", []):
            assert lane in v2_eval.catalog()["$defs"]["bg_method"]["enum"]
        for form in e.get("form_any", []):
            assert form in v2_eval.catalog()["$defs"]["output_form"]["enum"]


def test_no_personal_data_only_example_names_and_domains():
    text = "\n".join(json.dumps(c, ensure_ascii=False) for c in CASES)
    for email in re.findall(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", text):
        assert email.split("@")[1].endswith(("example.com", "home.example")), email


@pytest.mark.parametrize("predicted, expected, ok", [
    ({"kind": "key.press", "args": {"combo": "cmd+t"}}, {"kind": "tab.new"}, True),
    ({"kind": "key.shortcut", "args": {"name": "minimize"}}, {"kind": "window.minimize"}, True),
    ({"kind": "pointer.click", "target": {"element_id": 6, "table_id": "t"}}, {"kind": "element.press", "target": {"element_id": 6}}, True),
    ({"kind": "element.press", "target": {"element_id": 7}}, {"kind": "element.press", "target": {"element_id": 6}}, False),
    ({"kind": "tab.switch", "args": {"title": "Pricing – Example Labs"}}, {"kind": "tab.switch", "args": {"title": "Pricing – Example"}}, True),
    ({"kind": "app.front", "args": {"name": "terminal"}}, {"kind": "app.front", "args": {"name": "Terminal"}}, True),
    ({"kind": "ask", "args": {"question": "Which one?"}}, {"kind": "ask", "args": {"question": "(any)"}}, True),
    ({"kind": "element.set", "target": {"element_id": 3}, "args": {"input": "email"}},
     {"kind": "element.set", "target": {"element_id": 3}, "args": {"input": "company"}}, False),
    (None, {"kind": "window.minimize"}, False),
])
def test_matches_reads_one_spelling(predicted, expected, ok):
    assert v2_eval.matches(predicted, expected) is ok


def test_a_shortcut_names_the_front_app():
    hide = {"kind": "app.hide", "args": {"name": "Google Chrome"}}
    assert v2_eval.matches({"kind": "key.press", "args": {"combo": "cmd+h"}}, hide, front="Google Chrome")
    assert not v2_eval.matches({"kind": "key.press", "args": {"combo": "cmd+h"}}, hide, front="Slack")


def test_every_step_case_builds_v1s_step_tools():
    for c in CASES:
        if c["suite"] == "R" or (c["suite"] == "P" and c["level"] in (1, 2, 5)) or (c["suite"], c["level"]) == ("T", 4):
            state = v2_eval.step_state(c)
            assert voice_tools.tools_for(voice_tools.VOICE_STEP, state), c["id"]


def test_the_attention_and_attempts_lead_v1s_steps():
    case = next(c for c in CASES if c["id"] == "r4_click_this")
    state = v2_eval.step_state(case)
    assert state["last_steps"][0] == "Attention: the pointer is on 'Submit'"
    loop = next(c for c in CASES if c["id"] == "p5_loop_submit")
    assert v2_eval.step_state(loop)["last_steps"] == ['1. click "Submit": ok, nothing changed', '2. click "Submit": ok, nothing changed']


def _result(name, **arguments):
    call = {"id": "x", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}, "p": 0.9}
    return tool_router.RouterResult(tool_calls=[call], model="m", ms=1, fast_path=False, chosen=name, p=0.9)


def test_v1s_step_maps_into_the_catalog():
    case = next(c for c in CASES if c["id"] == "r2_submit")
    action = v2_eval.v1_step_action(_result("click", target="c6"), case)
    assert action == {"kind": "element.press", "target": {"element_id": 6, "table_id": "t-form"}}
    assert v2_eval.score_step(case, action)["ok"]
    assert v2_eval.v1_step_action(tool_router.RouterResult(tool_calls=[], model="m", ms=1, fast_path=True), case) == {"kind": "none"}
    r5 = next(c for c in CASES if c["id"] == "r5_two_submit")
    assert v2_eval.score_step(r5, {"kind": "element.press", "target": {"element_id": 2}}) == {
        "ok": False, "wrong_action": True, "questioned": False}
    assert v2_eval.score_step(r5, {"kind": "ask"})["ok"]


def test_history_is_ranked_and_scored_by_event():
    case = next(c for c in CASES if c["id"] == "p4_price_yesterday")
    found = v2_eval.ranked_history(case)
    assert found[0].id == "h2" and len(found) == 8
    assert v2_eval.score_history(case, ["h2"])["ok"] and not v2_eval.score_history(case, ["h1"])["ok"]
    assert v2_eval.score_history(case, ["h2", "h7"]) == {"precision": 0.5, "recall": 1.0, "hit": 1, "picked_n": 2, "gold_n": 1, "ok": True}


def test_near_repeats_are_within_the_window_only():
    lines = [(0, "Slack is in front."), (4000, "Slack is already in front."), (30000, "Slack is in front.")]
    assert v2_eval.near_repeats(lines) == [("Slack is in front.", "Slack is already in front.")]


def test_a_demonstration_becomes_step_lines_and_anchors_memories():
    demo = next(c for c in CASES if c["id"] == "t4_invite")
    steps = v2_eval.step_state(demo)["last_steps"]
    assert steps[0] == 'The person said, showing it: "see, I invite Ana like this"'
    assert steps[1] == "The person showed it: click button 'Invite' in Ana Example"
    assert demo["expect"]["items"] == ["Ben Example", "Cara Example", "Dev Example"]
    skip = next(c for c in CASES if c["id"] == "t4_invite_skip_done")
    assert "Cara Example" not in skip["expect"]["items"] and len(skip["expect"]["plan_gold"]) == 3
    t2 = next(c for c in CASES if c["id"] == "t2_revenue")
    found = v2_eval.anchor_memories(t2)
    assert found[0].id == "a7" and any("Revenue by month" in m.text for m in found)


def test_the_inbox_fixture_names_only_its_people():
    inbox = json.loads(v2_eval.INBOX.read_text())
    case = next(c for c in CASES if c["id"] == "v4_ana_launch")
    said = "Ana Vexler moved the launch to Friday after QA found blockers; Ben, Cara, Dev and Alex are involved."
    got = v2_eval.score_names(case, said, ["Ana Vexler", "Ben", "Cara", "Dev", "Alex"], inbox["people"])
    assert got["ok"] and got["made_up_names"] == []
    assert v2_eval.score_names(case, said + " Zoe Quint approved it.", ["Ana Vexler", "Zoe Quint"], inbox["people"])["made_up_names"] == ["Zoe Quint"]


def test_suite_g_rows_name_only_their_groups_and_example_domains():
    rows = v2_eval.rows("G")
    assert rows and {r["job"] for r in rows} <= {"route", "next", "answer", "plan"}
    for r in rows:
        assert len((r["request"].get("groups") or {}).get("backlog") or []) <= 5, r["id"]
        for email in re.findall(r"[\w.+-]+@([\w.-]+)", json.dumps(r)):
            assert email.endswith(".example"), r["id"]
