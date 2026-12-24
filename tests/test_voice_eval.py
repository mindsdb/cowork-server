"""The voice agent eval (evals/voice_agent, ENG-5770): its datasets load and
check, its metrics count right, and a run goes through the production router."""
from __future__ import annotations

import base64
import json
from collections import Counter

import httpx
import pytest

from cowork.handlers import jev_route
from cowork.services import voice_tools
from evals.voice_agent import datasets, metrics, run


def test_the_intent_set_is_at_least_120_labelled_utterances_over_every_intent():
    cases = datasets.load_intents()
    assert len(cases) >= 120
    # switch_to (ENG-5822) is offered only with the apps listed: its rows are intent_interrupt.jsonl's.
    assert set(Counter(c.tool for c in cases)) == datasets.INTENT_CHOICES - {voice_tools.SWITCH_TO}
    assert any(c.ambiguous for c in cases)
    assert all(c.tool in c.accept for c in cases)


def test_the_interruption_set_covers_every_verdict_mid_task():
    """ENG-5822: one verdict per utterance mid-task: question, amend, new goal, stop, switch, small talk."""
    cases = datasets.load_intents(datasets.HERE / "intent_interrupt.jsonl")
    counts = Counter(c.tool for c in cases)
    assert set(counts) == datasets.INTENT_CHOICES and min(counts[t] for t in ("answer_question", "update_objective",
        "new_objective", "stop_task", "switch_to", "none")) >= 5
    assert all(c.apps for c in cases)
    said = {c.utterance for c in cases}
    assert {"wait, what are you doing?", "no, the other one", "go back to what I had before", "never mind"} <= said


def test_every_intent_case_has_a_running_task_as_the_client_only_routes_then():
    for case in datasets.load_intents():
        assert case.task is not None and case.task["status"] in ("running", "waiting_confirm"), case.id
        assert voice_tools.tools_for(case.purpose, case.state())


def test_the_synthetic_recording_loads_only_when_asked():
    assert all(not c.synthetic for c in datasets.load_steps())
    steps = datasets.load_steps(include_synthetic=True)
    assert [c.tool for c in steps if c.episode == "synthetic_zoom"] == ["click", "type", "click", "click", "done"]
    third = next(c for c in steps if c.id == "synthetic_zoom#3")
    assert third.history == ['1. click "Contacts": ok', '2. type "Search": ok']
    assert third.state()["inputs"] == ["contact"]
    assert voice_tools.tools_for(third.purpose, third.state())


def _recording(tmp_path, **change):
    row = {
        "format": "voice_agent.step/1", "episode": "ct_1", "n": 1, "source": "app", "app": "Notes", "window": "Notes",
        "objective": {"text": "o", "version": 1, "inputs": []}, "history": [],
        "candidates": [{"id": "c1", "role": "AXButton", "label": "OK"}], "tools": [], "frame": None,
        "chosen": {"name": "done", "arguments": {}, "p": 0.9}, "expected": {"name": "done", "arguments": {}},
        "model": "jev-latest", "ms": 400, "recorded_at": "2026-12-17T00:00:00Z", **change,
    }
    (tmp_path / "r.jsonl").write_text(json.dumps(row) + "\n")
    return tmp_path


def test_an_unlabelled_recording_isnt_a_case(tmp_path):
    assert datasets.load_steps(_recording(tmp_path, expected=None)) == []
    [case] = datasets.load_steps(_recording(tmp_path))
    assert (case.id, case.tool) == ("ct_1#1", "done")


@pytest.mark.parametrize(("change", "error"), [
    ({"format": "voice_agent.step/0"}, "format"),
    ({"expected": {"name": "fly", "arguments": {}}}, "aren't all among"),
    ({"expected": {"name": "click", "arguments": {"target": "c9"}}}, "isn't a candidate"),
    ({"candidates": [{"id": "c1"}, {"id": "c1"}]}, "twice"),
    ({"candidates": [{"id": f"c{i}", "label": "x"} for i in range(26)]}, "more than 25"),
])
def test_a_bad_recording_is_refused(tmp_path, change, error):
    with pytest.raises(datasets.DatasetError, match=error):
        datasets.load_steps(_recording(tmp_path, **change))


def test_correctness_grades_choices_and_yes_no_but_not_free_text():
    right = dict(accept=frozenset({"confirm"}), expect_tool="confirm", expect_args={"yes": False})
    assert metrics.is_correct("confirm", {"yes": False}, **right)
    assert not metrics.is_correct("confirm", {"yes": True}, **right)
    assert not metrics.is_correct("stop_task", {}, **right)
    text = dict(accept=frozenset({"new_objective"}), expect_tool="new_objective", expect_args={"text": "open Zoom"})
    assert metrics.is_correct("new_objective", {}, **text)
    assert metrics.is_correct(None, {}, accept=frozenset({"none"}), expect_tool="none", expect_args={})


def test_the_summary_counts_coverage_accuracy_and_frames():
    o = lambda chosen, p, correct, labelled=3: metrics.Outcome("x", "click", chosen, p, {}, correct, 100, labelled=labelled)  # noqa: E731
    outcomes = [o("click", 0.9, True), o("click", 0.7, False), o("none", 0.99, False), o("click", 0.5, True, labelled=0)]
    s = metrics.summarize(outcomes, threshold=0.8, steps=True)
    # A sure none decides too: it counts toward coverage.
    assert (s["n"], s["accuracy"], s["coverage"], s["accuracy_at_threshold"]) == (4, 0.5, 0.5, 0.5)
    assert s["frame_rate"] == 0.25 and s["p50_ms"] == 100


async def test_a_run_asks_each_case_through_the_router(monkeypatch):
    seen = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        pick = "stop_task" if "Stop" in body["state"]["utterance"] else "none"
        return httpx.Response(200, json={"model": "jev-1.13.0", "usage": {"input_tokens": 50, "output_tokens": 1}, "answers": {
            "__tool": {"type": "choice", "choice": pick, "probabilities": {pick: 0.9}},
        }})

    monkeypatch.setattr(jev_route, "_http_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    cases = [c for c in datasets.load_intents() if c.utterance in ("Stop.", "Haha, nice.", "Goodbye.")]
    done = await run.run_set(
        "intent", cases, target=jev_route.JevTarget.mindshub("https://x/v1", "k"), model="jev-latest",
        timeout=1.0, concurrency=2, repeat=1,
    )
    assert {b["model"] for b in seen} == {"jev-latest"}
    assert done["summary"]["threshold"] == voice_tools.threshold_for("voice_intent", "jev-latest")
    assert done["summary"]["n"] == len(cases) == len(seen)
    assert done["summary"]["input_tokens_mean"] == 50.0
    assert "| intent | jev-latest |" in run.table([done])


def test_the_fresh_intent_set_loads():
    cases = datasets.load_intents(datasets.HERE / "intent_fresh.jsonl")
    assert len(cases) == 40 and set(Counter(c.tool for c in cases).values()) == {5}


def test_the_held_out_split_is_fixed_by_id():
    ids = [c.id for c in datasets.load_intents()]
    held = [i for i in ids if run.held_out(i)]
    assert held == [i for i in ids if run.held_out(i)]
    assert 0.2 < len(held) / len(ids) < 0.4


def test_the_liquid_provider_is_a_transport_swap(monkeypatch):
    monkeypatch.setenv("LIQUID_API_KEY", "test-key")
    target, url = run.target_for("liquid", "~/.anton/.env")
    assert (target.url, url, target.mindshub_gateway) == (run.LIQUID_URL, run.LIQUID_URL, False)
    assert "test-key" not in repr(target)


def test_the_recorded_steps_load_and_split_by_episode():
    steps = datasets.load_steps()
    assert len(steps) >= 150
    by_episode: dict[str, set[bool]] = {}
    for c in steps:
        by_episode.setdefault(c.episode, set()).add(run.held_out(c.id))
        assert voice_tools.tools_for(c.purpose, c.state())
    assert all(len(sides) == 1 for sides in by_episode.values())
    held = sum(1 for sides in by_episode.values() if True in sides)
    assert 0.2 < held / len(by_episode) < 0.4


def test_a_step_is_right_on_its_label_or_any_also_right_call():
    label = dict(accept=frozenset({"click"}), expect_tool="click", expect_args={"target": "c16"})
    also = ({"name": "click", "arguments": {"target": "c23"}}, {"name": "type", "arguments": {"target": "c10", "input": "name"}})
    assert metrics.is_correct("click", {"target": "c16"}, **label, also_right=also)
    assert metrics.is_correct("click", {"target": "c23"}, **label, also_right=also)
    assert metrics.is_correct("type", {"target": "c10", "input": "name"}, **label, also_right=also)
    # Exactly: another field, another input or another target is still wrong.
    assert not metrics.is_correct("type", {"target": "c11", "input": "name"}, **label, also_right=also)
    assert not metrics.is_correct("type", {"target": "c10", "input": "address"}, **label, also_right=also)
    assert not metrics.is_correct("click", {"target": "c5"}, **label, also_right=also)


def test_the_loader_reads_and_checks_also_right(tmp_path):
    two = [{"id": "c1", "role": "AXButton", "label": "OK"}, {"id": "c2", "role": "AXButton", "label": "Also OK"}]
    expected = {"name": "click", "arguments": {"target": "c1"}}
    [case] = datasets.load_steps(_recording(
        tmp_path, candidates=two, expected=expected,
        also_right=[{"name": "click", "arguments": {"target": "c2"}}], note="either button",
    ))
    assert case.also_right == ({"name": "click", "arguments": {"target": "c2"}},)
    with pytest.raises(datasets.DatasetError, match="isn't a candidate"):
        datasets.load_steps(_recording(tmp_path, candidates=two, expected=expected,
                                       also_right=[{"name": "click", "arguments": {"target": "c9"}}]))
    with pytest.raises(datasets.DatasetError, match="isn't one of this step's tools"):
        datasets.load_steps(_recording(tmp_path, candidates=two, expected=expected,
                                       also_right=[{"name": "fly", "arguments": {}}]))


def test_the_recorded_also_right_steps_are_loaded():
    steps = datasets.load_steps()
    assert any(c.also_right for c in steps)


def test_the_episode_split_is_by_episode_id_alone():
    """Stable across re-recordings: the same episode id lands on the same side."""
    assert run.held_out("rec_web_shop_red#1") == run.held_out("rec_web_shop_red#9") == run.held_out("rec_web_shop_red")


async def test_frames_mode_re_asks_only_unsure_steps_with_their_frame(tmp_path, monkeypatch):
    """As production: ask without a frame; below the model's threshold, ask again with it."""
    steps = [c for c in datasets.load_steps() if c.episode == datasets.load_steps()[0].episode][:2]
    sure, unsure = steps
    frames = tmp_path / "frames" / sure.episode
    frames.mkdir(parents=True)
    picture = b"\xff\xd8\xff\xe0 not a real screenshot"
    (frames / f"{unsure.id.split('#')[1]}.jpg").write_bytes(picture)
    seen = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        is_unsure = body["state"]["steps so far, oldest first"] == (unsure.history or ["none yet"])
        p = 0.3 if is_unsure and "images" not in body else 0.95
        tokens = 900 if "images" in body else 100
        return httpx.Response(200, json={"model": "d1.3", "usage": {"input_tokens": tokens, "output_tokens": 0, "cost": 1e-05},
                                         "answers": {"__tool": {"type": "choice", "choice": "done", "probabilities": {"done": p}}}})

    monkeypatch.setattr(jev_route, "_http_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    done = await run.run_set(
        "steps", [sure, unsure], target=jev_route.JevTarget(url="https://x/decide", api_key="k"), model="d1.3",
        timeout=1.0, concurrency=1, repeat=1, frames=tmp_path / "frames",
    )
    with_images = [b for b in seen if "images" in b]
    assert len(seen) == 3 and len(with_images) == 1
    assert with_images[0]["images"][0].startswith("data:image/jpeg;base64,")
    by_id = {o["case_id"]: o for o in done["outcomes"]}
    assert by_id[unsure.id]["framed"] and by_id[unsure.id]["frame_tokens"] == 800 and by_id[unsure.id]["p"] == 0.95
    assert not by_id[sure.id]["framed"]
    assert done["summary"]["frame_rate"] == 0.5 and done["summary"]["image_tokens_mean"] == 800
    assert done["summary"]["reasked"] == 1 and done["summary"]["reasked_cleared"] == 1
    assert by_id[unsure.id]["usage"]["cost"] == 2e-05
    # Nothing the run keeps or prints carries the picture.
    encoded = base64.b64encode(picture).decode()
    assert encoded not in json.dumps(done) and encoded not in run.table([done]) + run.frames_table([done])


async def test_a_step_without_its_frame_is_counted_missing(tmp_path, monkeypatch):
    [case] = datasets.load_steps()[:1]

    async def handler(request):
        return httpx.Response(200, json={"model": "d1.3", "answers": {
            "__tool": {"type": "choice", "choice": "done", "probabilities": {"done": 0.1}}}})

    monkeypatch.setattr(jev_route, "_http_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    done = await run.run_set("steps", [case], target=jev_route.JevTarget(url="https://x", api_key="k"), model="d1.3",
                             timeout=1.0, concurrency=1, repeat=1, frames=tmp_path)
    assert done["summary"]["frames_missing"] == 1 and done["summary"]["frame_rate"] == 0.0


async def test_frame_first_sends_the_frame_with_the_only_ask(tmp_path, monkeypatch):
    [case] = datasets.load_steps()[:1]
    episode, _, n = case.id.partition("#")
    (tmp_path / episode).mkdir()
    (tmp_path / episode / f"{n}.jpg").write_bytes(b"\xff\xd8 fake")
    seen = []

    async def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"model": "d1.3", "answers": {
            "__tool": {"type": "choice", "choice": "done", "probabilities": {"done": 0.1}}}})

    monkeypatch.setattr(jev_route, "_http_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    done = await run.run_set("steps", [case], target=jev_route.JevTarget(url="https://x", api_key="k"), model="d1.3",
                             timeout=1.0, concurrency=1, repeat=1, frames=tmp_path, frame_first=True)
    assert len(seen) == 1 and seen[0]["images"][0].startswith("data:image/jpeg;base64,")
    assert not done["outcomes"][0]["framed"]


def test_a_frame_answer_can_have_its_own_bar():
    def o(p, framed, correct):
        return metrics.Outcome(case_id="e#1", expect="click", chosen="click", p=p, arguments={}, correct=correct,
                               ms=1, framed=framed)
    outs = [o(0.7, False, True), o(0.75, True, False), o(0.95, True, True), o(0.5, False, False)]
    same = metrics.with_frame_threshold(outs, threshold=0.6, frame_threshold=0.6)
    stricter = metrics.with_frame_threshold(outs, threshold=0.6, frame_threshold=0.9)
    assert (same["covered"], same["right"]) == (3, 2)
    assert (stricter["covered"], stricter["right"]) == (2, 2)
    low, high = metrics.wilson(51, 56)
    assert round(low, 3) == 0.807 and round(high, 3) == 0.961
    assert metrics.wilson(0, 0) is None


def test_the_route_set_loads_with_both_capability_sets():
    cases = datasets.load_routes()
    assert len(cases) >= 70
    assert {c.capabilities for c in cases} == {"web", "desktop"}
    assert not any(c.tool in ("operate_computer", "open_app", "call_contact", "show_cowork") for c in cases if c.capabilities == "web")
    assert {"ask_anton", "queue_for_anton", "operate_computer", "hang_up", "none"} <= {c.tool for c in cases}


async def test_a_route_case_is_asked_as_voice_operate_asks_it(monkeypatch):
    web = next(c for c in datasets.load_routes() if c.capabilities == "web" and c.recent == [])
    seen = []

    async def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"model": "d1.3", "answers": {
            "__tool": {"type": "choice", "choice": "hang_up", "probabilities": {"hang_up": 0.99}}}})

    monkeypatch.setattr(jev_route, "_http_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    done = await run.run_set("route", [web], target=jev_route.JevTarget(url="https://x", api_key="k"), model="d1.3",
                             timeout=1.0, concurrency=1, repeat=1)
    [asked] = seen
    criteria = asked["questions"]["__tool"]["criteria"]
    assert "operate_computer" not in criteria and "ask_anton" in criteria
    assert asked["state"]["the person's request"] == web.utterance
    assert done["outcomes"][0]["acted"] is True


def test_a_step2_row_is_asked_on_the_servers_own_cut_of_its_observe_answer(tmp_path):
    """voice_agent.step/2 rows carry the redacted observe answer: the state
    is step_state_from_observe's, as POST /decide builds it."""
    from pathlib import Path

    from cowork.services import voice_tools
    from evals.voice_agent import datasets

    observe = json.loads((Path(__file__).parent / "fixtures" / "computer_contract" / "observe-elements-only.json").read_text())
    row = {
        "format": "voice_agent.step/2", "episode": "rec_sound", "n": 1, "app": "System Settings", "window": "",
        "objective": {"text": "Turn on Mute in Sound", "version": 1, "inputs": []}, "history": [],
        "observe": observe, "candidates": [{"id": f"c{i}", "label": f"x{i}"} for i in range(40)],
        "expected": {"name": "click", "arguments": {"target": "c2"}},
    }
    (tmp_path / "rec.jsonl").write_text(json.dumps(row) + "\n")

    [case] = datasets.load_steps(tmp_path)
    assert case.observe == observe
    assert case.state() == voice_tools.step_state_from_observe(
        objective="Turn on Mute in Sound", observe=observe, inputs=[], steps=[],
    )
    assert any(line.startswith("c2: ") for line in case.state()["controls"])

    row["expected"] = {"name": "click", "arguments": {"target": "c999"}}
    (tmp_path / "rec.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(datasets.DatasetError):
        datasets.load_steps(tmp_path)


def test_the_windows_rows_get_a_pcs_keys():
    """ENG-5822: a win32 step row is built with the PC's keys; a Mac's key there is refused."""
    steps = [c for c in datasets.load_steps(include_synthetic=True) if c.episode == "synthetic_windows"]
    assert [c.platform for c in steps] == ["win32"] * 3
    assert [c.tool for c in steps] == ["press_key", "type", "click"]
    [press] = [
        t for t in voice_tools.tools_for(steps[0].purpose, steps[0].state(), platform=steps[0].platform)
        if t["function"]["name"] == "press_key"
    ]
    assert "ctrl+l" in press["function"]["parameters"]["properties"]["key"]["enum"]
    pc = {"synthetic_windows", "synthetic_switch_app_windows"}
    assert all(c.platform == "darwin" for c in datasets.load_steps(include_synthetic=True) if c.episode not in pc)


def test_the_switch_app_rows_offer_it_only_for_another_app():
    """ENG-5822: Chrome to Terminal, Terminal to Chrome, the amended "open the Terminal app", a PC; and
    no switch_app (or none chosen) when the app it needs is in front."""
    steps = {c.id: c for c in datasets.load_steps(include_synthetic=True) if c.episode.startswith("synthetic_switch_app")}
    picks = {k: (c.tool, c.args.get("app")) for k, c in steps.items()}
    assert picks["synthetic_switch_app_amended#1"] == ("switch_app", "Terminal")
    assert picks["synthetic_switch_app_terminal_to_chrome#1"] == ("switch_app", "Google Chrome")
    assert picks["synthetic_switch_app_windows#1"] == ("switch_app", "Windows Terminal")
    front = steps["synthetic_switch_app_already_front#1"]
    names = [t["function"]["name"] for t in voice_tools.tools_for(front.purpose, front.state(), platform=front.platform)]
    assert "switch_app" not in names and front.tool == "done"
    assert steps["synthetic_switch_app_terminal_to_chrome#2"].tool == "type"


def test_a_macs_key_on_a_windows_row_is_refused(tmp_path):
    row = {
        "format": "voice_agent.step/1", "episode": "w", "n": 1, "platform": "win32", "app": "Microsoft Edge",
        "objective": {"text": "Go to the wiki"}, "candidates": [], "expected": {"name": "press_key", "arguments": {"key": "cmd+l"}},
    }
    (tmp_path / "w.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(datasets.DatasetError, match="isn't one of a win32 step's keys"):
        datasets.load_steps(tmp_path)
    (tmp_path / "w.jsonl").write_text(json.dumps({**row, "platform": "linux"}) + "\n")
    with pytest.raises(datasets.DatasetError, match="platform"):
        datasets.load_steps(tmp_path)


def test_the_slack_rows_go_to_a_channel_through_the_quick_switcher():
    """ENG-5770: cmd+k, type the channel (the objective's input), return."""
    steps = [c for c in datasets.load_steps(include_synthetic=True) if c.episode == "synthetic_slack"]
    assert [(c.tool, c.args.get("key") or c.args.get("input")) for c in steps] == [
        ("press_key", "cmd+k"), ("type", "channel"), ("press_key", "return"),
    ]
    assert all(c.inputs == ["channel"] for c in steps)


def test_the_read_first_route_set_loads_and_grades_both_ways():
    """ENG-5822: read-then-act rows must carry read_first with the source app; plain read and plain
    act rows must not."""
    cases = {c.id: c for c in datasets.load_routes(datasets.HERE / "route_read_first.jsonl")}
    assert {c.args["read_first"]["app"] for c in cases.values() if c.args["read_first"]} == {"Terminal", "Notes", "Slack"}
    assert sum(c.args["read_first"] is None for c in cases.values()) >= 3
    form = cases["rf_00"]
    accept, tool = form.accept, form.tool
    given = {"goal": "fill the form", "read_first": {"app": "Terminal", "what": "name"}}
    assert metrics.is_correct(tool, given, accept=accept, expect_tool=tool, expect_args=form.args)
    assert not metrics.is_correct(tool, {"goal": "read the terminal"}, accept=accept, expect_tool=tool, expect_args=form.args)
    assert not metrics.is_correct(tool, {**given, "read_first": {"app": "Notes", "what": "x"}}, accept=accept,
                                  expect_tool=tool, expect_args=form.args)
    plain = cases["rf_03"]
    assert metrics.is_correct(tool, {"goal": "read the error"}, accept=accept, expect_tool=tool, expect_args=plain.args)
    assert not metrics.is_correct(tool, given, accept=accept, expect_tool=tool, expect_args=plain.args)


def test_the_open_apps_route_rows_carry_the_running_apps():
    """ENG-5822: "what apps do I have open?" is answered by the operator (none); "switch to Slack" when
    Slack only runs is open_app. The running apps reach the route state."""
    cases = {c.id: c for c in datasets.load_routes(datasets.HERE / "route_open_apps.jsonl")}
    assert {k: c.tool for k, c in cases.items()} == {"oa_00": "none", "oa_01": "none", "oa_02": "open_app", "oa_03": "open_app"}
    assert "Slack" in cases["oa_02"].open_apps
    state = voice_tools.route_state(request="Switch to Slack.", recent=[], screen="", open_apps=list(cases["oa_02"].open_apps))
    assert state["apps open on their computer, front first"][1] == "Slack"


def test_the_desktop_v2_route_set_has_the_smoke_tests_tab_cases():
    """The 24 Dec smoke test, anonymised: tab changes are operate_computer with the look and widget tools offered."""
    cases = datasets.load_routes(datasets.HERE / "route_desktop_v2.jsonl")
    assert {c.capabilities for c in cases} == {"desktop_v2"}
    tabs = [c for c in cases if "tab" in c.utterance.lower() and not c.utterance.startswith("What")]
    assert len(tabs) >= 5 and {c.tool for c in tabs} == {"operate_computer"}
