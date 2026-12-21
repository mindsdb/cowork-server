"""The v1+strategy plan path (ENG-5836, cowork.services.voice_strategy): a background strategy from the person's
reasoning model beside v1's steps, never on the step's path."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cowork.services import tool_router, voice_consult, voice_strategy, voice_v2
from cowork.handlers import jev_route

V2 = Path(__file__).parent.parent / "evals" / "voice_agent" / "datasets" / "v2"
FORM = next(json.loads(line) for line in (V2 / "resolver.jsonl").read_text().splitlines()
            if json.loads(line)["id"] == "r2_submit")["given"]
ACCESS = tool_router.Access(target=jev_route.JevTarget(url="https://decisions.example", api_key="k"), model="jev-latest")
SCOPE = SimpleNamespace(org_id="o", user_id="u")


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(voice_strategy, "_kept", type(voice_strategy._kept)())
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1+strategy")


@pytest.fixture
def model(monkeypatch):
    """The reasoning model (``state.lines`` after ``state.gate``), the help consult, and the decisions model
    (v1's step clicks c6; the relevance answer is ``state.relevant``)."""
    state = SimpleNamespace(lines="Find the form first\nFill name then email\nDon't submit twice", gate=asyncio.Event(),
                            relevant="yes", calls=[], consults=[], strategies=0)
    state.gate.set()

    class Backend:
        def __init__(self):
            self.llm = SimpleNamespace(plan=self.plan)

        async def plan(self, **kwargs):
            state.strategies += 1
            await state.gate.wait()
            return SimpleNamespace(content=state.lines, model="reasoner-x")

        async def close(self):
            pass

    async def opener():
        return Backend()

    async def consult(scope, **kwargs):
        state.consults.append(kwargs)
        return voice_consult.Consulted(plan=["Close the dialog, then retry Submit"], where="A dialog covers the form")

    async def forward(target, payload, *, timeout_seconds):
        state.calls.append(payload)
        answers = {q: {"type": "choice", "choice": "none", "probabilities": {"none": 0.9}}
                   for q, body in payload["questions"].items() if body["type"] == "choice"}
        tool = next(q for q in payload["questions"] if q.endswith("__tool"))
        answers[tool] = {"type": "choice", "choice": "click", "probabilities": {"click": 0.95}}
        target_q = tool.replace("__tool", "click__target") if tool != "__tool" else "click__target"
        answers[target_q] = {"type": "choice", "choice": "c6", "probabilities": {"c6": 0.95}}
        if "strategy_relevant" in payload["questions"]:
            answers["strategy_relevant"] = {"type": "choice", "choice": state.relevant,
                                            "probabilities": {state.relevant: 0.9}}
        return {"answers": answers, "model": "jev-latest"}

    monkeypatch.setattr(voice_consult, "consult", consult)
    monkeypatch.setattr(jev_route, "forward_decision", forward)
    state.ctx = lambda: voice_v2.StrategyContext(scope=SCOPE, opener=opener)
    return state


def _given(epoch: int = 1, **extra) -> dict:
    return {**FORM, "group": {"id": "q1", "goal": "sign up", "epoch": epoch}, **extra}


async def test_the_first_step_never_waits_for_the_strategy(model):
    model.gate.clear()  # the reasoning model hasn't answered
    d = await asyncio.wait_for(voice_v2.plan(ACCESS, "sign me up", _given(), strategy=model.ctx()), 2.0)
    assert d.first["kind"] == "element.press" and d.strategy_note == {"shown": "", "relevant": "", "started": ["strategy"]}
    assert "strategy_relevant" not in model.calls[-1]["questions"]  # nothing to ask about yet
    model.gate.set()


async def test_a_landed_strategy_is_an_opinion_beside_the_next_step_with_its_relevance_asked(model):
    await voice_v2.plan(ACCESS, "sign me up", _given(), strategy=model.ctx())
    await voice_strategy.landed(SCOPE, "sign me up", _given())
    d = await voice_v2.plan(ACCESS, "sign me up", _given(), strategy=model.ctx())
    payload = model.calls[-1]
    shown = [v for k, v in payload["state"].items() if k.startswith("a suggested approach")]
    assert shown == ["Find the form first\nFill name then email\nDon't submit twice"]
    assert "strategy_relevant" in payload["questions"] and len(model.calls) == 2  # one decisions call per step
    assert d.strategy_note["relevant"] == "yes" and d.first["kind"] == "element.press"


async def test_a_strategy_judged_no_longer_relevant_is_dropped_and_a_fresh_one_started(model):
    await voice_v2.plan(ACCESS, "sign me up", _given(), strategy=model.ctx())
    await voice_strategy.landed(SCOPE, "sign me up", _given())
    model.relevant, model.lines = "no", "A newer approach"
    await voice_v2.plan(ACCESS, "sign me up", _given(), strategy=model.ctx())
    assert (await voice_strategy.landed(SCOPE, "sign me up", _given())).lines == ["A newer approach"]
    assert model.strategies == 2


async def test_a_new_epoch_never_sees_the_old_goals_strategy(model):
    await voice_v2.plan(ACCESS, "sign me up", _given(epoch=1), strategy=model.ctx())
    await voice_strategy.landed(SCOPE, "sign me up", _given(epoch=1))
    model.gate.clear()
    await voice_v2.plan(ACCESS, "sign me up", _given(epoch=2), strategy=model.ctx())
    assert not any(k.startswith("a suggested approach") for k in model.calls[-1]["state"])
    model.gate.set()


async def test_a_stuck_step_starts_an_unlock_from_the_help_consult_once_per_miss(model):
    await voice_v2.plan(ACCESS, "sign me up", _given(), strategy=model.ctx())
    await voice_strategy.landed(SCOPE, "sign me up", _given())
    failed = _given(attempts=[{"action": {"kind": "element.press", "target": {"element_id": 6, "table_id": "t-form"}},
                               "status": "failed", "error": "element not found"}])
    d = await voice_v2.plan(ACCESS, "sign me up", failed, strategy=model.ctx())
    assert d.strategy_note["started"] == ["unlock"]
    unlocked = await voice_strategy.landed(SCOPE, "sign me up", failed)
    assert len(model.consults) == 1
    sent = model.consults[0]
    assert sent["mode"] == "help" and "element not found" in sent["stuck"] and "Fill name then email" in sent["stuck"]
    assert sent["observe"]["elements"]["items"][0]["name"] == FORM["stage"]["elements"][0]["label"]
    again = await voice_v2.plan(ACCESS, "sign me up", failed, strategy=model.ctx())
    assert again.strategy_note["started"] == [] and again.strategy_note["shown"] == "unlock"  # once per miss; now shown
    assert unlocked.kind == "unlock" and unlocked.lines[0] == "Close the dialog, then retry Submit"


async def test_off_the_strategy_path_nothing_changes(model, monkeypatch):
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    d = await voice_v2.plan(ACCESS, "sign me up", _given(), strategy=model.ctx())
    assert not d.strategy_note and model.strategies == 0 and "strategy_relevant" not in model.calls[-1]["questions"]


async def test_where_the_steps_would_hand_over_the_help_consults_next_step_runs_instead(model, monkeypatch):
    async def consult(scope, **kwargs):
        model.consults.append(kwargs)
        return voice_consult.Consulted(plan=["Use the other Submit"], next={"name": "click", "arguments": {"target": "c5"}},
                                       confident=True)

    monkeypatch.setattr(voice_consult, "consult", consult)
    # Two misses on c6: v1 picks c6 again, a repeat, so today's path hands over.
    missed = {"action": {"kind": "element.press", "target": {"element_id": 6, "table_id": FORM["stage"]["table_id"]}},
              "status": "failed", "error": "nothing happened"}
    d = await voice_v2.plan(ACCESS, "sign me up", _given(attempts=[missed, missed]), strategy=model.ctx())
    assert (d.first["kind"], d.first["target"]) == ("element.press", {"element_id": 5, "table_id": FORM["stage"]["table_id"]})
    assert d.by == "reasoner" and d.slow and d.strategy_note["rescued"] == "element.press"
    assert len(model.consults) == 1 and "Two misses" in model.consults[0]["stuck"]


async def test_off_the_strategy_path_two_misses_hand_over_as_today(model, monkeypatch):
    monkeypatch.setattr(voice_v2, "plan_path", lambda: "v1")
    missed = {"action": {"kind": "element.press", "target": {"element_id": 6, "table_id": FORM["stage"]["table_id"]}},
              "status": "failed", "error": "nothing happened"}
    d = await voice_v2.plan(ACCESS, "sign me up", _given(attempts=[missed, missed]), strategy=model.ctx())
    # In a group the hand-over is a replan, sent with an escalate the client follows.
    assert not model.consults and d.replan and [a["kind"] for a in d.actions] == ["escalate"]


async def test_another_requests_cancel_of_the_groups_task_never_kills_this_request(monkeypatch):
    """The independent review: a fresh strategy (a "no", a new epoch) cancels the group's task while another request
    waits on it in a rescue; that request hands over as before, never raises."""
    scope, given = SCOPE, _given()
    entry = voice_strategy._entry(scope, "the goal", given)
    entry.task = asyncio.ensure_future(asyncio.sleep(10))
    monkeypatch.setattr(voice_strategy, "unlock", lambda *a, **k: False)
    asyncio.get_running_loop().call_later(0.01, entry.task.cancel)
    assert await voice_strategy.rescue(scope, "the goal", given, None, stuck="x", observe={}, last_steps=[],
                                       within=1.0) == (False, None)


async def test_a_hand_over_never_waits_for_a_slow_unlock_and_the_next_one_adopts_it(model, monkeypatch):
    """Steps never wait on the strategy: a slow unlock lets this step hand over at once; once it lands, the next
    stuck step runs its next step."""
    gate = asyncio.Event()

    async def consult(scope, **kwargs):
        model.consults.append(kwargs)
        await gate.wait()
        return voice_consult.Consulted(plan=["Use the other Submit"], next={"name": "click", "arguments": {"target": "c5"}},
                                       confident=True)

    monkeypatch.setattr(voice_consult, "consult", consult)
    missed = {"action": {"kind": "element.press", "target": {"element_id": 6, "table_id": FORM["stage"]["table_id"]}},
              "status": "failed", "error": "nothing happened"}
    ctx = model.ctx()
    started = asyncio.get_running_loop().time()
    d = await voice_v2.plan(ACCESS, "sign me up", _given(attempts=[missed, missed]), strategy=ctx)
    assert asyncio.get_running_loop().time() - started < 0.5 and d.replan and "rescued" not in d.strategy_note
    gate.set()
    await voice_strategy.landed(SCOPE, "sign me up", _given(attempts=[missed, missed]))
    d = await voice_v2.plan(ACCESS, "sign me up", _given(attempts=[missed, missed]), strategy=model.ctx())
    assert d.strategy_note.get("rescued") == "element.press"
