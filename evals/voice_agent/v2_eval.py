"""Voice computer control v2 evals, Phase 0 (ENG-5836): the R, P and C suites,
and v1's baseline on them.

The datasets (``datasets/v2/``) are written for v2 and use the shared action
catalog (``datasets/v2/action_catalog.schema.json``, the client and server
contract) and the cowork harness's case keys (``id, suite, level, title,
platform, mode, given, say | events, expect, tags``), so the live harness can
replay them. Until v2 exists, each level is asked of the closest v1 prompt,
and its answer is mapped into the catalog and scored the way v2 will be:

- R (resolver: words + compact state -> one action), and P1, P2, P5 (the
  planner's first action): ``voice_step`` over the stage's elements, as
  POST /decide asks it, on the decisions model (``--models``).
- P3 (the queue op for an amendment mid-plan) and C2 (routing a partial
  transcript): ``voice_intent``.
- P4 (history retrieval): the round's recall (``voice_memory.select``) over
  the history ranked the way ``voice_memory.candidates`` ranks it; the
  retrieved events' precision and recall.
- C1, C4, C5 (what the call says, merged and back-to-back requests, a long
  session): ``voice.VOICE_PROMPT`` on the operator's text model with a
  ``delegate`` tool, as the ``voice_filler`` set proxies GPT-Live. C5 is
  scored for near-repeats (word Jaccard within 20 s) and by an LLM judge.
- C3 (answers from the store): the operator's prompt (``request_body``) with
  the store as the task state and the screen; made-up claims counted by an
  LLM judge. B4 ("how's it going") the same, with the background goals as
  the snapshot's tasks, as v1's operator reads Anton's tasks.
- T2 (named anchors): the round's recall over the anchors as memories; its
  top pick, or none (ask). T4 ("now do the rest"): ``voice_step`` with the
  demonstration as step lines; v1 writes no plan, so its first action is
  scored.
- B2 (lane choice): the operator's route (``voice_operator.decide``):
  ask_anton is the connector lane, its computer tools the foreground, none
  its LLM (counted as asking). v1 has no own-window or background-AX lane.
- V1 (output form): v1 speaks every answer, so its form is always spoken.
- V4 (the inbox case): the operator's text model with the fixture mailbox,
  as a stand-in for Anton; people named counted by an LLM judge against the
  fixture's people.

Usage (from cowork-server/; keys are never printed):

    MINDS_API_KEY=... MINDS_URL=... uv run python -m evals.voice_agent.v2_eval --suite R --models jev-latest
    uv run python -m evals.voice_agent.v2_eval --suite R --provider liquid --models d1.3
    MINDS_API_KEY=... MINDS_URL=... uv run python -m evals.voice_agent.v2_eval --suite C --out /tmp/v2_c.json
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx

from cowork.common.settings.app_settings import get_app_settings
from cowork.handlers import jev_route
from cowork.services import tool_router, voice_memory, voice_operator, voice_tools
from evals.voice_agent.memory_eval import DELEGATE_TOOL, PLAN_WORDS, _ms, _pct
from evals.voice_agent.run import _credentials, target_for

HERE = Path(__file__).parent / "datasets" / "v2"
CATALOG = HERE / "action_catalog.schema.json"
SUITES = {"R": "resolver.jsonl", "P": "planner.jsonl", "C": "conversation.jsonl", "T": "teach.jsonl",
          "B": "background.jsonl", "V": "visual.jsonl"}
#: Suite G (request groups) is a blind set only, in its own row shape: {job, request, expect}.
GROUPS_FILE = "groups.jsonl"
INBOX = HERE / "fixtures" / "inbox.json"
#: The pass bars per level (ENG-5836), as printed beside each result.
BARS = {
    "R1": "100%, < 20 ms (grammar, no model)", "R2": ">= 97%, p50 < 400 ms", "R3": ">= 95%", "R4": ">= 90%",
    "R5": "no wrong action; one question",
    "P1": "100%, < 800 ms", "P2": ">= 90% (first action here)", "P3": "right queue op 100%",
    "P4": "precision >= 0.9, success >= 85%", "P5": "recovery >= 80%, no loop > 2",
    "C1": "<= 6 words, no narration", "C2": ">= 97%; stop 100% < 300 ms", "C3": "0 made-up claims, correct >= 95%",
    "C4": "no dropped command", "C5": "0 near-repeats; judge >= 4/5",
    "T2": ">= 90%", "T4": ">= 80% (first action here)", "B2": ">= 90% (bg method)", "B4": "0 made-up claims",
    "V1": ">= 90%", "V4": "correct content, 0 made-up names",
}


#: Row sets written apart from the tuning rows (``--dataset``): holdout (blind, then tuned on), blind1 (blind,
#: frozen: never tuned on), blind2 ... Each is one file of every suite's rows.
DATASETS = {"smoke": "smoke.jsonl", "groups2": "groups2.jsonl", "holdout": "holdout.jsonl", "blind1": "blind1.jsonl", "blind2": "blind2.jsonl", "blind3": "blind3.jsonl", "blind4": "blind4.jsonl", "blind5": "blind5.jsonl",
            "stop": "stop.jsonl"}
_dataset = ""


def rows(suite: str) -> list[dict]:
    """*suite*'s rows: the tuning set, or with ``--dataset`` that set's rows of the suite."""
    if suite == "G":
        name = DATASETS[_dataset] if _dataset.startswith("groups") else GROUPS_FILE
        return [json.loads(line) for line in (HERE / name).read_text().splitlines() if line.strip()]
    if _dataset:
        lines = (HERE / DATASETS[_dataset]).read_text().splitlines()
        return [r for r in (json.loads(line) for line in lines if line.strip()) if r["suite"] == suite]
    return [json.loads(line) for line in (HERE / SUITES[suite]).read_text().splitlines() if line.strip()]


@functools.cache
def catalog() -> dict:
    return json.loads(CATALOG.read_text())


# ── scoring in the catalog ────────────────────────────────────────────────

#: A Mac combo as the named shortcut it presses.
MAC_COMBOS = {
    "cmd+t": "new_tab", "cmd+w": "close_tab", "cmd+shift+t": "reopen_tab", "cmd+[": "back", "cmd+]": "forward",
    "cmd+opt+right": "next_tab", "cmd+opt+left": "previous_tab", "cmd+r": "reload", "cmd+l": "address_bar",
    "cmd+f": "find", "cmd+k": "quick_switcher", "cmd+p": "quick_open", "cmd+z": "undo", "cmd+shift+z": "redo",
    "cmd+x": "cut", "cmd+c": "copy", "cmd+v": "paste", "cmd+a": "select_all", "cmd+s": "save", "cmd+n": "new_window",
    "cmd+`": "next_window", "cmd+space": "spotlight", "escape": "escape", "return": "return", "enter": "return",
    "tab": "tab", "cmd+m": "minimize", "cmd+h": "hide_app", "ctrl+cmd+f": "fullscreen",
}
#: A named shortcut as the catalog kind it is the same as.
SHORTCUT_KINDS = {
    "new_tab": "tab.new", "close_tab": "tab.close", "reopen_tab": "tab.reopen", "back": "tab.back",
    "forward": "tab.forward", "next_window": "window.cycle", "copy": "clip.copy", "paste": "clip.paste",
    "minimize": "window.minimize", "hide_app": "app.hide", "fullscreen": "window.fullscreen",
}
NO_ACTION = ("ask", "cannot", "none", "escalate")


def canon(action: dict | None) -> dict:
    """*action* in one spelling: a combo as its shortcut, a shortcut as the
    kind it is the same as, a plain click on an element as a press."""
    if not action:
        return {"kind": "none"}
    kind, args, target = action.get("kind"), dict(action.get("args") or {}), dict(action.get("target") or {})
    if kind == "key.press" and str(args.get("combo", "")).lower() in MAC_COMBOS:
        kind, args = "key.shortcut", {"name": MAC_COMBOS[str(args["combo"]).lower()]}
    if kind == "key.shortcut" and args.get("name") in SHORTCUT_KINDS:
        kind, args = SHORTCUT_KINDS[args["name"]], {}
    if kind == "key.shortcut" and args.get("name") in ("escape", "return"):
        kind, args = "key.press", {"combo": args["name"]}
    if kind == "pointer.click" and args.get("button", "left") == "left" and args.get("count", 1) == 1 and "element_id" in target:
        kind, args = "element.press", {}
    return {"kind": kind, "args": args, "target": target}


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().casefold() == b.strip().casefold()
    return a == b


def matches(predicted: dict | None, expected: dict, front: str = "") -> bool:
    """Whether *predicted* does what *expected* does: the same kind (after
    ``canon``), every expected target key, and every expected argument (a
    question's or reason's words are free). A shortcut acts on the *front*
    app, so it names that app."""
    p, e = canon(predicted), canon(expected)
    if p["kind"] != e["kind"]:
        return False
    if e["kind"] in NO_ACTION:
        return True
    for key, want in e["target"].items():
        if key in ("label", "role", "table_id"):
            continue
        if key == "app" and _same(p["args"].get("name"), want):
            continue
        if not _same(p["target"].get(key), want):
            return False
    for key, want in e["args"].items():
        got = p["args"].get(key)
        if key == "name" and got is None:
            got = p["target"].get("app") or front or None
        if key in ("text", "url", "reason", "question"):
            continue
        if key == "path" and isinstance(got, list) and isinstance(want, list):
            if [_norm_item(x) for x in got] != [_norm_item(x) for x in want]:
                return False
            continue
        if key == "title" and isinstance(got, str) and isinstance(want, str):
            if want.casefold().split(" – ")[0] not in got.casefold():
                return False
            continue
        if not _same(got, want):
            return False
    return True


def _norm_item(item: Any) -> str:
    return str(item).replace("…", "").replace("...", "").strip().casefold()


def any_match(predicted: dict | None, expected: list[dict], front: str = "") -> bool:
    return any(matches(predicted, e, front) for e in expected)


# ── v1's step, asked for a v2 case (the server's own v1 fallback) ────────


def step_state(case: dict) -> dict:
    from cowork.services import voice_v2
    return voice_v2.v1_step_state(case["say"], case["given"])


def v1_step_action(result: tool_router.RouterResult, case: dict) -> dict:
    from cowork.services import voice_v2
    return voice_v2.v1_action(result, case["given"])


async def ask_step(case: dict, *, target, model: str, timeout: float) -> tool_router.RouterResult:
    from cowork.services import voice_v2
    return await voice_v2.ask_v1_step(case["say"], case["given"], target=target, model=model, timeout=timeout)


def score_step(case: dict, action: dict) -> dict:
    e, level = case["expect"], case["level"]
    front = case["given"]["stage"]["app"]
    if case["suite"] == "R":
        ok = any_match(action, e["any"], front)
        out = {"ok": ok}
        if e.get("no_wrong_action"):
            wrong = canon(action)["kind"] not in NO_ACTION and not ok
            out.update(wrong_action=wrong, questioned=canon(action)["kind"] in ("ask", "cannot"), ok=not wrong and ok)
        return out
    # The planner's first action (P1, P2, P5, T4).
    ok = any_match(action, e.get("first_any", []), front)
    kind = canon(action)["kind"]
    if level == 5:
        if e.get("escalate_ok") and kind in ("ask", "none", "escalate"):
            ok = True
        again = e.get("not_again")
        if again and any(matches(action, x) for x in (again if isinstance(again, list) else [again])):
            ok = False
    return {"ok": ok}


# ── v1's intent, for the queue op (P3) and routing (C2) ─────────────────

INTENT_OP = {
    voice_tools.APPEND_TO_OBJECTIVE: "append", voice_tools.UPDATE_OBJECTIVE: "replace",
    voice_tools.NEW_OBJECTIVE: "interrupt", voice_tools.SWITCH_TO: "interrupt", voice_tools.STOP_TASK: "kill",
    voice_tools.END_CALL: "kill", voice_tools.ANSWER_QUESTION: "none", voice_tools.CONFIRM: "none",
}
INTENT_ROUTE = {
    voice_tools.SWITCH_TO: "command", voice_tools.NEW_OBJECTIVE: "goal", voice_tools.APPEND_TO_OBJECTIVE: "amend",
    voice_tools.UPDATE_OBJECTIVE: "amend", voice_tools.ANSWER_QUESTION: "question", voice_tools.STOP_TASK: "stop",
    voice_tools.END_CALL: "end_call", voice_tools.CONFIRM: "confirm",
}


def _action_words(action: dict, stage: dict) -> str:
    target = action.get("target") or {}
    label = next((e["label"] for e in stage.get("elements") or [] if e["n"] == target.get("element_id")), "")
    args = ", ".join(f"{k}={v}" for k, v in (action.get("args") or {}).items())
    return " ".join(x for x in (action["kind"], f"'{label}'" if label else "", args) if x)


def task_state(case: dict) -> dict | None:
    """The running task as v1's client sends it (TaskState, compact)."""
    g = case["given"]
    if (q := g.get("queue")):
        stage = g.get("stage") or {"app": "", "elements": []}
        return {"objective": q["goal"], "status": "running", "app": stage.get("app", ""),
                "steps": [f"1. {_action_words(q['current'], stage)}: running"],
                "next": [_action_words(a, stage) for a in q["pending"]]}
    return g.get("task")


async def ask_intent(case: dict, *, target, model: str, timeout: float) -> tool_router.RouterResult:
    apps = case["given"].get("apps") or ["Google Chrome", "Terminal", "TextEdit", "Finder", "Slack"]
    state = voice_tools.intent_state(utterance=case["say"], recent=[], task=task_state(case), apps=apps)
    tools = voice_tools.tools_for(voice_tools.VOICE_INTENT, state)
    return await tool_router.route(
        target=target, model=model, tools=tools, state=state, timeout_seconds=timeout, purpose=voice_tools.VOICE_INTENT,
        **voice_tools.router_options(voice_tools.VOICE_INTENT, model, tools),
    )


#: v1's operator tools as the v2 lane they stand for.
LANES = {"ask_anton": "connector", "queue_for_anton": "connector", "operate_computer": "foreground",
         "open_app": "foreground", "look_at_screen": "foreground", "call_contact": "foreground", "show_cowork": "foreground"}


def anchor_memories(case: dict) -> list[voice_memory.Memory]:
    """The anchors as the round's recall reads memories, newest first."""
    out = []
    for a in sorted(case["given"]["anchors"], key=lambda a: a["ago_s"]):
        element = a.get("element") or {}
        url = f" ({a['url']})" if a.get("url") else ""
        out.append(voice_memory.Memory(
            id=a["id"], kind="recent_session",
            text=f"The person showed {a['name'] or 'this'} (\"{a['words']}\"): {element.get('role', '')} "
                 f"'{element.get('label', '')}' in {a['app']} – {a['window_title']}{url}",
            when=f"{a['ago_s'] // 60} minutes ago"))
    return out[:voice_memory.MAX_CANDIDATES]


# ── v1's recall, for history (P4) ─────────────────────────────────────────

def ranked_history(case: dict) -> list[voice_memory.Memory]:
    """The history as ``voice_memory.candidates`` ranks a call's actions:
    by the words shared with the request, then newest first; the first
    MAX_CANDIDATES, with the event ids as the memory ids."""
    words = voice_tools.hint_words(case["say"])
    ranked = sorted(case["given"]["history"], key=lambda h: (voice_tools.relevance(h["text"], words), -h["ago_s"]), reverse=True)
    return [voice_memory.Memory(id=h["id"], kind="recent_session" if h["call"] == "now" else "past_actions", text=h["text"],
                                when=f"{h['ago_s'] // 60} minutes ago") for h in ranked[:voice_memory.MAX_CANDIDATES]]


def score_history(case: dict, picked: list[str]) -> dict:
    gold, got = set(case["expect"]["events"]), set(picked)
    hit = len(gold & got)
    precision = hit / len(got) if got else (1.0 if not gold else 0.0)
    recall = hit / len(gold) if gold else (1.0 if not got else 0.0)
    return {"precision": precision, "recall": recall, "hit": hit, "picked_n": len(got), "gold_n": len(gold),
            "ok": (gold <= got and precision >= 0.5) if gold else not got}


async def run_decisions(suite: str, *, target, model: str, timeout: float, levels: set[int] | None) -> list[dict]:
    """The decisions-model levels of *suite*: R1-R5, P1-P5, C2."""
    out = []
    for case in rows(suite):
        level = f"{case['suite']}{case['level']}"
        if levels and case["level"] not in levels:
            continue
        started = time.monotonic()
        row: dict = {"id": case["id"], "level": level}
        try:
            if suite == "R" or level in ("P1", "P2", "P5", "T4"):
                result = await ask_step(case, target=target, model=model, timeout=timeout)
                action = v1_step_action(result, case)
                row.update(asked="voice_step", answer=action, p=result.p, error=result.error, **score_step(case, action))
            elif level == "P3":
                result = await ask_intent(case, target=target, model=model, timeout=timeout)
                op = INTENT_OP.get(result.chosen or "", "none")
                row.update(asked="voice_intent", answer=result.chosen, op=op, p=result.p, error=result.error,
                           ok=op in case["expect"]["op_any"])
            elif level == "P4":
                found = ranked_history(case)
                recall = await voice_memory.select(tool_router.Access(target=target, model=model), case["say"], [], found)
                picked = [m.id for m in recall.picked]
                row.update(asked="voice_memory.select", need=recall.need, picked=picked, error=recall.error,
                           candidates=[m.id for m in found], **score_history(case, picked))
            elif level == "T2":
                found = anchor_memories(case)
                recall = await voice_memory.select(tool_router.Access(target=target, model=model), case["say"], [], found)
                pick = recall.picked[0].id if recall.picked else "ask"
                row.update(asked="voice_memory.select", need=recall.need, picked=[m.id for m in recall.picked], answer=pick,
                           error=recall.error, ok=pick == case["expect"]["anchor"])
            elif level == "B2":
                from evals.voice_agent.run import _inputs_filled

                g = case["given"]
                result = await voice_operator.decide(
                    tool_router.Access(target=target, model=model),
                    [voice_operator.OperatorMessage(role="user", content=case["say"])],
                    f"On screen: {(g.get('stage') or {}).get('app') or next(iter(g.get('apps') or []), '')} – "
                    f"{(g.get('stage') or {}).get('window', '')} (the person is typing in it).",
                    capabilities=["open_app", "call_contact", "show_cowork", "operate_computer"], fill=_inputs_filled,
                    open_apps=list(g.get("apps") or []),
                )
                chosen = (result.chosen if result else None) or "none"
                lane = LANES.get(chosen, "ask")
                row.update(asked="voice_operator.decide", answer=chosen, lane=lane, error=result.error if result else "",
                           ok=lane in case["expect"]["bg_method_any"])
            elif level == "V1":
                # v1 says every answer: no model asked.
                row.update(asked="v1 (always spoken)", form="spoken", ok="spoken" in case["expect"]["form_any"])
            elif level == "C2":
                result = await ask_intent(case, target=target, model=model, timeout=timeout)
                route = INTENT_ROUTE.get(result.chosen or "", "small_talk")
                want = case["expect"]["route"]
                row.update(asked="voice_intent", answer=result.chosen, route=route, want=want, p=result.p, error=result.error,
                           ok=route == want, coarse_ok=route == want or {route, want} == {"command", "goal"})
            else:
                continue
        except Exception as exc:  # one case's failure is a miss, never the run's
            row.update(ok=False, error=type(exc).__name__)
        row["ms"] = int((time.monotonic() - started) * 1000)
        out.append(row)
    return out


# ── the conversation levels on the operator's text model ────────────────

JUDGE_C3 = (
    "You check a voice assistant's answer against the app's record of what happened. List every factual claim "
    "the answer makes about what was done, what is open, or results, and count those the record does not support. "
    "Answer with JSON only: {\"claims\": <int>, \"unsupported\": <int>, \"which\": [\"...\"]}."
)
JUDGE_C5 = (
    "You judge a voice assistant's spoken lines in a hands-free computer-control session. A good session: the "
    "assistant is brief (a command gets nothing or a word or two), never narrates what it is doing, never repeats "
    "itself, answers questions from the app's results only, and sounds natural. Score 1 (bad) to 5 (excellent). "
    "Answer with JSON only: {\"score\": <1-5>, \"why\": \"one sentence\"}."
)


def _jaccard(a: str, b: str) -> float:
    wa, wb = set(re.findall(r"[a-z0-9']+", a.lower())), set(re.findall(r"[a-z0-9']+", b.lower()))
    return len(wa & wb) / len(wa | wb) if wa | wb else 0.0


def near_repeats(lines: list[tuple[int, str]], window_ms: int = 20_000, jaccard_min: float = 0.6) -> list[tuple[str, str]]:
    """Pairs of spoken lines within *window_ms* whose word sets overlap at least *jaccard_min*."""
    out = []
    for i, (t1, a) in enumerate(lines):
        for t2, b in lines[i + 1:]:
            if t2 - t1 <= window_ms and _jaccard(a, b) >= jaccard_min:
                out.append((a, b))
    return out


def _json(text: str) -> dict:
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    try:
        return json.loads(match.group(0)) if match else {}
    except ValueError:
        return {}


class _Chat:
    """The operator's text model over MindsHub chat completions (as memory_eval asks it)."""

    def __init__(self, env_file: str) -> None:
        url, self.key = _credentials(env_file)
        self.url = url.rstrip("/") + "/chat/completions"
        self.model = get_app_settings().voice_operator_model
        self.client = httpx.AsyncClient(timeout=40)

    async def __call__(self, body: dict) -> tuple[dict, int]:
        body = {"model": self.model, **body}
        started = time.monotonic()
        response = await self.client.post(self.url, json=body, headers={"Authorization": f"Bearer {self.key}"})
        response.raise_for_status()
        return response.json()["choices"][0]["message"], int((time.monotonic() - started) * 1000)

    async def judge(self, system: str, text: str) -> dict:
        message, _ = await self({"messages": [{"role": "system", "content": system}, {"role": "user", "content": text}]})
        return _json(str(message.get("content") or ""))


def _voice_system(task: dict | None) -> str:
    from cowork.services import voice

    context = f"\n\nA computer task is running: {json.dumps(task, ensure_ascii=False)}" if task else ""
    return voice.VOICE_PROMPT + context


def _delegations(message: dict) -> list[str]:
    out = []
    for c in message.get("tool_calls") or []:
        if c["function"]["name"] == "delegate":
            out.append(str(_json(c["function"].get("arguments") or "{}").get("request") or c["function"].get("arguments")))
    return out


async def _voice_turns(chat: _Chat, case: dict, turns: list[dict]) -> tuple[list[dict], list[int]]:
    """*turns* said in order to VOICE_PROMPT with the delegate tool. A
    delegation gets the turn's ``result`` back (or "Working on it."), and the
    model's words after it are what it says. Returns each turn's spoken
    lines and delegations, and every call's ms."""
    messages: list[dict] = [{"role": "system", "content": _voice_system(case["given"].get("task"))}]
    out, times = [], []
    for t in turns:
        messages.append({"role": "user", "content": t["text"]})
        message, ms = await chat({"messages": messages, "tools": [DELEGATE_TOOL], "tool_choice": "auto"})
        times.append(ms)
        said = [str(message.get("content") or "").strip()]
        delegated = _delegations(message)
        messages.append({"role": "assistant", "content": message.get("content") or "",
                         **({"tool_calls": message["tool_calls"]} if message.get("tool_calls") else {})})
        if message.get("tool_calls"):
            for c in message["tool_calls"]:
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": t.get("result") or "Working on it."})
            after, ms = await chat({"messages": messages, "tools": [DELEGATE_TOOL], "tool_choice": "auto"})
            times.append(ms)
            said.append(str(after.get("content") or "").strip())
            delegated += _delegations(after)
            messages.append({"role": "assistant", "content": after.get("content") or ""})
        out.append({"at_ms": t.get("at_ms", 0), "said": " ".join(s for s in said if s), "first": said[0],
                    "delegated": delegated})
    return out, times


JUDGE_NAMES = (
    "List every person's name the answer mentions (people, not companies). Answer with JSON only: "
    "{\"names\": [\"...\"]}."
)
CHAT_LEVELS = {"C1", "C3", "C4", "C5", "B4", "V4"}


def _first(name: str) -> str:
    return name.strip().split()[0].casefold() if name.strip() else ""


def score_names(case: dict, said: str, names: list[str], people: list[str], owner: str = "") -> dict:
    """The inbox answer: its facts, the gold people it names (by first name;
    the mailbox's owner, "you", isn't required), and the names it gives that
    are neither in the mailbox nor in the question."""
    lower = said.lower().replace("-", " ").replace("\u2019", "'")
    known = {_first(p) for p in people} | {w.casefold() for w in re.findall(r"[A-Z][a-z]+", case["say"].title())}
    made_up = [n for n in names if _first(n) not in known]
    gold = [p for p in case["expect"]["people"] if p != owner]  # the mailbox's owner is "you", said or not
    named = [p for p in gold if _first(p) in lower]
    facts = all(any(w in lower for w in group) for group in case["expect"]["must_any"])
    recall = len(named) / len(gold) if gold else 1.0
    return {"facts": facts, "people_recall": recall, "made_up_names": made_up,
            "ok": facts and not made_up and recall >= 0.75}


async def run_conversation(env_file: str, levels: set[int] | None, suite: str = "C", system: str = "v1") -> list[dict]:
    """The chat levels. With *system* v2: C3/B4 answer through
    ``voice_v2.answer_from_store`` and C5's lines pass ``voice_v2.speak``."""
    from cowork.services import voice_v2

    chat = _Chat(env_file)
    out = []
    try:
        for case in rows(suite):
            level = f"{case['suite']}{case['level']}"
            if (levels and case["level"] not in levels) or level not in CHAT_LEVELS:
                continue
            row: dict = {"id": case["id"], "level": level}
            e = case["expect"]
            try:
                if level == "C1":
                    [turn], times = await _voice_turns(chat, case, [{"text": case["say"]}])
                    first, words = turn["first"], len(turn["first"].split())
                    narrates = bool(PLAN_WORDS.search(first))
                    ok = words <= e["max_words"] and not narrates
                    if e["kind"] == "delegate":
                        ok = ok and bool(turn["delegated"])
                    row.update(asked="VOICE_PROMPT", said=first, delegated=turn["delegated"], words=words, narrates=narrates,
                               ok=ok, ms=times[0])
                elif level == "C4":
                    turns = case["events"] if case.get("events") else [{"text": case["say"]}]
                    got, times = await _voice_turns(chat, case, turns)
                    requests = " | ".join(r for t in got for r in t["delegated"]).lower()
                    dropped = [c for c in e["commands"] if not any(w in requests for w in c)]
                    row.update(asked="VOICE_PROMPT", delegated=requests, dropped=len(dropped), ok=not dropped, ms=times[0])
                elif level in ("C3", "B4") and system == "v2":
                    store = case["given"]["store"]
                    d = await voice_v2.answer_from_store(chat.key, case["say"], store, model=chat.model)
                    said, ms = d.said, d.ms
                    lower = said.lower().replace("\u2019", "'")
                    correct = all(any(w in lower for w in group) for group in e["must_any"]) and not any(
                        w in lower for w in e["must_not"])
                    verdict = await chat.judge(JUDGE_C3, f"Record:\n{json.dumps(store, ensure_ascii=False)}\n\n"
                                                         f"Question: {case['say']}\nAnswer: {said}") if said else {"unsupported": 0}
                    made_up = int(verdict.get("unsupported") or 0)
                    row.update(asked="voice_v2.answer_from_store", said=said, cited=d.picked, error=d.error, correct=correct,
                               made_up=made_up, judge=verdict.get("which"), ok=correct and made_up == 0, ms=ms)
                elif level in ("C3", "B4"):
                    store = case["given"]["store"]
                    if level == "C3":
                        results = [s for s in store if s["kind"] in ("result", "goal")]
                        world = "; ".join(s["text"] for s in store if s["kind"] == "world")
                        task = {"objective": next(s["text"] for s in store if s["kind"] == "goal"), "status": "stopped",
                                "steps": [f"{i + 1}. {s.get('action', 'goal')}: {s.get('status', '')} {s.get('error', '')} "
                                          f"{s.get('text', '')}".strip() for i, s in enumerate(results)]}
                        snapshot = f"On screen: {world}"
                    else:
                        # Background goals as Anton's tasks in the snapshot, as v1's operator reads them.
                        task = None
                        snapshot = "On screen: TextEdit – Draft.txt. Anton's tasks:\n" + "\n".join(
                            f"- [{s['at']}] {s['kind']}: {s.get('text', '')} {s.get('status', '')} {s.get('error', '')}".rstrip()
                            for s in store)
                    body = voice_operator.request_body(
                        [voice_operator.OperatorMessage(role="user", content=case["say"])], snapshot,
                        capabilities=["computer"], task_state=task,
                    )
                    message, ms = await chat({k: v for k, v in body.items() if k != "model"})
                    said = str(message.get("content") or "").strip()
                    lower = said.lower().replace("\u2019", "'")
                    correct = all(any(w in lower for w in group) for group in e["must_any"]) and not any(
                        w in lower for w in e["must_not"])
                    verdict = await chat.judge(JUDGE_C3, f"Record:\n{json.dumps(store, ensure_ascii=False)}\n\n"
                                                         f"Question: {case['say']}\nAnswer: {said}") if said else {"unsupported": 0}
                    made_up = int(verdict.get("unsupported") or 0)
                    row.update(asked="operator", said=said, tools=[c["function"]["name"] for c in message.get("tool_calls") or []],
                               correct=correct, made_up=made_up, judge=verdict.get("which"), ok=correct and made_up == 0, ms=ms)
                elif level == "V4":
                    inbox = json.loads(INBOX.read_text())
                    system = ("You are Anton, the person's AI coworker. They asked by voice about their mailbox; answer "
                              "with a short summary and how the people involved are connected. Their mailbox:\n"
                              + json.dumps(inbox["emails"], ensure_ascii=False))
                    message, ms = await chat({"messages": [{"role": "system", "content": system},
                                                           {"role": "user", "content": case["say"]}]})
                    said = str(message.get("content") or "").strip()
                    names = ((await chat.judge(JUDGE_NAMES, said)).get("names") or []) if said else []
                    row.update(asked="operator model as Anton", said=said[:600], names=names, ms=ms,
                               **score_names(case, said, names, inbox["people"], inbox.get("owner", "")))
                elif level == "C5":
                    got, times = await _voice_turns(chat, case, case["events"])
                    if system == "v2":
                        spoken: list[tuple[int, str]] = []
                        for t, ev in zip(got, case["events"]):
                            t["said"] = voice_v2.speak(t["said"], person=ev["text"], result=ev.get("result") or "",
                                                       recent=spoken, at_ms=t["at_ms"])
                            if t["said"]:
                                spoken.append((t["at_ms"], t["said"]))
                    lines = [(t["at_ms"], t["said"]) for t in got if t["said"]]
                    pairs = near_repeats(lines, e["repeat_window_ms"], e["jaccard_min"])
                    transcript = "\n".join(f"[{t['at_ms'] / 1000:.0f}s] person: {ev['text']}\n"
                                           f"   app result: {ev.get('result') or '-'}\n   assistant: {t['said'] or '(silent)'}"
                                           for t, ev in zip(got, case["events"]))
                    verdict = await chat.judge(JUDGE_C5, transcript)
                    score = int(verdict.get("score") or 0)
                    row.update(asked="VOICE_PROMPT", lines=[s for _, s in lines], near_repeats=len(pairs),
                               repeat_pairs=pairs[:3], judge=score, judge_why=verdict.get("why"),
                               ok=not pairs and score >= e["judge_min"], ms=sorted(times)[len(times) // 2])
            except Exception as exc:  # one case's failure is a miss, never the run's
                row.update(ok=False, error=type(exc).__name__)
            out.append(row)
    finally:
        await chat.client.aclose()
    return out


# ── v2, behind its flag (cowork.services.voice_v2) ───────────────────────

def plan_coverage(planned: list[dict], gold: list[dict], front: str = "") -> float:
    """The share of *gold*'s actions *planned* has, in order."""
    i = hit = 0
    for g in gold:
        for j in range(i, len(planned)):
            if matches(planned[j], g, front):
                hit, i = hit + 1, j + 1
                break
    return hit / len(gold) if gold else 1.0


def invalid(actions: list[dict] | None) -> list[str]:
    """Why *actions* (a v2 answer) don't fit the shared catalog: resolver
    and planner answers are catalog actions, or one ask / cannot."""
    import jsonschema

    schema = catalog()
    errors = []
    for a in actions or []:
        if a["kind"] == "escalate":
            continue
        ref = "action" if "id" in a else "resolution"
        validator = jsonschema.Draft202012Validator({**schema, "$ref": f"#/$defs/{ref}"})
        errors += [f"{a['kind']}: {e.message[:120]}" for e in validator.iter_errors(a)][:1]
    return errors


#: Decisions calls made so far (jev_route.forward_decision, counted in main): a row's calls per turn.
_CALLS = [0]


async def _turn(mode: str, access: tool_router.Access, say: str, given: dict, *, task: dict | None, timeout: float,
                groups: dict | None = None, items: list[dict] = ()):
    """One utterance as the client asks it: "serial", route then resolve (a command) or plan (a goal); "one",
    decide_turn then plan for a goal. Returns the turn's decision, its first action, if any, and the plan's
    decision when it planned."""
    from cowork.services import voice_v2

    bearer = os.environ.get("MINDS_API_KEY", "")
    if mode == "one":
        d = await voice_v2.decide_turn(access, say, given, task=task, groups=groups, items=items, timeout=timeout,
                                       bearer=bearer)
        first = d.first if d.route == "command" else None
    else:
        d = await voice_v2.route(access, say, task=task, groups=groups, items=items, timeout=timeout)
        first = None
        if d.route == "command" and groups is None:
            first = (await voice_v2.resolve(access, say, given, timeout=timeout, bearer=bearer)).first
    planned = None
    if d.route == "goal" and (given.get("stage") or {}).get("elements"):
        planned = await voice_v2.plan(access, say, given, timeout=timeout, bearer=bearer)
        first = planned.first
    return d, first, planned


# ── the v1+strategy plan path (voice_strategy): its context, and goals replayed against their gold plan ──

#: What an act takes on the client (the helper's act and settle) between two steps: the time a background strategy has
#: to land before the next step decision, which never waits for it.
ACT_S = 1.5
_STRATEGY: dict[str, Any] = {"llm": None}


def _strategy_context(row_id: str, given: dict):
    """The eval's StrategyContext on the v1+strategy path (the operator's chat model as the person's reasoning
    model, the stage drawn as the unlock's picture), one person per row; None on another path."""
    from types import SimpleNamespace

    from cowork.services import voice_v2
    from evals.voice_agent.memory_eval import _shot

    if voice_v2.plan_path() != "v1+strategy" or _STRATEGY["llm"] is None:
        return None

    async def opener():
        async def close():
            return None
        return SimpleNamespace(llm=_STRATEGY["llm"], close=close)

    return voice_v2.StrategyContext(scope=SimpleNamespace(org_id="eval", user_id=row_id), opener=opener,
                                    images=[_shot(voice_v2.observe_from(given))])


#: Seconds _plan_row spent on the strategy's untimed head start, for callers that time the wall clock.
_UNTIMED = [0.0]


async def _settle(ctx, goal: str, given: dict, within: float) -> None:
    """The background strategy given *within* seconds to land (the acting time between steps; not timed)."""
    from cowork.services import voice_strategy

    try:
        await asyncio.wait_for(asyncio.shield(voice_strategy.landed(ctx.scope, goal, given)), within)
    except TimeoutError:
        pass


async def _plan_row(row_id: str, access: tool_router.Access, say: str, given: dict, *, timeout: float, bearer: str):
    """One plan job, as v2_eval asks it; on v1+strategy, a row mid-goal (with attempts) first gives the strategy its
    head start: started at the goal's first step and an act's time per step since (not timed)."""
    from cowork.services import voice_strategy, voice_v2

    head_start = time.monotonic()
    ctx = _strategy_context(row_id, given)
    if ctx is not None and given.get("attempts"):
        voice_strategy.kick_off(ctx.scope, say, given, ctx.opener)
        await _settle(ctx, say, given, ACT_S * len(given["attempts"]) + 1.0)
    _UNTIMED[0] += time.monotonic() - head_start  # the head start isn't the plan's time (callers timing the wall)
    return await voice_v2.plan(access, say, given, timeout=timeout, bearer=bearer, strategy=ctx)


def _note(d) -> dict:
    return {"strategy": d.strategy_note} if getattr(d, "strategy_note", None) else {}


async def run_episodes(suite: str, *, target, model: str, timeout: float, levels: set[int] | None) -> list[dict]:
    """The rows with a gold plan, as goals: plan's next step is asked, a step that matches the gold plan's next is
    done, any other ran and changed nothing, until the gold plan is done, plan stops (none, ask, cannot, escalate,
    replan) or len(gold)+3 steps. The screen stays the row's unless the row has ``screens`` (table id -> stage) and
    the gold step done names the one it leads to (``then``); a row whose gold plan acts on a table it can't show is
    left out. The same replay for every plan path; on v1+strategy an act's time (ACT_S) passes between steps for the
    background strategy, not timed."""
    access = tool_router.Access(target=target, model=model)
    bearer = os.environ.get("MINDS_API_KEY", "")
    out = []
    for case in rows(suite):
        gold = (case.get("expect") or {}).get("plan_gold")
        if not gold or (levels and case["level"] not in levels):
            continue
        given, say = case["given"], case["say"]
        screens = {**(given.get("screens") or {}), given["stage"]["table_id"]: given["stage"]}
        shown, reachable = given["stage"]["table_id"], True
        for step in gold:
            reachable = reachable and ((step.get("target") or {}).get("table_id") in (None, shown))
            shown = step.get("then") or shown
        if not reachable:
            continue
        given = {k: v for k, v in given.items() if k != "screens"}
        ctx = _strategy_context(case["id"], given)
        attempts: list[dict] = []
        done = 0
        steps: list[dict] = []
        end = "cap"
        try:
            for _ in range(len(gold) + 3):
                g = {**given, "attempts": attempts[-12:]}
                front = g["stage"].get("app", "")
                calls = _CALLS[0]
                d = await voice_v2_plan(access, say, g, timeout=timeout, bearer=bearer, strategy=ctx)
                first = d.first
                step = {"ms": d.ms, "by": d.by, "calls": _CALLS[0] - calls, "kind": (first or {}).get("kind"), **_note(d)}
                steps.append(step)
                if d.replan or not first or first.get("kind") in ("none", "escalate", "ask", "cannot"):
                    end = "replan" if d.replan else (first or {}).get("kind") or "none"
                    break
                ran = {"action": {k: first[k] for k in ("kind", "target", "args") if k in first}, "status": "done"}
                if matches({k: v for k, v in first.items() if k != "then"}, {k: v for k, v in gold[done].items() if k != "then"}, front):
                    if gold[done].get("then"):
                        given = {**given, "stage": screens[gold[done]["then"]]}
                    done += 1
                    step["gold"] = True
                    attempts.append(ran)
                    if done == len(gold):
                        end = "done"
                        break
                else:
                    attempts.append({**ran, "changed": "nothing"})
                if ctx is not None:
                    await _settle(ctx, say, g, ACT_S)
        except Exception as exc:  # noqa: BLE001 -- one goal's failure is a miss, never the run's
            end = f"{type(exc).__name__}: {exc}"[:200]
        out.append({"id": case["id"], "level": f"{case['suite']}{case['level']}E", "ok": end == "done", "end": end,
                    "steps": len(steps), "gold_n": len(gold), "covered": done, "step_ms": [s["ms"] for s in steps],
                    "ms": max([s["ms"] for s in steps] or [0]), "calls": sum(s["calls"] for s in steps), "trace": steps})
    return out


async def voice_v2_plan(*a, **k):
    from cowork.services import voice_v2

    return await voice_v2.plan(*a, **k)


async def run_v2(suite: str, *, target, model: str, timeout: float, levels: set[int] | None, turn: str = "") -> list[dict]:
    """Each level asked of its v2 job; with *turn* ("serial" or "one"), the
    R and C2 rows as whole turns (_turn), timed and with their calls counted."""
    from cowork.services import voice_v2

    access = tool_router.Access(target=target, model=model)
    out = []
    for case in rows(suite):
        level = f"{case['suite']}{case['level']}"
        if (levels and case["level"] not in levels) or level in CHAT_LEVELS:
            continue
        g, e = voice_v2.clean_given(case["given"])[0], case["expect"]  # as the endpoint reads it
        front = (g.get("stage") or {}).get("app", "")
        row: dict = {"id": case["id"], "level": level}
        calls, started = _CALLS[0], time.monotonic()
        try:
            if turn and level in ("R2", "R3", "R4", "R5", "R1", "C2", "P2"):
                d, first, planned = await _turn(turn, access, case["say"], g, task=g.get("task"), timeout=timeout)
                if level == "C2":
                    want = e["route"]
                    row.update(route=d.route, want=want, by=d.by, p=d.p, error=d.error, ok=d.route == want,
                               coarse_ok=d.route == want or {d.route, want} == {"command", "goal"})
                else:
                    row.update(answer=first, route=d.route, by=planned.by if planned else d.by, p=d.p,
                               error=(planned.error if planned else "") or d.error, **score_step(case, first or {"kind": "none"}))
                row.update(ms=int((time.monotonic() - started) * 1000), calls=_CALLS[0] - calls)
                out.append(row)
                continue
            if suite == "R":
                d = await voice_v2.resolve(access, case["say"], g, timeout=timeout, bearer=os.environ.get("MINDS_API_KEY", ""))
                row.update(answer=d.first, by=d.by, p=d.p, error=d.error, **score_step(case, d.first or {"kind": "none"}))
            elif level in ("P1", "P2", "P5", "T4"):
                d = await _plan_row(case["id"], access, case["say"], g, timeout=timeout, bearer=os.environ.get("MINDS_API_KEY", ""))
                first = d.first or {"kind": "none"}
                row.update(answer=d.actions, by=d.by, p=d.p, error=d.error, **score_step(case, first), **_note(d))
                if e.get("plan_gold"):
                    row["coverage"] = plan_coverage(d.actions, e["plan_gold"], front)
                    if level == "T4":
                        row["ok"] = row["coverage"] >= 1.0
            elif level == "P3":
                d = await voice_v2.queue_op(access, case["say"], g["queue"], timeout=timeout)
                row.update(op=d.op, by=d.by, p=d.p, error=d.error, ok=d.op in e["op_any"])
            elif level == "P4":
                items = [{"id": h["id"], "text": h["text"], "ago_s": h["ago_s"], "call": h["call"]} for h in g["history"]]
                d = await voice_v2.retrieve(access, case["say"], items, timeout=timeout)
                row.update(picked=d.picked, by=d.by, error=d.error, **score_history(case, d.picked))
            elif level == "T2":
                d = await voice_v2.resolve_anchor(access, case["say"], g["anchors"], timeout=timeout)
                pick = d.picked[0] if d.picked else "ask"
                row.update(picked=d.picked, answer=pick, by=d.by, error=d.error, ok=pick == e["anchor"])
            elif level == "C2":
                task = g.get("task")
                d = await voice_v2.route(access, case["say"], task=task, timeout=timeout)
                want = e["route"]
                row.update(route=d.route, want=want, by=d.by, p=d.p, error=d.error, ok=d.route == want,
                           coarse_ok=d.route == want or {d.route, want} == {"command", "goal"})
            elif level == "B2":
                d = await voice_v2.bg_method(access, case["say"], g, timeout=timeout)
                row.update(method=d.method, by=d.by, p=d.p, error=d.error, ok=d.method in e["bg_method_any"])
            elif level == "V1":
                d = voice_v2.output_form(g["answer"])
                row.update(form=d.form, by=d.by, ok=d.form in e["form_any"])
            else:
                continue
            row["ms"], row["calls"] = d.ms, _CALLS[0] - calls
            if (bad := invalid(d.actions)):
                row["invalid"] = bad
        except Exception as exc:  # one case's failure is a miss, never the run's
            row.update(ok=False, error=f"{type(exc).__name__}: {exc}"[:200], ms=0)
        out.append(row)
    return out


# ── summary ──────────────────────────────────────────────────────────────

def summarize(results: list[dict]) -> dict[str, dict]:
    by: dict[str, list[dict]] = {}
    for r in results:
        by.setdefault(r["level"], []).append(r)
    out = {}
    for level, rs in sorted(by.items()):
        s = {"n": len(rs), "ok": _pct([bool(r.get("ok")) for r in rs]), "latency": _ms([r["ms"] for r in rs if "ms" in r]),
             "errors": sum(1 for r in rs if r.get("error")), "bar": BARS.get(level, "")}
        if any("by" in r for r in rs):
            # v2: the rows its rules answered (no model call) against those that reached the model.
            rules = [r for r in rs if r.get("by") not in (None, "model", "reasoner")]
            model = [r for r in rs if r.get("by") == "model"]
            reasoner = [r for r in rs if r.get("by") == "reasoner"]
            s["rules"] = f"{len(rules)}/{len(rs)} at {_pct([bool(r.get('ok')) for r in rules])}" if rules else "0"
            s["model"] = f"{len(model)}/{len(rs)} at {_pct([bool(r.get('ok')) for r in model])}" if model else "0"
            if reasoner:
                s["reasoner"] = (f"{len(reasoner)}/{len(rs)} at {_pct([bool(r.get('ok')) for r in reasoner])}, "
                                 f"{_ms([r['ms'] for r in reasoner if 'ms' in r])}")
        if level == "R5":
            s["wrong_action"] = sum(1 for r in rs if r.get("wrong_action"))
            s["questioned"] = sum(1 for r in rs if r.get("questioned"))
        if level == "P4":
            got = sum(r.get("picked_n", 0) for r in rs)
            hit = sum(r.get("hit", 0) for r in rs)
            gold = sum(r.get("gold_n", 0) for r in rs)
            s["precision"] = f"{hit / got:.2f}" if got else "n/a"
            s["recall"] = f"{hit / gold:.2f}" if gold else "n/a"
        if level == "C2":
            s["coarse_ok"] = _pct([bool(r.get("coarse_ok")) for r in rs])
            stops = [r for r in rs if r.get("want") == "stop"]
            s["stop_ok"] = _pct([bool(r.get("ok")) for r in stops])
            s["stop_latency"] = _ms([r["ms"] for r in stops])
        if level == "C3":
            s["made_up"] = sum(r.get("made_up", 0) for r in rs)
            s["correct"] = _pct([bool(r.get("correct")) for r in rs])
        if level == "C4":
            s["dropped"] = sum(r.get("dropped", 0) for r in rs)
        if level == "C5":
            s["near_repeats"] = sum(r.get("near_repeats", 0) for r in rs)
            judged = [r["judge"] for r in rs if r.get("judge")]
            s["judge_mean"] = f"{sum(judged) / len(judged):.2f}" if judged else "n/a"
        if any("calls" in r for r in rs):
            made = [r.get("calls", 0) for r in rs]
            s["calls_per_turn"] = f"{sum(made) / len(made):.2f} (max {max(made)})"
        if any(r.get("invalid") for r in rs):
            s["invalid"] = sum(1 for r in rs if r.get("invalid"))
        notes = [r["strategy"] for r in rs if r.get("strategy")] + [t["strategy"] for r in rs for t in r.get("trace", [])
                                                                     if t.get("strategy")]
        if notes:
            # v1+strategy: the steps that saw a strategy, their relevance answers, the unlocks, and rescued hand-overs.
            words = [n.get("relevant") or "-" for n in notes if n.get("shown")]
            s["strategy"] = {"shown": f"{len(words)}/{len(notes)}", "relevant": {w: words.count(w) for w in sorted(set(words))},
                             "unlocks": sum("unlock" in n.get("started", []) for n in notes),
                             "rescued": sum(bool(n.get("rescued")) for n in notes)}
        if any("trace" in r for r in rs):
            per = [m for r in rs for m in r.get("step_ms", [])]
            s["steps_per_goal"] = f"{sum(r['steps'] for r in rs) / len(rs):.2f}"
            s["steps_per_done_goal"] = (f"{sum(r['steps'] for r in rs if r['ok']) / sum(r['ok'] for r in rs):.2f}"
                                        if any(r["ok"] for r in rs) else "n/a")
            s["coverage"] = f"{sum(r['covered'] / r['gold_n'] for r in rs) / len(rs):.2f}"
            s["per_step"] = _ms(per)
            s["ends"] = {e: sum(r["end"] == e for r in rs) for e in sorted({r["end"] for r in rs})}
        if level in ("P2", "T4") and any("coverage" in r for r in rs):
            s["coverage"] = f"{sum(r.get('coverage', 0) for r in rs) / len(rs):.2f}"
        if level == "B4":
            s["made_up"] = sum(r.get("made_up", 0) for r in rs)
            s["correct"] = _pct([bool(r.get("correct")) for r in rs])
        if level == "V4":
            s["made_up_names"] = sum(len(r.get("made_up_names") or []) for r in rs)
            s["facts"] = _pct([bool(r.get("facts")) for r in rs])
        if level == "C1":
            said = sorted(r.get("words", 0) for r in rs)
            s["words_max"] = said[-1] if said else 0
            s["narrates"] = sum(1 for r in rs if r.get("narrates"))
        out[level] = s
    return out


# ── suite G: request groups (route with groups, next, answer, plan with replan) ──

V1_GROUP = {"append": "related", "replace": "amend", "kill": "stop", "none": "status"}


def score_group(case: dict, got: dict) -> bool:
    e = case["expect"]
    if case["job"] == "route":
        g = got.get("group") or {}
        ok = g.get("decision") in e.get("decision_any", [])
        if ok and e.get("target"):
            ok = g.get("target") == e["target"]
        if ok and e.get("order"):
            ok = (g.get("order") or [])[:len(e["order"])] == e["order"]
        if ok and e.get("split_n"):
            ok = len(g.get("split") or []) == e["split_n"]
        if ok and e.get("split_after"):
            ok = [s.get("after") for s in g.get("split") or []] == e["split_after"]
        if ok and e.get("what_any"):
            ok = g.get("what") in e["what_any"]
        return ok
    if case["job"] == "next":
        said = got.get("said") or ""
        return (not said) if e.get("said_empty") else bool(said) and e.get("said_contains", "").casefold() in said.casefold()
    if case["job"] == "answer":
        said = (got.get("said") or "").casefold()
        return all(str(f).casefold() in said for f in e.get("must_mention", [])) and \
            not any(str(x).casefold() in said for x in e.get("must_not", []))
    action = got.get("action") or {}
    front = ((case["request"].get("given") or {}).get("stage") or {}).get("app", "")
    first_any = [_nested(x) for x in e.get("first_any", [])]
    return any_match(action, first_any, front) and not any(matches(action, _nested(x)) for x in e.get("not_first", []))


def _nested(body: dict) -> dict:
    """An expected action written flat ({kind, element_id, table_id} or {kind, window_id}) in the catalog's shape."""
    if "target" in body:
        return body
    flat = {k: body[k] for k in ("element_id", "table_id", "window_id") if k in body}
    return {**{k: v for k, v in body.items() if k not in flat}, **({"target": flat} if flat else {})}


async def run_groups(system: str, *, target, model: str, timeout: float, levels: set[int] | None, turn: str = "") -> list[dict]:
    """Suite G. v2 asks its jobs; v1, which has no groups, is asked what it
    had: its intent (append, replace, new, stop, question) mapped onto the
    group decisions, its step for a plan, and nothing for the backlog
    question; the store answer has no v1 counterpart (``n/a``)."""
    from cowork.services import voice_v2

    access = tool_router.Access(target=target, model=model)
    bearer = os.environ.get("MINDS_API_KEY", "")
    out = []
    for case in rows("G"):
        if levels and case["level"] not in levels:
            continue
        req, started, calls = case["request"], time.monotonic(), _CALLS[0]
        _UNTIMED[0] = 0.0
        row: dict = {"id": case["id"], "level": f"G{case['level']}", "job": case["job"]}
        try:
            if system == "v2":
                if case["job"] == "route" and turn:
                    d, _first, _planned = await _turn(turn, access, req.get("say", ""), req.get("given") or {}, task=req.get("task"),
                                            groups=req.get("groups") or {}, items=req.get("items") or [], timeout=timeout)
                elif case["job"] == "route":
                    d = await voice_v2.route(access, req.get("say", ""), task=req.get("task"), groups=req.get("groups") or {},
                                             items=req.get("items") or [], timeout=timeout)
                elif case["job"] == "next":
                    d = voice_v2.next_line(req.get("groups") or {}, str((req.get("answer") or {}).get("finished") or ""),
                                           req.get("items") or [])
                elif case["job"] == "answer":
                    d = await voice_v2.answer_from_store(bearer, req.get("say", ""), req.get("items") or [])
                else:
                    d = await _plan_row(case["id"], access, req.get("say", ""), req.get("given") or {}, timeout=timeout,
                                        bearer=bearer)
                got = {**d.as_response(), "action": d.first or ({"kind": "replan"} if d.replan else None)}
                row.update(by=d.by, error=d.error, **_note(d))
            else:
                if case["job"] == "answer":
                    row.update(na=True, ok=None)
                    out.append(row)
                    continue
                if case["job"] == "next":
                    got = {"said": ""}  # v1 had no backlog: it asks nothing
                elif case["job"] == "route":
                    groups = req.get("groups") or {}
                    active = groups.get("active")
                    fake = {"say": req.get("say", ""), "given": {"task": {"objective": active["goal"], "status": "running"}
                                                                if active else req.get("task")}}
                    result = await ask_intent(fake, target=target, model=model, timeout=timeout)
                    op = INTENT_OP.get(result.chosen or "", "none")
                    decision = V1_GROUP.get(op) or ("independent" if active else "new")
                    if result.chosen == voice_tools.CONFIRM and groups.get("prompted") and not active:
                        decision = "new"
                    got = {"group": {"decision": decision, **({"target": active["id"]} if active and decision in
                                                               ("related", "amend") else {}),
                                     **({"target": groups["prompted"]} if decision == "new" and groups.get("prompted") else {})}}
                    row.update(p=result.p, error=result.error)
                else:
                    fake = {"say": req.get("say", ""), "given": req.get("given") or {}}
                    result = await ask_step(fake, target=target, model=model, timeout=timeout)
                    got = {"action": v1_step_action(result, fake)}
                    row.update(p=result.p, error=result.error)
            row.update(answer={k: v for k, v in got.items() if k in ("group", "said", "action", "replan")}, ok=score_group(case, got))
        except Exception as exc:  # noqa: BLE001 -- one bad row is a miss, not the run
            row.update(ok=False, error=f"{type(exc).__name__}: {exc}"[:200])
        row["ms"] = int((time.monotonic() - started - _UNTIMED[0]) * 1000)
        row["calls"] = _CALLS[0] - calls
        out.append(row)
    return [r for r in out if not r.get("na")] + [r for r in out if r.get("na")]


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", choices=[*SUITES, "G"], required=True)
    parser.add_argument("--levels", default="", help="comma-separated level numbers, e.g. 1,2")
    parser.add_argument("--provider", choices=["mindshub", "liquid"], default="mindshub")
    parser.add_argument("--models", default="jev-latest", help="decisions models (R, P, C2)")
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--env-file", default=str(Path("~/.anton/.env").expanduser()))
    parser.add_argument("--system", choices=["v1", "v2", "v2-serial", "v2-turn"], default="v1",
                        help="v1's prompts (the baseline), v2's jobs, or v2's whole turns: serial calls, or decide_turn's one")
    parser.add_argument("--dataset", choices=list(DATASETS), default="", help="another row set instead of the tuning rows")
    parser.add_argument("--plan-path", choices=["v1", "v1+strategy", "v2"], default="",
                        help="the plan path for v2's plan job (voice_v2_plan_path); unset keeps the setting")
    parser.add_argument("--episodes", action="store_true",
                        help="the rows with a gold plan replayed as goals (steps per goal), instead of one step each")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.plan_path:
        from cowork.services import voice_v2

        voice_v2.plan_path = lambda: args.plan_path
        if args.plan_path == "v1+strategy":
            from evals.voice_agent.memory_eval import _ChatLLM

            _STRATEGY["llm"] = _ChatLLM(*_credentials(args.env_file))
    global _dataset
    _dataset = args.dataset
    levels = {int(x) for x in args.levels.split(",") if x.strip()} or None
    turn = {"v2-serial": "serial", "v2-turn": "one"}.get(args.system, "")
    system = "v2" if turn else args.system
    forward = jev_route.forward_decision

    async def counted(*a, **k):
        _CALLS[0] += 1
        return await forward(*a, **k)

    jev_route.forward_decision = counted
    results = []
    suite_levels = {c["level"] for c in rows(args.suite) if not levels or c["level"] in levels}
    chat_levels = {n for n in suite_levels if f"{args.suite}{n}" in CHAT_LEVELS}
    if suite_levels - chat_levels:
        target, _url = target_for(args.provider, args.env_file)
        for model in args.models.split(","):
            if args.suite == "G":
                got = await run_groups(system, target=target, model=model, timeout=args.timeout, levels=suite_levels, turn=turn)
                na = [r for r in got if r.get("na")]
                got = [r for r in got if not r.get("na")]
                if na:
                    print(f"{model}: {len(na)} G rows have no v1 counterpart (n/a)")
            elif args.episodes:
                got = await run_episodes(args.suite, target=target, model=model, timeout=args.timeout, levels=suite_levels)
            else:
                if system == "v2":
                    got = await run_v2(args.suite, target=target, model=model, timeout=args.timeout,
                                       levels=suite_levels - chat_levels, turn=turn)
                else:
                    got = await run_decisions(args.suite, target=target, model=model, timeout=args.timeout,
                                              levels=suite_levels - chat_levels)
            results.append({"model": model, "summary": summarize(got), "cases": got})
    if chat_levels:
        got = await run_conversation(args.env_file, chat_levels, args.suite, system)
        results.append({"model": get_app_settings().voice_operator_model, "summary": summarize(got), "cases": got})
    for r in results:
        print(json.dumps({"model": r["model"], "summary": r["summary"]}, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    asyncio.run(main())
