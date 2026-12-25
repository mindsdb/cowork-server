"""Voice computer control as a loop (step-loop.1, behind ``COWORK_VOICE_LOOP``): every request is a goal, and each
turn returns the ONE next exact step from the full state.

The client (the loop driver) sends the person's words verbatim (``goal``), what they said during the run
(``corrections``), the current state (front app, window, a pruned accessibility tree with element ids, roles,
labels, values, frames, focus, dialogs and scroll areas, and the screen size) and every step taken so far with its
result. The person's decisions model picks the next step; when it sees no progress (the same failed step twice, the
state unchanged after two steps, no usable pick, or done claimed over an unverified step) the same call asks the
person's planning model with the same inputs: one call from the client's side, and the answer says which model
answered. Both come from the person's providers; none is named here.

Each step is exact: its target is one element of the state, filled here from the id the model picked (role, label,
frame, dialog), never a description. Words to type come only from the step's ``text``, written by the model, never
from the goal. A send, a delete or Return in a terminal comes back as ``ask`` with the exact words and the step to
run on yes. The contract is ``evals/voice_agent/datasets/v2/fixtures/step_loop.json``, shared with the desktop
client.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from cowork.services import tool_router
# A control whose press sends, deletes or pays is asked first: computer-api.1's guard words, one list for both contracts.
from cowork.services import voice_computer
from cowork.services.voice_computer import _DELETES, _SENDS, said_yes

logger = logging.getLogger(__name__)

CONTRACT = "step-loop.1"
MAX_GOAL = 2_000
MAX_CORRECTIONS = 10
MAX_ELEMENTS = 300
MAX_HISTORY = 30
MAX_LABEL = 120
MAX_TEXT = 2_000
#: The decisions call, then the planning model's, each at most this long (the client waits for both).
DECIDE_TIMEOUT_S = 6.0
PLAN_TIMEOUT_S = 12.0
MAX_TOKENS = 700

ACTIONS = ("click", "double_click", "right_click", "type", "replace", "key", "scroll", "drag", "open_app",
           "go_to_window", "browse", "wait", "ask", "done", "fail")
#: Steps that act on one element of the state.
_TARGETED = frozenset({"click", "double_click", "right_click", "type", "replace", "drag"})
#: Typed text that starts as an instruction does ("type Minds into the search"): the goal's words, not the field's.
_INSTRUCTION = re.compile(r"(?i)^(?:type|write|enter|put|search for|look for|replace|escribe|busca)\s")

SYSTEM = """You drive a person's computer one exact step at a time, toward their goal.

Each turn you get:
- goal: the person's words, and any corrections they said since (the latest correction wins).
- state: the front app and window, the screen size, and the window's accessibility elements. Each element has an
  id, a role (AXButton, AXTextField, AXRow, AXStaticText, AXScrollArea...), a label, a value, a frame [x, y, w, h]
  in screen points, whether it is focused and enabled, the dialog it is in, and for a scroll area the range of
  rows it shows. Elements inside an open dialog are in front of the rest: act there first.
- history: every step taken so far, with its result: ok, verified (the expected change was seen), changed (the
  state changed), and what was seen.

Reply with ONE next step by calling one tool. Rules:
- Be exact. Name the element by its id from this state, never by a description. Pick the element whose role fits
  the act: a text field to type in, a row or button to press, the scroll area to scroll. Read labels and values to
  be sure it is the one the goal means (a sidebar row, not a window title or a browser tab of the same words).
- Text to type is only the words that belong in the field, written by you ("Minds"), never the goal's
  instruction ("type Minds into the search").
- replace selects everything in the field and types the text. Use it to change a value that is already there.
- scroll always names the scroll area (scroll_area_id) that holds what should move: a sidebar list is its own
  scroll area, apart from the main pane.
- expect says the observable change that proves the step worked ("the Search field holds 'Minds'", "the
  #acme-daily channel header shows"). Keep say to 8 words or fewer, or leave it out.
- Look at the history before choosing: never repeat a step that failed or changed nothing; try a different element
  or way (a keyboard shortcut, the menu, a search field).
- done only when the state shows the goal met (the channel open, the text in the field, the window in front). Not
  because a step ran.
- ask when the goal is ambiguous (two elements fit and the words don't tell them apart), and name the choices.
- fail when the goal can't be done here, with why.
- Never press send, post, delete or pay, and never press Return in a terminal, without the person's yes: propose
  that step and it is asked first.
- """ + voice_computer.TAB_RULE

_TARGET_ID = {"type": "string", "description": "The element's id, exactly as the state lists it."}
_EXPECT = {"type": "string", "description": "The observable change that proves the step worked."}
_SAY = {"type": "string", "description": "Optional: a progress line of 8 words or fewer."}
_WHY = {"type": "string", "description": "Why this step, in a few words."}


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    props = {**properties, "expect": _EXPECT, "say": _SAY, "why": _WHY}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": props, "required": [*required, "expect"] if name not in ("done", "fail", "ask")
        else required, "additionalProperties": False}}}


TOOLS: list[dict] = [
    _tool("click", "Press one element.", {"target_id": _TARGET_ID}, ["target_id"]),
    _tool("double_click", "Double-click one element (open a file or a row that opens that way).", {"target_id": _TARGET_ID},
          ["target_id"]),
    _tool("right_click", "Open one element's context menu.", {"target_id": _TARGET_ID}, ["target_id"]),
    _tool("type", "Type words into one text element (it is focused first).", {
        "target_id": _TARGET_ID, "text": {"type": "string", "description": "Only the words to type."}}, ["target_id", "text"]),
    _tool("replace", "Select everything in one text element and type new words.", {
        "target_id": _TARGET_ID, "text": {"type": "string", "description": "Only the new words."}}, ["target_id", "text"]),
    _tool("key", "Press keys in the front window (\"cmd+k\", \"return\", \"escape\", \"down\").", {
        "keys": {"type": "string", "description": "The keys, as \"cmd+k\" or \"return\"."}}, ["keys"]),
    _tool("scroll", "Scroll one scroll area.", {
        "scroll_area_id": {"type": "string", "description": "The scroll area's id, exactly as the state lists it."},
        "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
        "amount": {"type": "string", "enum": ["bit", "page", "top", "bottom"]}}, ["scroll_area_id", "direction", "amount"]),
    _tool("drag", "Drag one element onto another.", {"target_id": _TARGET_ID, "to_id": _TARGET_ID}, ["target_id", "to_id"]),
    _tool("open_app", "Open or bring up an app by its name.", {"app": {"type": "string", "description": "The app's name."}},
          ["app"]),
    _tool("go_to_window", "Bring one window to the front.", {
        "app": {"type": "string", "description": "The window's app."},
        "window": {"type": "string", "description": "The window's title, as listed."}}, ["app", "window"]),
    _tool("browse", "In the browser: open an address, or go back, forward or refresh.", {
        "op": {"type": "string", "enum": ["open", "back", "forward", "refresh"]},
        "url": {"type": "string", "description": "Only with open: the address."}}, ["op"]),
    _tool("wait", "Wait for the window to finish loading.", {"ms": {"type": "integer", "description": "At most 3000."}}, []),
    _tool("ask", "Ask the person one short question (the goal is ambiguous), naming the choices.", {
        "question": {"type": "string", "description": "The question to say."}}, ["question"]),
    _tool("done", "The state shows the goal met.", {}, []),
    _tool("fail", "The goal can't be done here.", {}, []),
]


@dataclass
class Next:
    """One turn's answer: the step, which model answered (or the guard), and why the help path was taken."""

    step: dict = field(default_factory=dict)
    by: str = ""
    model: str = ""
    escalated: bool = False
    reason: str = ""
    ms: int = 0

    def as_response(self) -> dict:
        return {"contract": CONTRACT, "step": self.step, "by": self.by, "model": self.model, "escalated": self.escalated,
                "reason": self.reason, "ms": self.ms}


def _elements(state: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for e in (state.get("elements") or [])[:MAX_ELEMENTS]:
        if isinstance(e, dict) and isinstance(e.get("id"), (str, int)) and str(e["id"]):
            out[str(e["id"])] = e
    return out


def _target(e: dict) -> dict:
    frame = e.get("frame") if isinstance(e.get("frame"), list) else []
    return {"id": str(e["id"]), "role": str(e.get("role") or "")[:40], "label": str(e.get("label") or "")[:MAX_LABEL],
            "frame": [int(v) for v in frame[:4] if isinstance(v, (int, float))],
            **({"in_dialog": str(e["dialog"])} if e.get("dialog") else {})}


def state_prompt(goal: str, corrections: list[str], state: dict, history: list[dict]) -> str:
    """What both models read: the goal, the state pruned to what decides a step, and the steps so far, as JSON."""
    elements = []
    for e in list(_elements(state).values()):
        row = {"id": str(e["id"]), "role": str(e.get("role") or "")[:40], "label": str(e.get("label") or "")[:MAX_LABEL]}
        for k in ("name", "value", "frame", "dialog", "area", "scroll"):
            if e.get(k) not in (None, "", [], {}):
                row[k] = str(e[k])[:MAX_LABEL] if k == "value" else e[k]
        if e.get("focused"):
            row["focused"] = True
        if e.get("enabled") is False:
            row["enabled"] = False
        elements.append(row)
    steps = []
    for h in history[-MAX_HISTORY:]:
        if not isinstance(h, dict):
            continue
        step, result = h.get("step") or {}, h.get("result") or {}
        steps.append({"step": {k: step.get(k) for k in ("action", "target", "text", "keys", "direction", "amount",
                                                         "scroll_area_id", "app", "window", "url", "op", "question", "expect")
                               if step.get(k) not in (None, "")},
                      "result": {k: result.get(k) for k in ("ok", "verified", "changed", "changes", "error", "line", "answer")
                                 if k in result},
                      **({"by": h["by"]} if h.get("by") else {})})
    return json.dumps({
        "goal": goal[:MAX_GOAL], "corrections": [c[:300] for c in corrections[-MAX_CORRECTIONS:]],
        "state": {"front_app": state.get("front_app"), "window": state.get("window"), "url": state.get("url"),
                  "screen": state.get("screen"), "dialogs": state.get("dialogs") or [], "elements": elements},
        "history": steps,
    }, ensure_ascii=False, default=str)


def stuck(history: list[dict]) -> str:
    """Why the decisions model is no longer enough ("" while it is): the same failed step twice, or the state
    unchanged after the last two steps."""
    done = [h for h in history if isinstance(h, dict) and isinstance(h.get("step"), dict)
            and (h["step"].get("action") not in ("ask", "done", "fail"))][-2:]
    if done and done[-1].get("by") == "planning" and not _verified(done[-1]):
        return "planning_run"  # once the planning model has the run, it keeps it while its steps don't land
    if len(done) < 2:
        return ""
    keys = [(h["step"].get("action"), (h["step"].get("target") or {}).get("id"), h["step"].get("text"), h["step"].get("keys"))
            for h in done]
    failed = [not _verified(h) for h in done]
    if keys[0] == keys[1] and all(failed):
        return "same_failure"
    if all((h.get("result") or {}).get("changed") is False for h in done):
        return "no_change"
    return ""


def _verified(h: dict) -> bool:
    result = h.get("result") or {}
    return bool(result.get("ok", False)) and result.get("verified") is not False


def checked(name: str, args: dict, state: dict, goal: str) -> tuple[dict | None, str]:
    """A model's tool call as a step of the contract, its target filled from the state by id; None with why when it
    isn't one (an id not in the state, a scroll without its area, typed text that is the goal's instruction)."""
    if name not in ACTIONS:
        return None, "not_an_action"
    args = args if isinstance(args, dict) else {}
    els = _elements(state)
    step: dict[str, Any] = {"action": name}
    if name in _TARGETED:
        e = els.get(str(args.get("target_id") or ""))
        if e is None:
            return None, "unknown_target"
        if e.get("enabled") is False:
            return None, "disabled_target"
        step["target"] = _target(e)
    if name in ("type", "replace"):
        text = str(args.get("text") or "")[:MAX_TEXT]
        if not text.strip():
            return None, "no_text"
        said = " ".join(goal.split()).casefold()
        words = " ".join(text.split()).casefold()
        if words == said or (_INSTRUCTION.match(words) and words in said):
            return None, "text_is_instruction"
        step["text"] = text
    if name == "key":
        keys = str(args.get("keys") or "").strip().casefold()
        if not keys or len(keys) > 40:
            return None, "no_keys"
        step["keys"] = keys
    if name == "scroll":
        area = els.get(str(args.get("scroll_area_id") or ""))
        if area is None:
            return None, "unknown_scroll_area"
        step.update(scroll_area_id=str(area["id"]), direction=str(args.get("direction") or "down"),
                    amount=str(args.get("amount") or "page"), target=_target(area))
    if name == "drag":
        to = els.get(str(args.get("to_id") or ""))
        if to is None:
            return None, "unknown_target"
        step["to"] = _target(to)
    if name in ("open_app", "go_to_window"):
        if not str(args.get("app") or "").strip():
            return None, "no_app"
        step["app"] = str(args["app"]).strip()[:80]
        if name == "go_to_window":
            step["window"] = str(args.get("window") or "").strip()[:200]
    if name == "browse":
        op = str(args.get("op") or "")
        if op not in ("open", "back", "forward", "refresh") or (op == "open" and not str(args.get("url") or "").strip()):
            return None, "bad_browse"
        step["op"] = op
        if op == "open":
            step["url"] = str(args["url"]).strip()[:500]
    if name == "wait":
        ms = args.get("ms")
        step["ms"] = max(200, min(int(ms) if isinstance(ms, (int, float)) else 1000, 3000))
    if name == "ask":
        question = " ".join(str(args.get("question") or "").split())
        if not question:
            return None, "no_question"
        step["question"] = question[:300]
    for k, most in (("expect", 200), ("say", 60), ("why", 200)):
        if str(args.get(k) or "").strip():
            step[k] = " ".join(str(args[k]).split())[:most]
    if name not in ("ask", "done", "fail") and not step.get("expect"):
        step["expect"] = ""
    return step, ""


def _typed_before(history: list[dict]) -> str:
    for h in reversed(history):
        step = (h or {}).get("step") or {}
        if step.get("action") in ("type", "replace"):
            return str(step.get("text") or "")
        if step.get("action") not in ("wait",):
            return ""
    return ""


def _as_computer(step: dict, state: dict, history: list[dict]) -> tuple[dict, voice_computer.Map, list[dict]]:
    """A key or type step, its state and the run so far in computer-api.1's shape, for that decider's guard."""
    elements = [{**e, "ref": i} for i, e in _elements(state).items()]
    m = voice_computer.Map.of({"apps": [{"name": str(state.get("front_app") or ""), "front": True}],
                               "window": {"title": str(state.get("window") or ""), "elements": elements}})
    calls = [{"call": {"tool": (h.get("step") or {}).get("action"), "args": {
        "text": (h.get("step") or {}).get("text"), "element": str(((h.get("step") or {}).get("target") or {}).get("id") or ""),
    }}} for h in history if isinstance(h, dict)]
    if step.get("action") in ("type", "replace"):
        target = str((step.get("target") or {}).get("id") or "")
        return {"tool": step["action"], "args": {"element": target, "text": step.get("text")}}, m, calls
    return {"tool": "key", "args": {"keys": step.get("keys")}}, m, calls


def guarded(step: dict, state: dict, history: list[dict]) -> tuple[dict, str]:
    """A send, a delete or Return where it may send or run (a terminal, a chat with words, a field that isn't
    plainly one-line) as ``ask`` with its exact words and the step to run on yes: computer-api.1's key guard."""
    action = step.get("action")
    label = str((step.get("target") or {}).get("label") or "")
    if action in ("key", "type", "replace"):
        call, m, calls = _as_computer(step, state, history)
        asked, kind = voice_computer.guarded(call, m, calls)
        if kind:
            return {"action": "ask", "question": asked["args"]["question"], "confirm_step": step,
                    "why": asked.get("why") or ""}, kind
    if action in ("click", "double_click") and (_SENDS.match(label) or _DELETES.match(label)):
        kind = "send" if _SENDS.match(label) else "delete"
        draft = next((str(e.get("value") or "") for e in _elements(state).values()
                      if e.get("focused") and str(e.get("value") or "").strip()), "") or _typed_before(history)
        q = (f'{label} "{draft[:200]}"?' if kind == "send" and draft else f"{label}?")
        return {"action": "ask", "question": q, "confirm_step": step, "why": f"a {kind} is asked first"}, kind
    return step, ""


def _confirmed(history: list[dict]) -> dict | None:
    """The step the person just said yes to (the last history entry is our ask with its confirm_step, answered yes)."""
    if not history:
        return None
    last = history[-1] if isinstance(history[-1], dict) else {}
    step, result = last.get("step") or {}, last.get("result") or {}
    if step.get("action") == "ask" and isinstance(step.get("confirm_step"), dict) and said_yes(result) is True:
        return step["confirm_step"]
    return None


def _ask_again(history: list[dict]) -> dict | None:
    """Our confirm ask once more when the answer started like a yes but didn't stay one ("yeah no", "ok wait")."""
    last = history[-1] if history and isinstance(history[-1], dict) else {}
    step = last.get("step") or {}
    if step.get("action") != "ask" or not isinstance(step.get("confirm_step"), dict):
        return None
    return dict(step) if said_yes(last.get("result") or {}) is None else None


def _done_unverified(step: dict, history: list[dict]) -> bool:
    if step.get("action") != "done" or not history:
        return False
    result = (history[-1] or {}).get("result") or {}
    return not result.get("ok", False) or result.get("verified") is False


def decision_tools(state: dict, goal: str) -> list[dict]:
    """TOOLS as the decisions model can answer them: every id a choice over the state's elements (the most relevant
    ``tool_router.MAX_CHOICES``: in a dialog, focused, sharing the goal's words), since it answers choices only; a
    tool with no element to name is left out. Typed words stay free text, for the router's fill."""
    from cowork.services.voice_computer import _words

    said = _words(goal)
    els = [e for e in _elements(state).values() if e.get("enabled") is not False]
    els.sort(key=lambda e: -(100 * bool(e.get("dialog")) + 40 * bool(e.get("focused")) +
                             30 * len(_words(f"{e.get('label') or ''} {e.get('value') or ''}") & said) +
                             5 * ("statictext" not in str(e.get("role") or "").casefold())))
    pick = lambda es: {str(e["id"]): f"{e.get('role') or ''} '{str(e.get('label') or '')[:60]}'" for e in es[:tool_router.MAX_CHOICES]}  # noqa: E731
    ids = pick(els)
    areas = pick([e for e in els if isinstance(e.get("scroll"), dict) or "scroll" in str(e.get("role") or "").casefold()])
    out = []
    for t in TOOLS:
        props = dict(t["function"]["parameters"]["properties"])
        for k, choices in (("target_id", ids), ("to_id", ids), ("scroll_area_id", areas)):
            if k in props:
                props[k] = {"type": "string", "enum": list(choices), "x-enum-descriptions": choices,
                            "description": props[k]["description"]}
        if any("enum" in p and not p["enum"] for p in props.values()):
            continue
        out.append({**t, "function": {**t["function"], "parameters": {**t["function"]["parameters"], "properties": props}}})
    return out


async def _decide(access: tool_router.Access, prompt: str, timeout: float, *, tools: list[dict] | None = None,
                  fill: Any = None) -> tuple[str, dict, str]:
    from cowork.services import voice_v2

    result = await tool_router.route(target=access.target, model=access.model, tools=tools or TOOLS, state=prompt,
                                     threshold=0.0, timeout_seconds=voice_computer.left(timeout), purpose="voice_loop",
                                     instructions=SYSTEM,
                                     none="None of these is the next step.", fill=fill)
    name, args = voice_v2._call(result)
    return name, args, str(result.model or access.model or "")


async def _plan(llm: Any, prompt: str, timeout: float) -> tuple[str, dict, str]:
    from cowork.services.voice_consult import anton_tools

    answer = await asyncio.wait_for(llm.plan(system=SYSTEM, messages=[{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                                             tools=anton_tools(TOOLS), max_tokens=MAX_TOKENS), voice_computer.left(timeout))
    calls = answer.tool_calls or []
    if not calls:
        return "", {}, str(getattr(answer, "model", "") or getattr(llm, "planning_model", "") or "")
    return (str(getattr(calls[0], "name", "") or ""), getattr(calls[0], "input", None) or {},
            str(getattr(answer, "model", "") or getattr(llm, "planning_model", "") or ""))


async def next_step(*, goal: str, corrections: list[str], state: dict, history: list[dict],
                    access: tool_router.Access | None, planning: Any = None,
                    decide_timeout: float = DECIDE_TIMEOUT_S, plan_timeout: float = PLAN_TIMEOUT_S) -> Next:
    """The one next step toward *goal*. *planning* is an async callable returning the person's planning LLM (or
    None), asked only on the help path."""
    started = time.monotonic()
    history = [h for h in history if isinstance(h, dict)][-MAX_HISTORY:]
    out = Next()
    if (yes := _confirmed(history)) is not None or (yes := _ask_again(history)) is not None:
        out.step, out.by = yes, "confirmed" if yes.get("action") != "ask" else "guard"
        out.ms = int((time.monotonic() - started) * 1000)
        _log(out, goal)
        return out
    prompt = state_prompt(goal, corrections, state, history)
    why = stuck(history)
    step: dict | None = None
    if not why and access is not None and access.target is not None:
        try:
            fill = None
            if planning is not None:
                from cowork.services.voice_computer import planning_filler

                fill = planning_filler(planning, prompt)
            name, args, out.model = await _decide(access, prompt, decide_timeout, tools=decision_tools(state, goal), fill=fill)
            step, bad = checked(name, args, state, goal) if name else (None, "no_pick")
            why = bad or ("done_unverified" if step and _done_unverified(step, history) else "") or (
                "done_before_any_step" if step and step["action"] == "done" and not history else "")
            out.by = "decisions"
        except Exception as exc:  # noqa: BLE001 -- the planning model answers when the decisions call can't
            why = f"decisions_failed: {type(exc).__name__}"
    elif not why:
        why = "no_decisions_model"
    if why:
        out.escalated, out.reason, step = True, why, None  # the decisions model's step, if any, doesn't stand
        llm = await planning() if planning is not None else None
        if llm is None:
            out.reason = f"{why}; no_planning_model"
        else:
            try:
                name, args, model = await _plan(llm, prompt, plan_timeout)
                step, bad = checked(name, args, state, goal) if name else (None, "no_pick")
                if step is not None:
                    out.by, out.model = "planning", model
                else:
                    out.reason = f"{why}; planning: {bad}"
            except Exception as exc:  # noqa: BLE001 -- an ask stands when neither model can answer
                out.reason = f"{why}; planning_failed: {type(exc).__name__}"
        if step is None:
            step, out.by = {"action": "ask", "question": "I'm not sure what to do next. What should I do?",
                            "why": "no model gave a usable step"}, "guard"
    step, guard = guarded(step, state, history)
    if guard:
        out.by, out.reason = "guard", (f"{out.reason}; {guard}" if out.reason else guard)
    out.step = step
    out.ms = int((time.monotonic() - started) * 1000)
    _log(out, goal)
    return out


def _log(out: Next, goal: str) -> None:
    logger.info("voice loop: next step", extra={
        "event": "voice_loop_next", "action": out.step.get("action"), "by": out.by, "model": out.model,
        "escalated": out.escalated, "reason": out.reason[:120], "ms": out.ms, "goal_chars": len(goal),
        "target_role": (out.step.get("target") or {}).get("role"), "text_chars": len(str(out.step.get("text") or ""))})
