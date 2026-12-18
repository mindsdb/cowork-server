"""The voice call's decisions as tool lists for the tool router (ENG-5770).

The client asks both through ``POST /api/v1/decide`` by purpose, with only
the state; the tools are built here from that state (``tools_for``), so they
live in one place:

* ``voice_intent``: what the person's latest words mean for the running
  computer task (ARCHITECTURE.md section 4). State: ``intent_state``'s shape.
* ``voice_step``: the executor's next step on the front window (section 5).
  State: ``step_state``'s shape; the tools take their control ids from
  ``controls`` and their input names from ``inputs``.

The eval (evals/voice_agent) builds the same states and asks the same way.
"""

from __future__ import annotations

import json
import re
from typing import Any

from cowork.services.tool_router import NO_TOOL, ToolSchemaError

VOICE_INTENT = "voice_intent"
VOICE_STEP = "voice_step"
#: What /decide asks by name; the tools are built here from the state.
PURPOSES = frozenset({VOICE_INTENT, VOICE_STEP})
#: The server's own question on each voice request, before the operator's LLM
#: (``voice_operator.run_round``): which of the operator's own tools it needs.
#: Not a /decide purpose: its tools are the operator's, gated by capability.
VOICE_ROUTE = "voice_route"
#: Each purpose's threshold, unless the request says: the intent acts with no
#: model to second-guess it; a step below 0.6 is re-asked with a frame
#: (phase 2) or handed back.
THRESHOLDS = {VOICE_INTENT: 0.85, VOICE_STEP: 0.6, VOICE_ROUTE: 0.85}
#: Thresholds measured for a model family (evals/voice_agent/RESULTS.md),
#: chosen on the eval's dev split, over THRESHOLDS:
#: - d1.3 / d1.3-ultra intent 0.7: every dev case it decided was right, 93-95% decided.
#: - Jev (jev-1.13.0) intent 0.6: 98.9% right on 90.9% of dev (held-out 100% on 93%);
#:   Jev rounds its probabilities to 2 decimals.
#: - Jev step 0.7: 90.1% right on 71.7% of dev (held-out 89.6% on 67.6%);
#:   on the re-ranked recording 90.9% on 78.0% (held-out 89.4% on 65.3%).
#: - d1.3-ultra step 0.65 (re-ranked recording): the lowest dev threshold at
#:   90% (91.3% on 81.1%); held-out 91.1% on 77.8%, where 0.6 gave 89.7%.
#: - route (``voice_route``, 76 labelled requests, web and desktop): the
#:   lowest dev threshold with no wrong pick, as acting skips the LLM.
#:   d1.3 0.6 (dev 100% on 92.3%; held-out 100% on 95.8%), d1.3-ultra 0.7
#:   (dev 100% on 92.3%; held-out 100% on 83.3%). Jev 0.85, chosen for
#:   safety, after seeing held-out and the fresh set: dev's 0.7 acted wrongly
#:   on two held-out requests, 0.8 on two fresh ones (open_app for a calendar
#:   edit, p 0.82), and a wrong pick acts without the LLM. Liquid is the
#:   target; Jev acts alone on little at 0.85.
#: The first matching prefix wins: d1.3-ultra before d1.3.
MODEL_THRESHOLDS = {
    ("d1.3-ultra", VOICE_STEP): 0.65,
    ("d1.3-ultra", VOICE_ROUTE): 0.7,
    ("d1.3", VOICE_ROUTE): 0.6,
    ("jev", VOICE_ROUTE): 0.85,
    ("d1.3", VOICE_INTENT): 0.7,
    ("jev", VOICE_INTENT): 0.6,
    ("jev", VOICE_STEP): 0.7,
}


def _tool(name: str, description: str, properties: dict[str, Any] | None = None, required: list[str] | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
                "required": required or [],
                "additionalProperties": False,
            },
        },
    }


# ── intent ───────────────────────────────────────────────────────────────

ANSWER_QUESTION = "answer_question"
APPEND_TO_OBJECTIVE = "append_to_objective"
UPDATE_OBJECTIVE = "update_objective"
NEW_OBJECTIVE = "new_objective"
STOP_TASK = "stop_task"
CONFIRM = "confirm"
END_CALL = "end_call"
#: The router's own "nothing fits": chit-chat, which the voice answers itself.
NONE = NO_TOOL

INTENT_TOOLS: list[dict] = [
    _tool(
        ANSWER_QUESTION,
        "The person asks the assistant about the running computer task: how it is going, what it is doing or "
        "waiting for, what it found or typed. A question, not a yes or no to a confirmation; nothing changes.",
    ),
    _tool(
        APPEND_TO_OBJECTIVE,
        "The person adds a detail to the running task while keeping its aim and its target: one more item, a "
        "preference, where to put it, how to do it.",
        {"text": {"type": "string", "description": "The detail to add, in the person's words."}},
        ["text"],
    ),
    _tool(
        UPDATE_OBJECTIVE,
        "The person replaces part of what the running task should achieve: a different person, app, date, time, "
        "place or result instead of the one they asked for (\"instead\", \"not X, Y\", \"actually\").",
    ),
    _tool(
        NEW_OBJECTIVE,
        "The person asks for something else to be done on the computer, separate from what the running task "
        "does, even in the same app: open, find, start, write, play or set up something new.",
        {"text": {"type": "string", "description": "What to achieve, in the person's words."}},
        ["text"],
    ),
    _tool(
        STOP_TASK,
        "The person wants the running computer task stopped, cancelled or dropped, while staying in the "
        "conversation.",
    ),
    _tool(
        CONFIRM,
        "The task's status is waiting_confirm and the person answers its question: yes, go ahead; or no, don't, "
        "not yet, hold off.",
        {"yes": {"type": "boolean", "description": "Whether they said yes, go ahead."}},
        ["yes"],
    ),
    _tool(
        END_CALL,
        "The person is ending this voice conversation with the assistant: goodbye, hang up, that's all, we're "
        "done, stop listening.",
    ),
]
INTENT_NAMES = frozenset(t["function"]["name"] for t in INTENT_TOOLS)
#: The most of the task's state the intent reads, serialized.
MAX_TASK_STATE_CHARS = 4_000
MAX_RECENT_UTTERANCES = 4
MAX_UTTERANCE_CHARS = 500


def intent_tools() -> list[dict]:
    return INTENT_TOOLS


def intent_state(*, utterance: str, recent: list[str], task: dict | None) -> dict:
    """What the intent reads: the latest words, the few before them, and the
    running computer task (the client's TaskState, compact), or that there
    is none."""
    task_text = (
        json.dumps(task, ensure_ascii=False, separators=(",", ":"))[:MAX_TASK_STATE_CHARS]
        if task else "No computer task is running."
    )
    return {
        "utterance": utterance[:MAX_UTTERANCE_CHARS],
        "recent_utterances": [u[:MAX_UTTERANCE_CHARS] for u in recent[-MAX_RECENT_UTTERANCES:]],
        "task": task_text,
    }


# ── the executor's step ──────────────────────────────────────────────────

CLICK = "click"
TYPE = "type"
PRESS_KEY = "press_key"
SCROLL = "scroll"
DONE = "done"
ASK_PERSON = "ask_person"
KEYS = ("return", "escape", "tab", "down", "up")
DIRECTIONS = ("up", "down")
STEP_NAMES = frozenset({CLICK, TYPE, PRESS_KEY, SCROLL, DONE, ASK_PERSON})


def candidate_line(candidate: dict) -> str:
    """A control as its value's description: ``role 'label' (value) in path``,
    and whether it is off or focused."""
    line = f"{candidate.get('role') or 'control'} '{candidate.get('label') or ''}'"
    if candidate.get("value"):
        line += f" ({candidate['value']})"
    if candidate.get("path"):
        line += f" in {candidate['path']}"
    if candidate.get("enabled") is False:
        line += ", disabled"
    if candidate.get("focused"):
        line += ", focused"
    return line


MAX_CONTROLS = 25
MAX_CONTROL_CHARS = 1_000
MAX_INPUTS = 8
MAX_STEP_LINES = 9
MAX_STEP_LINE_CHARS = 300
MAX_OBJECTIVE_CHARS = 2_000
#: A control line: ``<id>: <candidate_line>``, the id ``c`` and the element
#: table's own number (1-6 digits: a big page has thousands of elements).
_CONTROL = re.compile(r"^(c[0-9]{1,6}): (.+)$", re.DOTALL)
#: The most of a label, value or place a candidate keeps, so its line stays
#: well under MAX_CONTROL_CHARS.
MAX_CANDIDATE_FIELD_CHARS = 200
#: An input's name, as the client's TaskState keeps them.
_INPUT_NAME = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def step_tools(controls: list[tuple[str, str]], inputs: list[str]) -> list[dict]:
    """The next step's tools over the window's *controls* (``(id,
    description)``, the description ``candidate_line``'s) and the names of
    the *inputs* the app may type. Typing comes only with inputs, and acting
    on a control only with controls."""
    target = {
        "description": "The listed control the step acts on: the one that leads toward the objective.",
        "oneOf": [{"const": cid, "description": about} for cid, about in controls],
    }
    tools: list[dict] = []
    if controls:
        tools.append(_tool(
            CLICK,
            "Press, select or open one listed control: a button, link, menu, tab, checkbox, list row, pop-up, or "
            "a slider or field to work on it.",
            {"target": target},
            ["target"],
        ))
    if controls and inputs:
        tools.append(_tool(
            TYPE,
            "Type one named input into a text field. The app holds the text of every named input (you never see "
            "it), so an empty field the objective needs is typed into, not asked about. Never type an input the "
            "steps so far already typed into that field.",
            {
                "target": target,
                "input": {"type": "string", "enum": list(inputs), "description": "Which named input to type."},
            },
            ["target", "input"],
        ))
    tools.append(_tool(
        PRESS_KEY,
        "Press a key: return right after typing into a search or form field, to submit it; escape to close; tab "
        "to move on; down or up in a list.",
        {"key": {"type": "string", "enum": list(KEYS), "description": "The key."}},
        ["key"],
    ))
    if controls:
        tools.append(_tool(
            SCROLL,
            "Scroll a list or area, when what the objective needs isn't visible yet.",
            {"target": target, "direction": {"type": "string", "enum": list(DIRECTIONS), "description": "Which way."}},
            ["target", "direction"],
        ))
    tools.append(_tool(
        DONE,
        "Every part of the objective is reached: the steps so far and the screen show all of it happened. Not "
        "while any part of it is left to do.",
    ))
    tools.append(_tool(
        ASK_PERSON,
        "Only the person can go on: the objective needs a decision or information that no named input holds, "
        "or the screen offers no way forward.",
    ))
    return tools


def step_line(step: dict) -> str:
    """A step as the client's TaskState words it: ``2. click "Contacts": ok``."""
    label = f' "{step["target_label"]}"' if step.get("target_label") else ""
    return f"{step['n']}. {step['action']}{label}: {step.get('result') or 'ok'}"


def step_state(
    *, objective: str, app: str, window: str, candidates: list[dict], inputs: list[str], steps: list[str],
) -> dict:
    """What the step reads, as the client sends it (cowork
    lib/voice/computerNav.js ``stepState``): the objective, the app and
    window, its controls as ``<id>: <candidate_line>`` lines, the input names
    (never their text), and the last steps as ``step_line``'s lines."""
    return {
        "objective": objective,
        "app": app,
        "window": window,
        "controls": [f"{c['id']}: {candidate_line(c)}" for c in candidates],
        "inputs": list(inputs),
        "last_steps": list(steps),
    }


# ── the computer helper's observe / act (ENG-5748 contract, v1.1) ───────
#
# The step loop runs on the Mac helper's bridge (tests/fixtures/
# computer_contract): ``POST /observe`` gives the element table (``frame:
# false`` for the table alone), the step's state is built from it
# (``step_state_from_observe``), POST /decide picks the step (with the
# window's picture, ``window: true``, as its frame when it is unsure), and
# ``act_request`` turns the pick into the bridge's ``POST /act`` body.
# Control ids are ``c<n>``, ``n`` the table's own.

#: How far one scroll step moves, in points.
SCROLL_POINTS = 400
#: Element roles that take text: kept without a label (a search field often has none).
TEXT_ROLES = frozenset({"textfield", "searchfield", "textarea", "combobox", "securetextfield"})

# ── which 25 controls a step sees (moved from the client's computer-nav.ts) ──
#
# The focused and the default control first; then the ones whose label and
# place share the most words with the objective (and its inputs' names), no
# one container giving more than a third of the places; then the rest in
# screen order, one container at a time in turn, enabled first. Returned in
# screen order. (System Settings' sidebar alone filled all 25 and left out
# the pane the person was on.)

#: Words too common in an objective to say which control it means.
STOP_WORDS = frozenset({
    "the", "and", "for", "with", "this", "that", "show", "open", "turn", "make", "find", "start", "set", "change",
    "into", "from", "about", "what", "how", "can", "you", "please", "all", "new", "off", "out", "then", "back",
})
#: Words of an objective that name a control by what it is for, not by its
#: label, keyed by stem: only where a recorded step needed it.
SYNONYMS: dict[str, tuple[str, ...]] = {
    "mut": ("sound",), "volum": ("sound",), "microphon": ("input", "sound"), "speaker": ("output", "sound"),
    "dark": ("appearance",), "light": ("appearance",), "accent": ("appearance",), "brightness": ("displays",),
    "repeat": ("keyboard",), "delay": ("keyboard",), "disk": ("storage",), "version": ("about",),
    "magnification": ("dock",), "newest": ("date",), "oldest": ("date",), "biggest": ("size",),
    "largest": ("size",), "smallest": ("size",),
}
_WORD = re.compile(r"[^\w]+|_+")


def stem(word: str) -> str:
    """A word's simple stem, so "notifications" meets "Notification" and "muted" meets "mute"."""
    w = word.lower()
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ies"):
        w = f"{w[:-3]}y"
    elif len(w) > 4 and re.search(r"(?:s|x|ch|sh)es$", w):
        w = w[:-2]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w


def _words(text: str) -> list[str]:
    return [w for w in _WORD.split(str(text or "").lower()) if len(w) >= 3]


def hint_words(hint: str) -> set[str]:
    """The objective's own words (and its inputs' names), stemmed, with the
    few synonyms that name a control's place."""
    out: set[str] = set()
    for w in _words(hint):
        if w in STOP_WORDS:
            continue
        s = stem(w)
        out.add(s)
        out.update(stem(more) for more in SYNONYMS.get(s, ()))
    return out


def _meets(a: str, b: str) -> bool:
    """Equal, or the shorter (4 letters or more) starts the longer: "auto" meets "automatically"."""
    return a == b or (min(len(a), len(b)) >= 4 and (a.startswith(b) or b.startswith(a)))


def relevance(text: str, hint: set[str]) -> int:
    """How many of the objective's words a control's label and place share."""
    if not hint:
        return 0
    own = [stem(w) for w in _words(text)]
    return sum(1 for w in hint if any(_meets(o, w) for o in own))


def _pick(items: list[dict], most: int) -> list[dict]:
    """Which *most* of *items* (``order``, ``rel``, ``pinned``, ``enabled``,
    ``group``) to keep, in screen order."""
    per_group = -(-most // 3)
    counts: dict[str, int] = {}
    chosen: list[dict] = []
    ids: set[int] = set()

    def add(item: dict) -> None:
        counts[item["group"]] = counts.get(item["group"], 0) + 1
        chosen.append(item)
        ids.add(id(item))

    for item in items:
        if item["pinned"] and len(chosen) < most:
            add(item)
    for item in sorted((i for i in items if i["rel"] > 0), key=lambda i: (-i["rel"], i["order"])):
        if len(chosen) >= most:
            break
        if id(item) not in ids and counts.get(item["group"], 0) < per_group:
            add(item)

    def fill(pool: list[dict]) -> None:
        queues: dict[str, list[dict]] = {}
        for item in pool:
            if id(item) not in ids:
                queues.setdefault(item["group"], []).append(item)
        while len(chosen) < most and queues:
            for group in list(queues):
                if len(chosen) >= most:
                    break
                add(queues[group].pop(0))
                if not queues[group]:
                    del queues[group]

    fill([i for i in items if i["enabled"]])
    fill(items)
    return sorted(chosen, key=lambda i: i["order"])


def _field(text: str, most: int = MAX_CANDIDATE_FIELD_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= most else text[: most - 1] + "…"


def candidates_from_observe(elements: dict | None, hint: str = "", most: int = MAX_CONTROLS) -> list[dict]:
    """The helper's element table (``observe.elements``) as at most *most*
    step candidates, ranked against *hint* (the objective and its inputs'
    names) as above: ``c<n>`` (the table's own ``n``, which ``/act`` takes),
    role, label (``name``), value (never a secure field's), place (``path``)
    and whether it is enabled or focused. Unlabelled controls go unless they
    take text; controls that read the same are offered once."""
    hinted = hint_words(hint)
    seen: set[str] = set()
    kept: list[dict] = []
    for order, item in enumerate((elements or {}).get("items") or []):
        if not isinstance(item, dict) or not isinstance(item.get("n"), int) or isinstance(item.get("n"), bool):
            continue
        role = str(item.get("role") or "control")
        label = str(item.get("name") or "").strip()
        if not label and role.lower() not in TEXT_ROLES:
            continue
        # The element's container (contract v1.1's ``path``), else its dialog and layer.
        where = str(item.get("path") or " > ".join(str(x) for x in (item.get("dialog"), item.get("layer")) if x))
        value = "" if item.get("secure") or role.lower() == "securetextfield" else str(item.get("value") or "")
        same = f"{role}|{label}|{value}|{where}"
        if same in seen:
            continue
        seen.add(same)
        kept.append({
            "order": order, "group": where, "rel": relevance(f"{label} {where}", hinted),
            "pinned": item.get("focused") is True or item.get("default") is True,
            "enabled": item.get("enabled") is not False,
            "candidate": {
                "id": f"c{item['n']}", "role": _field(role, 40), "label": _field(label),
                "value": _field(value) or None, "path": _field(where),
                "enabled": item.get("enabled") is not False, "focused": item.get("focused") is True,
            },
        })
    return [k["candidate"] for k in _pick(kept, most)]


def step_state_from_observe(*, objective: str, observe: dict, inputs: list[str], steps: list[str]) -> dict:
    """``step_state`` for the helper's ``/observe`` answer: its app, and its
    element table ranked against the objective and the inputs' names."""
    elements = observe.get("elements") or {}
    app = elements.get("app") or (observe.get("frontmost") or {}).get("app") or ""
    return step_state(
        objective=objective, app=str(app), window="",
        candidates=candidates_from_observe(elements, " ".join([objective, *inputs])), inputs=inputs, steps=steps,
    )


def act_request(name: str, arguments: dict, *, observe: dict, input_text: dict[str, str] | None = None) -> dict | None:
    """The bridge's ``POST /act`` body for a step's call (*name*,
    *arguments*), against the frame and element table it was decided on:
    click is ``el_press``, type ``el_type``, press_key ``press``, scroll a
    ``scroll`` at the element's centre (the table's ``x``/``y``). A typed
    input's text is the client's: with *input_text* it is filled in
    (``text``), else the command names the input (``"input": <name>``) for
    the client to put its text in place. None for done and ask_person,
    which act on nothing."""
    frame, elements = observe.get("frame") or {}, observe.get("elements") or {}
    by_id = {f"c{i['n']}": i for i in elements.get("items") or [] if isinstance(i, dict) and isinstance(i.get("n"), int)}

    def element(key: str = "target") -> dict:
        if arguments.get(key) not in by_id:
            raise ValueError(f"{name}'s {key} isn't in the element table")
        return by_id[arguments[key]]

    if name == CLICK:
        command: dict = {"op": "el_press", "n": element()["n"]}
    elif name == TYPE:
        command = {"op": "el_type", "n": element()["n"]}
        if input_text is not None:
            command["text"] = input_text[arguments["input"]]
        else:
            command["input"] = arguments["input"]
    elif name == PRESS_KEY:
        command = {"op": "press", "keys": [arguments["key"]]}
    elif name == SCROLL:
        item = element()
        dy = SCROLL_POINTS if arguments.get("direction") == "down" else -SCROLL_POINTS
        command = {"op": "scroll", "x": item["x"], "y": item["y"], "dx": 0, "dy": dy}
    else:
        return None
    return {"frame_seq": frame.get("seq"), "table_id": elements.get("table_id"), "commands": [command]}


def observe_step_state(state: dict) -> tuple[dict, dict]:
    """A voice_step request's ``{observe, objective, inputs, last_steps}``
    as the step state (``step_state_from_observe``) and the observe answer
    its steps act on. Raises ToolSchemaError on another shape."""
    observe = state.get("observe")
    if not isinstance(observe, dict) or not isinstance(observe.get("elements") or {}, dict):
        raise ToolSchemaError("state.observe is the helper's /observe answer")
    if not isinstance(state.get("objective"), str) or not state["objective"].strip():
        raise ToolSchemaError("state.objective is the task's objective")
    inputs = _strings(state.get("inputs"), "inputs", most=MAX_INPUTS, longest=40)
    steps = _strings(state.get("last_steps"), "last_steps", most=MAX_STEP_LINES, longest=MAX_STEP_LINE_CHARS)
    built = step_state_from_observe(objective=state["objective"], observe=observe, inputs=inputs, steps=steps)
    return built, observe


def _strings(value: Any, what: str, *, most: int, longest: int) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > most or not all(isinstance(v, str) and len(v) <= longest for v in value):
        raise ToolSchemaError(f"state.{what} is a list of at most {most} strings of at most {longest} characters")
    return value


def _step_controls(state: dict) -> tuple[list[tuple[str, str]], list[str]]:
    if not isinstance(state.get("objective"), str) or not state["objective"].strip() or len(state["objective"]) > MAX_OBJECTIVE_CHARS:
        raise ToolSchemaError(f"state.objective is the task's objective, 1 to {MAX_OBJECTIVE_CHARS} characters")
    controls: list[tuple[str, str]] = []
    for line in _strings(state.get("controls"), "controls", most=MAX_CONTROLS, longest=MAX_CONTROL_CHARS):
        match = _CONTROL.match(line)
        if match is None:
            raise ToolSchemaError("each of state.controls is '<id>: <description>', the id c and 1-6 digits")
        controls.append((match.group(1), match.group(2)))
    if len({cid for cid, _ in controls}) != len(controls):
        raise ToolSchemaError("state.controls has an id twice")
    inputs = _strings(state.get("inputs"), "inputs", most=MAX_INPUTS, longest=40)
    if not all(_INPUT_NAME.match(name) for name in inputs) or len(set(inputs)) != len(inputs):
        raise ToolSchemaError("state.inputs are distinct names: letters, digits, _ or -")
    _strings(state.get("last_steps"), "last_steps", most=MAX_STEP_LINES, longest=MAX_STEP_LINE_CHARS)
    return controls, inputs


def tools_for(purpose: str, state: Any) -> list[dict]:
    """*purpose*'s tools, built from its *state*. Raises ToolSchemaError on
    a state that isn't the purpose's shape."""
    if not isinstance(state, dict):
        raise ToolSchemaError(f"a {purpose} state is a JSON object")
    if purpose == VOICE_INTENT:
        if not isinstance(state.get("utterance"), str) or not state["utterance"].strip():
            raise ToolSchemaError("state.utterance is what the person said")
        _strings(state.get("recent_utterances"), "recent_utterances", most=MAX_RECENT_UTTERANCES * 2, longest=MAX_UTTERANCE_CHARS * 2)
        if not isinstance(state.get("task", ""), str) or len(state.get("task", "")) > MAX_TASK_STATE_CHARS * 2:
            raise ToolSchemaError("state.task is the running task's compact state as JSON text")
        return intent_tools()
    if purpose == VOICE_STEP:
        return step_tools(*_step_controls(state))
    raise ToolSchemaError(f"unknown purpose {purpose!r}")


#: What each purpose's ``__tool`` question asks, and what its ``none`` means
#: (``tool_router.compile_tools``); the router's defaults otherwise.
WORDING: dict[str, dict[str, str]] = {
    VOICE_STEP: {
        "instructions": (
            "You operate an app on a person's computer, one step at a time, through its accessibility controls. "
            "Which one of these is the single next step toward the objective, given the steps so far and the "
            "controls on screen now?"
        ),
        "none": "None of these leads toward the objective: the control it needs isn't among the listed ones.",
    },
    VOICE_ROUTE: {
        "instructions": (
            "The person is on a voice call with the assistant for MindsHub Cowork, an app where Anton, their AI "
            "coworker, does work in tasks. Given what is on their screen, which one of these does their latest "
            "request need done now?"
        ),
        "none": (
            "Anything else: small talk, thanks, a question the assistant can answer by itself, a request too "
            "vague to act on without asking them first (such as a new task with no aim), or something none of "
            "these does."
        ),
    },
    VOICE_INTENT: {
        "instructions": (
            "The person is on a voice call with an assistant that is running a computer task for them (the "
            "task). What does the person's latest utterance ask for?"
        ),
        "none": (
            "Small talk, thanks, a reaction, or a question unrelated to the task (general knowledge, the "
            "assistant itself): nothing about the task or the call changes."
        ),
    },
}


def threshold_for(purpose: str, model: str = "") -> float:
    """*purpose*'s threshold on *model*: its family's measured one, else the purpose's."""
    name = (model or "").lower()
    for (prefix, measured_purpose), threshold in MODEL_THRESHOLDS.items():
        if measured_purpose == purpose and name.startswith(prefix):
            return threshold
    return THRESHOLDS[purpose]


#: How much of the call the route question reads: the request, the turns
#: before it, and the screen.
MAX_ROUTE_RECENT = 4
MAX_ROUTE_SCREEN_CHARS = 8_000


def route_state(*, request: str, recent: list[str], screen: str, task: dict | None = None) -> dict:
    """The route question's state: the person's latest request, the call's
    last turns before it (oldest first), the screen (the client's snapshot)
    and the running computer task, if any."""
    state = {
        "the person's request": request[:MAX_UTTERANCE_CHARS],
        "the call so far, oldest first": [line[:MAX_UTTERANCE_CHARS] for line in recent[-MAX_ROUTE_RECENT:]] or ["nothing yet"],
        "on screen": screen[:MAX_ROUTE_SCREEN_CHARS],
    }
    if task:
        state["the computer task running now"] = json.dumps(task, ensure_ascii=False)[:MAX_TASK_STATE_CHARS]
    return state


def model_state(purpose: str, state: dict) -> dict:
    """The state as the decisions model reads it, from the client's
    (``step_state``'s or ``intent_state``'s shape): the step's fields under
    names that say what they are. The client's shape stays the API."""
    if purpose != VOICE_STEP:
        return state
    where = " - ".join(str(x) for x in (state.get("app"), state.get("window")) if x)
    return {
        "objective": state.get("objective", ""),
        "screen": where,
        "controls on screen": state.get("controls") or [],
        "text the app can type, by name (the text itself is never shown)": state.get("inputs") or [],
        "steps so far, oldest first": state.get("last_steps") or ["none yet"],
    }


def router_options(purpose: str, model: str = "") -> dict[str, Any]:
    """The tool router's options for *purpose* on *model*: its threshold,
    ``__tool`` instructions and ``none`` description (as ``POST /decide`` and
    the eval ask it)."""
    return {"threshold": threshold_for(purpose, model), **WORDING.get(purpose, {})}
