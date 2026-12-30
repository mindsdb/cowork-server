"""The voice call's decisions as tool lists for the tool router (ENG-5770), built here from the state
(``tools_for``), so they live in one place:

* ``voice_step``: the next step on the front window (v1's step, which voice v2's plan asks). State:
  ``step_state``'s shape; the tools take their control ids from ``controls`` and their input names from ``inputs``.
* ``voice_route``: which of the voice operator's own tools a request needs (``route_state``).

The eval (evals/voice_agent) builds the same states and asks the same way.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from cowork.services import computer_platform
from cowork.services.computer_platform import DARWIN, WIN32
from cowork.services.tool_router import ToolSchemaError

logger = logging.getLogger(__name__)

VOICE_STEP = "voice_step"
#: The server's own question on each voice request, before the operator's LLM
#: (``voice_operator.run_round``): which of the operator's own tools it needs.
#: Its tools are the operator's, gated by capability.
VOICE_ROUTE = "voice_route"
#: Each purpose's threshold, unless the request says: a step below 0.6 is
#: re-asked with a frame (phase 2) or handed back.
THRESHOLDS = {VOICE_STEP: 0.6, VOICE_ROUTE: 0.85}
#: Thresholds measured for a model family (evals/voice_agent/RESULTS.md),
#: chosen on the eval's dev split, over THRESHOLDS:
#: - Jev step 0.7 (Jev rounds its probabilities to 2 decimals): 90.1% right on 71.7% of dev (held-out 89.6% on 67.6%);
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


#: The most of the task's state the route reads, serialized.
MAX_TASK_STATE_CHARS = 4_000
MAX_UTTERANCE_CHARS = 500


# ── the executor's step ──────────────────────────────────────────────────

CLICK = "click"
TYPE = "type"
PRESS_KEY = "press_key"
SCROLL = "scroll"
DONE = "done"
ASK_PERSON = "ask_person"
READ = "read"
LIST_TABS = "list_tabs"
SWITCH_TAB = "switch_tab"
SWITCH_APP = "switch_app"
COPY = "copy"
PASTE = "paste"
CLIPBOARD_TEXT = "clipboard_text"
#: What a client that sends ``can`` may do beyond the controls (cowork #2086):
#: ``keyboard``, type where the keyboard is (a terminal's prompt) with no
#: control; ``clipboard``, copy, paste and read the clipboard.
CAN = frozenset({"keyboard", "clipboard"})
#: The keys a step may press, none of them destructive (the client's delete
#: guard still applies). The plain keys are the same on every computer.
_PLAIN_KEYS = ("return", "escape", "tab", "down", "up", "space", "pagedown", "pageup")
#: The shortcuts a step may press, by what they do, as each platform's
#: helper presses them (ENG-5822): a browser's address bar, find, an app's
#: quick switcher (Slack, Discord) and quick open (VS Code), the tab beside,
#: and the first to ninth tab. The switchers only open a search field
#: (elsewhere cmd+p / ctrl+p opens a print dialog, which prints nothing by
#: itself). Not cmd+e: it ejects a disk in Finder.
SHORTCUTS: dict[str, dict[str, str]] = {
    "address_bar": {DARWIN: "cmd+l", WIN32: "ctrl+l"},
    "find": {DARWIN: "cmd+f", WIN32: "ctrl+f"},
    "quick_switcher": {DARWIN: "cmd+k", WIN32: "ctrl+k"},
    "quick_open": {DARWIN: "cmd+p", WIN32: "ctrl+p"},
    "previous_tab": {DARWIN: "cmd+opt+left", WIN32: "ctrl+shift+tab"},
    "next_tab": {DARWIN: "cmd+opt+right", WIN32: "ctrl+tab"},
    **{f"tab_{n}": {DARWIN: f"cmd+{n}", WIN32: f"ctrl+{n}"} for n in range(1, 10)},
}
#: A browser's own keys, offered only in a browser (owner live test: "new tab", "close this tab",
#: "go back"): the tab closes, never a window of another app.
BROWSER_SHORTCUTS: dict[str, dict[str, str]] = {
    "new_tab": {DARWIN: "cmd+t", WIN32: "ctrl+t"},
    "close_tab": {DARWIN: "cmd+w", WIN32: "ctrl+w"},
    "back": {DARWIN: "cmd+[", WIN32: "alt+left"},
    "forward": {DARWIN: "cmd+]", WIN32: "alt+right"},
}
#: The front app's next window (contract v1.7 ``other_windows``): offered
#: only while the app has other windows. A Mac's cmd+` only cycles the
#: app's own windows. Windows has no such key (alt+tab leaves the app), so
#: there it isn't offered.
NEXT_WINDOW: dict[str, str] = {DARWIN: "cmd+`"}
#: The other windows a step reads, at most, and each title's length (as the helper caps them).
MAX_OTHER_WINDOWS = 10
MAX_WINDOW_TITLE_CHARS = 60
#: How press_key's description names the tab beside, per platform.
_TAB_BESIDE = {DARWIN: "cmd+opt+left/right", WIN32: "ctrl+shift+tab/ctrl+tab"}


def keys_for(platform: str = DARWIN, *, windows: bool = False, browser: bool = False) -> tuple[str, ...]:
    """The keys a step may press on *platform*'s computer, with its next-window
    key when the front app has other *windows*, and a browser's tab and history
    keys in a *browser*."""
    platform = computer_platform.normalize(platform)
    extra = (NEXT_WINDOW[platform],) if windows and platform in NEXT_WINDOW else ()
    tabs = tuple(keys[platform] for keys in BROWSER_SHORTCUTS.values()) if browser else ()
    return (*_PLAIN_KEYS, *(keys[platform] for keys in SHORTCUTS.values()), *extra, *tabs)


def step_can(value: Any) -> frozenset[str]:
    """A step state's ``can``: what the client can do beyond the controls
    (CAN). Anything else is dropped, never refused (an older server ignored it)."""
    return frozenset(v for v in value if isinstance(v, str) and v in CAN) if isinstance(value, list) else frozenset()


def other_windows(value: Any) -> list[str]:
    """The helper's ``elements.other_windows`` (contract v1.7): the front
    app's other window titles, at most MAX_OTHER_WINDOWS of
    MAX_WINDOW_TITLE_CHARS, whitespace collapsed. Anything that isn't a
    title is dropped, never refused."""
    out: list[str] = []
    for title in value if isinstance(value, list) else []:
        title = " ".join(title.split())[:MAX_WINDOW_TITLE_CHARS] if isinstance(title, str) else ""
        if title and title not in out:
            out.append(title)
        if len(out) == MAX_OTHER_WINDOWS:
            break
    return out


#: A Mac's keys.
KEYS = keys_for(DARWIN)
#: A key's name as the helper's ``press`` takes it (modifiers cmd ctrl alt shift fn).
_HELPER_KEY = {"opt": "alt"}
DIRECTIONS = ("up", "down")
#: The apps switch_app offers, at most: the ones the objective points at.
MAX_SWITCH_APPS = 8
#: The browsers whose tabs the client lists and switches (the helper reads their tab strip).
BROWSERS = frozenset({"google chrome", "chrome", "safari", "arc", "microsoft edge", "brave browser", "brave"})
MAX_TABS = 60
MAX_TAB_TITLE_CHARS = 120
MAX_TAB_HOST_CHARS = 100
#: A tab address's host, as the client sends it: letters, digits, dots, dashes, a port.
_HOST = re.compile(r"^[A-Za-z0-9.-]{1,100}(:[0-9]{1,5})?$")
#: A tab's id in a step's state: ``t<window>.<tab>``, both 1-based.
_TAB_ID = re.compile(r"^t([0-9]{1,4})\.([0-9]{1,4})$")
#: An objective that asks for content: its step ends by reading it out.
_READING = re.compile(
    r"\b(read|check|what'?s new|what is new|unread|latest|summari[sz]e|catch me up|any new|new messages|"
    r"new emails?|inbox|messages|notifications|tell me what)\b",
    re.IGNORECASE,
)


def reads_content(objective: str) -> bool:
    """Whether *objective* asks for content (read my unread messages, what's new in my email)."""
    return bool(_READING.search(objective or ""))


def is_browser(app: str) -> bool:
    return (app or "").strip().lower() in BROWSERS


def tab_id(tab: dict) -> str:
    return f"t{tab['window']}.{tab['tab']}"


def tab_line(tab: dict) -> str:
    """A tab as the decisions model reads it: its title and its address's host
    (a mail tab may say only "Inbox"), its window, and whether it shows."""
    title = _field(str(tab.get("title") or ""), MAX_TAB_TITLE_CHARS) or "untitled"
    host = f" ({tab['host']})" if tab.get("host") else ""
    return f"tab '{title}'{host} in window {tab['window']}" + (", active" if tab.get("active") else "")


def clean_tabs(value: Any) -> list[dict]:
    """The client's ``tabs`` (``[{window, tab, title, active?}]``, 1-based), the
    well-formed ones only, at most MAX_TABS."""
    out: list[dict] = []
    for item in value if isinstance(value, list) else []:
        if not isinstance(item, dict):
            continue
        window, tab = item.get("window"), item.get("tab")
        if (window is None or tab is None) and isinstance(item.get("id"), str):
            match = _TAB_ID.match(item["id"])
            if match is not None:
                window, tab = int(match.group(1)), int(match.group(2))
        if not all(isinstance(v, int) and not isinstance(v, bool) and 0 < v < 10_000 for v in (window, tab)):
            continue
        host = str(item.get("host") or "").strip().lower()
        out.append({
            "window": window, "tab": tab, "title": _field(str(item.get("title") or ""), MAX_TAB_TITLE_CHARS),
            "active": item.get("active") is True,
            "host": host if _HOST.match(host) else "",
        })
        if len(out) == MAX_TABS:
            break
    return out


def switch_targets(objective: str, front: str, apps: list[str] | None) -> list[str]:
    """The apps a step may switch to (ENG-5822): of *apps* (the client's
    running or installed apps, as open_app takes them), the ones the
    *objective* names or points at ("the terminal", "my browser"), matched
    as open_app matches (``voice_apps``, Mac and PC names alike), likeliest
    first, never the app in *front*. [] when it points at no other app."""
    from cowork.services import voice_apps  # voice_apps imports this module

    listed = voice_apps.clean_installed(apps)
    if not listed:
        return []
    by_lower = {name.lower(): name for name in listed}
    out: list[str] = []
    named = voice_apps.named_app(objective, listed)
    for app in ([named] if named else []) + voice_apps._purposes(objective):
        if (name := by_lower.get(app.lower())) and name not in out:
            out.append(name)
    words = {w for w in hint_words(objective) if len(w) >= 4}
    scored = sorted(((relevance(name, words), name) for name in listed if name not in out), key=lambda t: -t[0])
    out.extend(name for score, name in scored if score > 0)
    here = " ".join(str(front or "").split()).lower()
    return [name for name in out if name.lower() != here][:MAX_SWITCH_APPS]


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


def step_inputs(value: Any) -> list[str]:
    """A step state's ``inputs``: its distinct valid names, at most MAX_INPUTS.
    A name the client shouldn't have sent (a space, a dot, twice) is left out
    and logged, so one bad name never refuses the whole step: that input just
    can't be typed. Raises ToolSchemaError when it isn't a list of strings."""
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ToolSchemaError("state.inputs is a list of names")
    kept = list(dict.fromkeys(name for name in value if _INPUT_NAME.match(name)))[:MAX_INPUTS]
    if len(kept) != len(value):
        logger.warning(
            "voice step: input names left out", extra={"event": "voice_step_bad_inputs", "sent": len(value), "kept": len(kept)},
        )
    return kept


def step_tools(
    controls: list[tuple[str, str]], inputs: list[str], *, tabs: list[dict] | None = None, browser: bool = False,
    reading: bool = False, platform: str = DARWIN, switch_apps: list[str] | None = None,
    windows: list[str] | None = None, can: frozenset[str] = frozenset(),
) -> list[dict]:
    """The next step's tools over the window's *controls* (``(id,
    description)``, the description ``candidate_line``'s) and the names of
    the *inputs* the app may type. Typing comes only with inputs, and acting
    on a control only with controls. With the browser's *tabs* (the client's
    list), switch_tab picks one by its title; in a *browser* whose tabs
    aren't listed yet, list_tabs asks for them. For an objective that asks
    for content (*reading*), read ends the task by reading it out. press_key
    offers *platform*'s keys (``keys_for``). With *switch_apps*
    (``switch_targets``), switch_app brings one of them to the front. With
    the front app's other *windows*, press_key adds the app's next-window
    key where the platform has one (``NEXT_WINDOW``); in a *browser*, its tab
    and history keys. With *can* (``step_can``): ``keyboard``, type takes no
    control (a terminal's prompt, the focused field); ``clipboard``, copy,
    paste and clipboard_text."""
    platform = computer_platform.normalize(platform)
    keys = {name: by_platform[platform] for name, by_platform in SHORTCUTS.items()}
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
    keyboard = "keyboard" in can
    if inputs and (controls or keyboard):
        tools.append(_tool(
            TYPE,
            "Type one named input into a text field. The app holds the text of every named input (you never see "
            "it), so an empty field the objective needs is typed into, not asked about. An objective that names "
            "one of several values (\"with the personal email\") still fills every empty field from the named "
            "inputs. To replace a value already in a field, type the new input into it: typing replaces its "
            "text. Never type an input the steps so far already typed into that field."
            + (" In a terminal, or where the keyboard already is, leave out target: the text goes to the prompt or "
               "the focused field, by keystrokes; press return after it to run a command." if keyboard else ""),
            {
                **({"target": target} if controls else {}),
                "input": {"type": "string", "enum": list(inputs), "description": "Which named input to type."},
            },
            ["input"] if keyboard else ["target", "input"],
        ))
    tools.append(_tool(
        PRESS_KEY,
        "Press a key: return right after typing into a search or form field, to submit it; escape to close; tab "
        f"to move on; down or up in a list; space, pagedown or pageup to page through; {keys['find']} to find on "
        f"the page; {keys['address_bar']} for a browser's address bar; {keys['tab_1']} to {keys['tab_9']} or "
        f"{_TAB_BESIDE[platform]} for a browser's tabs. To go to a channel, conversation or file by name, use the "
        f"app's quick switcher rather than a sidebar: {keys['quick_switcher']} in Slack or Discord, "
        f"{keys['quick_open']} in VS Code; then type the name (its input) into the switcher's field and press return."
        + (f" In this browser: {BROWSER_SHORTCUTS['new_tab'][platform]} for a new tab, "
           f"{BROWSER_SHORTCUTS['close_tab'][platform]} to close the tab in front, {BROWSER_SHORTCUTS['back'][platform]} "
           f"to go back a page, {BROWSER_SHORTCUTS['forward'][platform]} forward." if browser else "")
        + (f" {NEXT_WINDOW[platform]} to go to the app's next window, when the objective needs one of its other "
           "windows (listed by title): press it again until that window is on screen."
           if windows and platform in NEXT_WINDOW else ""),
        {"key": {"type": "string", "enum": list(keys_for(platform, windows=bool(windows), browser=browser)), "description": "The key."}},
        ["key"],
    ))
    if controls:
        tools.append(_tool(
            SCROLL,
            "Scroll a list or area, when what the objective needs isn't visible yet.",
            {"target": target, "direction": {"type": "string", "enum": list(DIRECTIONS), "description": "Which way."}},
            ["target", "direction"],
        ))
    if tabs:
        tools.append(_tool(
            SWITCH_TAB,
            "Bring one of the browser's open tabs to the front: the one whose title fits the objective (the tab "
            "for their email, a document, a site).",
            {"tab": {
                "description": "The listed tab that fits the objective.",
                "oneOf": [{"const": tab_id(t), "description": tab_line(t)} for t in tabs],
            }},
            ["tab"],
        ))
    elif browser:
        tools.append(_tool(
            LIST_TABS,
            "List the browser's open tabs by title, when the objective needs a page that may be open in another "
            "tab and the tabs aren't listed yet.",
        ))
    if switch_apps:
        tools.append(_tool(
            SWITCH_APP,
            "Bring another app to the front and continue there: use when the objective needs an app other than "
            "the one in front (e.g. read Terminal, then go back to Chrome).",
            {"app": {
                "description": "The app the objective needs next.",
                "oneOf": [{"const": name, "description": f"the app {name}"} for name in switch_apps],
            }},
            ["app"],
        ))
    if "clipboard" in can:
        tools.append(_tool(
            COPY,
            "Copy to the clipboard: text you can see on screen, exactly as shown (text: an email or a line in the "
            "terminal's output, a page's address), or a listed field's whole text (target), or with neither, what "
            "is selected now.",
            {
                **({"target": target} if controls else {}),
                "text": {"type": "string", "description": "The exact text to copy, as it appears on screen."},
            },
            [],
        ))
        tools.append(_tool(
            PASTE,
            "Paste the clipboard: into a listed field (target), or with none, where the keyboard is (a terminal's "
            "prompt, the focused field).",
            {"target": target} if controls else {},
            [],
        ))
        tools.append(_tool(
            CLIPBOARD_TEXT,
            "Read what the person copied, as the named input \"clipboard\" for the next steps (you never see it): "
            "when the objective types or uses what they copied somewhere paste can't reach.",
        ))
    if reading:
        tools.append(_tool(
            READ,
            "The objective asks to read, check or catch up on something (unread messages, new emails, "
            "notifications, a page) and it is visible on screen now: read it out. Use this, not done, for those.",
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


#: A step line that typed into a field: ``2. type "Email": ok`` (``step_line``).
_TYPED = re.compile(r'^[0-9]+\. type "(.+)": ok$')


def _typed_labels(steps: list[str]) -> set[str]:
    """The labels of the fields the steps so far typed into, lowercased."""
    return {m.group(1).strip().lower() for s in steps if (m := _TYPED.match(s.strip()))}


def step_line(step: dict) -> str:
    """A step as the client's TaskState words it: ``2. click "Contacts": ok``."""
    label = f' "{step["target_label"]}"' if step.get("target_label") else ""
    return f"{step['n']}. {step['action']}{label}: {step.get('result') or 'ok'}"


def step_state(
    *, objective: str, app: str, window: str, candidates: list[dict], inputs: list[str], steps: list[str],
    tabs: list[dict] | None = None, apps: list[str] | None = None, windows: list[str] | None = None,
    can: frozenset[str] = frozenset(),
) -> dict:
    """What the step reads, as the client sends it (cowork
    lib/voice/computerNav.js ``stepState``): the objective, the app and
    window, its controls as ``<id>: <candidate_line>`` lines, the input names
    (never their text), the last steps as ``step_line``'s lines, and the
    app's other window titles (``other_windows``), when it has any."""
    typed = _typed_labels(steps)
    return {
        "objective": objective,
        "app": app,
        "window": window,
        # A field the steps so far typed into says so (ENG-5822 S4): the step
        # model aimed type back at it instead of the next empty field.
        "controls": [
            f"{c['id']}: {candidate_line(c)}"
            + (", typed in an earlier step" if (c.get("label") or "").strip().lower() in typed else "")
            for c in candidates
        ],
        "inputs": list(inputs),
        "last_steps": list(steps),
        **({"tabs": list(tabs)} if tabs else {}),
        **({"apps": list(apps)} if apps else {}),
        **({"other_windows": list(windows)} if windows else {}),
        **({"can": sorted(can)} if can else {}),
    }


# ── the computer helper's observe / act (ENG-5748 contract, v1.1) ───────
#
# The step loop runs on the computer helper's bridge (tests/fixtures/
# computer_contract): ``POST /observe`` gives the element table (``frame:
# false`` for the table alone), the step's state is built from it
# (``step_state_from_observe``), the decisions model picks the step (with the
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


def step_state_from_observe(
    *, objective: str, observe: dict, inputs: list[str], steps: list[str], tabs: list[dict] | None = None,
    apps: list[str] | None = None, can: frozenset[str] = frozenset(),
) -> dict:
    """``step_state`` for the helper's ``/observe`` answer: its app, and its
    element table ranked against the objective and the inputs' names."""
    elements = observe.get("elements") or {}
    app = elements.get("app") or (observe.get("frontmost") or {}).get("app") or ""
    return step_state(
        objective=objective, app=str(app), window="",
        candidates=candidates_from_observe(elements, " ".join([objective, *inputs])), inputs=inputs, steps=steps,
        tabs=tabs, apps=apps, windows=other_windows(elements.get("other_windows")), can=can,
    )


def act_request(
    name: str, arguments: dict, *, observe: dict, input_text: dict[str, str] | None = None, platform: str = DARWIN,
) -> dict | None:
    """The bridge's ``POST /act`` body for a step's call (*name*,
    *arguments*), against the frame and element table it was decided on:
    click is ``el_press``, type ``el_type``, press_key ``press``, scroll a
    ``scroll`` at the element's centre (the table's ``x``/``y``). A typed
    input's text is the client's: with *input_text* it is filled in
    (``text``), else the command names the input (``"input": <name>``) for
    the client to put its text in place. Type with no target (a client that
    ``can`` keyboard) is ``type``, where the keyboard is. None for done, read,
    ask_person, list_tabs, switch_tab, switch_app, copy, paste and
    clipboard_text, which the client does itself or act on nothing.
    A key is pressed only when it is one of *platform*'s (``keys_for``)."""
    frame, elements = observe.get("frame") or {}, observe.get("elements") or {}
    by_id = {f"c{i['n']}": i for i in elements.get("items") or [] if isinstance(i, dict) and isinstance(i.get("n"), int)}

    def element(key: str = "target") -> dict:
        if arguments.get(key) not in by_id:
            raise ValueError(f"{name}'s {key} isn't in the element table")
        return by_id[arguments[key]]

    if name == CLICK:
        command: dict = {"op": "el_press", "n": element()["n"]}
    elif name == TYPE:
        command = {"op": "el_type", "n": element()["n"]} if arguments.get("target") is not None else {"op": "type"}
        if input_text is not None:
            command["text"] = input_text[arguments["input"]]
        else:
            command["input"] = arguments["input"]
    elif name == PRESS_KEY:
        # A browser's tab keys (close_tab among them) only in a browser: elsewhere cmd+w closes a window.
        if arguments.get("key") not in keys_for(platform, windows=True, browser=is_browser(str(elements.get("app") or ""))):
            raise ValueError("press_key's key isn't an allowed key")
        command = {"op": "press", "keys": [_HELPER_KEY.get(k, k) for k in arguments["key"].split("+")]}
    elif name == SCROLL:
        item = element()
        dy = SCROLL_POINTS if arguments.get("direction") == "down" else -SCROLL_POINTS
        command = {"op": "scroll", "x": item["x"], "y": item["y"], "dx": 0, "dy": dy}
    else:
        return None
    return {"frame_seq": frame.get("seq"), "table_id": elements.get("table_id"), "commands": [command]}


def observe_step_state(state: dict) -> tuple[dict, dict]:
    """A voice_step request's ``{observe, objective, inputs, last_steps, tabs?, apps?}``
    as the step state (``step_state_from_observe``) and the observe answer
    its steps act on. Raises ToolSchemaError on another shape."""
    observe = state.get("observe")
    if not isinstance(observe, dict) or not isinstance(observe.get("elements") or {}, dict):
        raise ToolSchemaError("state.observe is the helper's /observe answer")
    if not isinstance(state.get("objective"), str) or not state["objective"].strip():
        raise ToolSchemaError("state.objective is the task's objective")
    inputs = step_inputs(state.get("inputs"))
    steps = _strings(state.get("last_steps"), "last_steps", most=MAX_STEP_LINES, longest=MAX_STEP_LINE_CHARS)
    built = step_state_from_observe(
        objective=state["objective"], observe=observe, inputs=inputs, steps=steps, tabs=clean_tabs(state.get("tabs")),
        apps=_apps(state), can=step_can(state.get("can")),
    )
    return built, observe


#: The apps a step state may list, at most, and each name's length (as open_app's installed_apps).
MAX_STEP_APPS = 400
MAX_STEP_APP_CHARS = 120


def _apps(state: dict) -> list[str]:
    """A step state's ``apps``: the client's running or installed apps
    (ENG-5822), the list open_app takes. Raises ToolSchemaError on another shape."""
    return _strings(state.get("apps"), "apps", most=MAX_STEP_APPS, longest=MAX_STEP_APP_CHARS)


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
    inputs = step_inputs(state.get("inputs"))
    _strings(state.get("last_steps"), "last_steps", most=MAX_STEP_LINES, longest=MAX_STEP_LINE_CHARS)
    return controls, inputs


def tools_for(purpose: str, state: Any, *, platform: str = DARWIN) -> list[dict]:
    """*purpose*'s tools, built from its *state*, for *platform*'s computer.
    Raises ToolSchemaError on a state that isn't the purpose's shape."""
    if not isinstance(state, dict):
        raise ToolSchemaError(f"a {purpose} state is a JSON object")
    if purpose == VOICE_STEP:
        if state.get("tabs") is not None and not isinstance(state["tabs"], list):
            raise ToolSchemaError("state.tabs is a list of {window, tab, title, active?}")
        return step_tools(
            *_step_controls(state), tabs=clean_tabs(state.get("tabs")), browser=is_browser(str(state.get("app") or "")),
            reading=reads_content(state["objective"]), platform=platform,
            switch_apps=switch_targets(state["objective"], str(state.get("app") or ""), _apps(state)),
            windows=other_windows(state.get("other_windows")), can=step_can(state.get("can")),
        )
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


def route_state(
    *, request: str, recent: list[str], screen: str, task: dict | None = None, earlier: list[str] | None = None,
    open_apps: list[str] | None = None,
) -> dict:
    """The route question's state: the person's latest request, the call's
    last turns before it (oldest first), the screen (the client's snapshot),
    the running computer task, if any, and the computer tasks that finished
    earlier (*earlier*, newest first, ``voice_memory.earlier_tasks``), and
    the apps running on their computer (*open_apps*, front first)."""
    state = {
        "the person's request": request[:MAX_UTTERANCE_CHARS],
        "the call so far, oldest first": [line[:MAX_UTTERANCE_CHARS] for line in recent[-MAX_ROUTE_RECENT:]] or ["nothing yet"],
        "on screen": screen[:MAX_ROUTE_SCREEN_CHARS],
    }
    if task:
        state["the computer task running now"] = json.dumps(task, ensure_ascii=False)[:MAX_TASK_STATE_CHARS]
    if earlier:
        state["computer tasks that finished earlier, newest first"] = list(earlier)
    if open_apps:
        state["apps open on their computer, front first"] = list(open_apps)
    return state


#: The step line the client leads with where the person was looking (cowork #2086's attention).
ATTENTION_LEAD = "Attention: "


def model_state(purpose: str, state: dict) -> dict:
    """The state as the decisions model reads it, from the client's
    (``step_state``'s shape): the step's fields under
    names that say what they are. The client's shape stays the API."""
    if purpose != VOICE_STEP:
        return state
    where = " - ".join(str(x) for x in (state.get("app"), state.get("window")) if x)
    # The client leads the steps with where the person was looking as they asked (cowork #2086):
    # "this", "here" and "them" mean what it names.
    steps = [str(s) for s in state.get("last_steps") or []]
    looking = [s[len(ATTENTION_LEAD):] for s in steps if s.startswith(ATTENTION_LEAD)][:1]
    steps = [s for s in steps if not s.startswith(ATTENTION_LEAD)]
    return {
        "objective": state.get("objective", ""),
        **({"where the person was looking as they asked (what \"this\", \"here\", \"them\" mean)": looking[0]} if looking else {}),
        "screen": where,
        "controls on screen": state.get("controls") or [],
        "text the app can type, by name (the text itself is never shown)": step_inputs(state.get("inputs")),
        "steps so far, oldest first": steps or ["none yet"],
        **({"the browser's open tabs": [tab_line(t) for t in clean_tabs(state["tabs"])]} if state.get("tabs") else {}),
        **({f"other {state.get('app') or 'app'} windows (not on screen)": "; ".join(windows)}
           if (windows := other_windows(state.get("other_windows"))) else {}),
    }


#: What a step's instructions add when switch_app is offered (ENG-5822).
MOVES_BETWEEN_APPS = (
    " A task may move between apps: \"the terminal\", \"my browser\" and the like name apps, and an objective "
    "that needs an app other than the one on screen switches to it first."
)


def router_options(purpose: str, model: str = "", tools: list[dict] | None = None) -> dict[str, Any]:
    """The tool router's options for *purpose* on *model*: its threshold,
    ``__tool`` instructions and ``none`` description (as the server and the
    eval ask it). A step whose *tools* offer switch_app is told that a
    task may move between apps; any other step reads as before."""
    options = {"threshold": threshold_for(purpose, model), **WORDING.get(purpose, {})}
    if purpose == VOICE_STEP and any(t["function"]["name"] == SWITCH_APP for t in tools or ()):
        options["instructions"] += MOVES_BETWEEN_APPS
    return options
