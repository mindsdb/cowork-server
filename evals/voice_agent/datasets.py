"""The voice agent eval's datasets (ENG-5770).

**Intent set** (``datasets/intent.jsonl``): one labelled utterance per line,
in its call context::

    {"id": "i001", "utterance": "Stop.", "recent": ["earlier words", ...],
     "task": "<a key of datasets/tasks.json, or null: no computer task>",
     "expect": {"tool": "<an intent tool, or none>", "args": {...}},
     "accept": ["<tools also counted right>"], "ambiguous": true, "note": "..."}

``expect.tool`` is one of ``voice_tools.INTENT_TOOLS``'s names or ``none``.
``args`` are checked where they are a choice or a yes/no (confirm's ``yes``);
free text (``text``) is recorded, not graded.

**Step set** (``datasets/steps/*.jsonl``): the desktop client's recordings
(cowork, ``COWORK_VOICE_RECORD_DIR``), one executor step per line, format
``voice_agent.step/1``::

    {"format": "voice_agent.step/1", "episode": "ct_...", "n": 2, "source": "app|pane",
     "app": "zoom.us", "window": "Zoom",
     "objective": {"text": "...", "version": 1, "inputs": ["contact"]},   # names only
     "history": ["1. click \"Contacts\": ok"],
     "candidates": [{"id": "c1", "role": "AXSearchField", "label": "Search", "value": "",
                     "enabled": true, "focused": false, "path": "Top"}],    # <= 25
     "tools": ["click", ...], "frame": null,
     "chosen": {"name": "type", "arguments": {...}, "p": 0.93},           # live pick, or null
     "expected": {"name": "type", "arguments": {"target": "c1", "input": "contact"}},
     "accept": ["<other tool names also right>"],                        # optional, tool only
     "also_right": [{"name": "click", "arguments": {"target": "c23"}}],  # optional, exact calls
     "note": "why the alternatives are right",                           # optional
     "model": "jev-latest", "ms": 412, "recorded_at": "..."}

Only labelled steps (``expected`` set by a person) are cases. The state is
rebuilt with ``voice_tools.step_state`` (``history`` as ``last_steps``) and
the tools by the server, ``voice_tools.tools_for("voice_step", state)``, as
``POST /decide`` builds them. ``"synthetic": true`` lines are hand-written,
left out of reported numbers. ``"platform": "win32"`` (ENG-5822) is a step on
a PC: its tools offer the PC's keys (``voice_tools.keys_for``); a row
without it is a Mac's.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cowork.services import computer_platform, voice_tools

HERE = Path(__file__).parent / "datasets"
INTENT_CHOICES = voice_tools.INTENT_NAMES | {voice_tools.NONE}
MAX_CANDIDATES = 25


class DatasetError(ValueError):
    pass


@dataclass(frozen=True)
class IntentCase:
    id: str
    utterance: str
    recent: list[str]
    task: dict | None
    tool: str
    args: dict[str, Any]
    accept: frozenset[str]
    ambiguous: bool
    #: The apps running, front first (ENG-5822): a client that lists them is offered switch_to.
    apps: tuple[str, ...] = ()
    purpose = voice_tools.VOICE_INTENT

    def state(self) -> dict:
        return voice_tools.intent_state(utterance=self.utterance, recent=self.recent, task=self.task, apps=list(self.apps))


@dataclass(frozen=True)
class StepCase:
    id: str
    episode: str
    synthetic: bool
    objective: str
    app: str
    window: str
    candidates: list[dict]
    inputs: list[str]
    history: list[str]
    tool: str
    args: dict[str, Any]
    accept: frozenset[str] = field(default_factory=frozenset)
    #: Other exactly right calls, ``{name, arguments}``: right when the pick
    #: is one of them, tool and arguments.
    also_right: tuple[dict, ...] = ()
    #: A step/2 row's observe answer (redacted, no picture): the state is
    #: built from it with the server's own ranking and cut, as POST /decide
    #: builds it (``step_state_from_observe``).
    observe: dict | None = None
    #: The computer the step ran on (ENG-5822): its press_key keys.
    platform: str = computer_platform.DARWIN
    #: The apps the client listed (ENG-5822): what switch_app may bring to the front.
    apps: tuple[str, ...] = ()
    #: The front app's other window titles (contract v1.7 ``other_windows``).
    windows: tuple[str, ...] = ()
    purpose = voice_tools.VOICE_STEP

    def state(self) -> dict:
        if self.observe is not None:
            return voice_tools.step_state_from_observe(
                objective=self.objective, observe=self.observe, inputs=self.inputs, steps=self.history,
                apps=list(self.apps),
            )
        return voice_tools.step_state(
            objective=self.objective, app=self.app, window=self.window, candidates=self.candidates,
            inputs=self.inputs, steps=self.history, apps=list(self.apps), windows=list(self.windows),
        )

    @property
    def labelled(self) -> int:
        return sum(1 for c in self.candidates if (c.get("label") or "").strip())

    @property
    def ambiguous(self) -> bool:
        return len(self.accept) > 1


#: The client's capability sets a route case runs with: the web app offers
#: no desktop tools, the Mac app all three.
CAPABILITY_SETS = {"web": (), "desktop": ("open_app", "call_contact", "show_cowork", "operate_computer"),
                   # Desktop voice v2: also the look and the app's widget tools (route_desktop_v2.jsonl).
                   "desktop_v2": ("open_app", "call_contact", "show_cowork", "operate_computer", "look_at_screen",
                                  "widget_show", "widget_close", "widget_move", "widget_change", "widget_set")}


@dataclass(frozen=True)
class RouteCase:
    """A voice request for the route question (``voice_operator.decide``):
    the operator's own tools for its capability set, over its screen."""

    id: str
    capabilities: str
    screen: str
    recent: list[str]
    utterance: str
    tool: str
    args: dict[str, Any]
    accept: frozenset[str]
    ambiguous: bool
    task: dict | None = None
    #: The apps running on the computer, front first (the screen's ``running``, ENG-5822).
    open_apps: tuple[str, ...] = ()
    purpose = voice_tools.VOICE_ROUTE

    @property
    def app(self) -> str:
        return self.capabilities

    def messages(self) -> list[dict]:
        """The call's history as the client sends it: earlier turns, then the request."""
        turns = []
        for line in self.recent:
            who, _, text = line.partition(": ")
            turns.append({"role": "user" if who == "person" else "assistant", "content": text})
        return [*turns, {"role": "user", "content": self.utterance}]


def load_routes(path: Path | None = None) -> list[RouteCase]:
    from cowork.services import voice_operator

    known = {t["function"]["name"] for t in voice_operator.offered_tools(
        list({c for caps in CAPABILITY_SETS.values() for c in caps}))} | {"none"}
    cases: list[RouteCase] = []
    seen: set[str] = set()
    for n, line in enumerate((path or HERE / "route.jsonl").read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        where = f"route.jsonl:{n}"
        if row["id"] in seen:
            raise DatasetError(f"{where}: duplicate id {row['id']}")
        seen.add(row["id"])
        accept = frozenset(row.get("accept") or ()) | {row["tool"]}
        if not accept <= known:
            raise DatasetError(f"{where}: unknown tool in {sorted(accept - known)}")
        if row["capabilities"] not in CAPABILITY_SETS:
            raise DatasetError(f"{where}: capabilities is one of {sorted(CAPABILITY_SETS)}")
        offered = {t["function"]["name"] for t in voice_operator.offered_tools(list(CAPABILITY_SETS[row["capabilities"]]))}
        if row["tool"] not in offered | {"none"}:
            raise DatasetError(f"{where}: {row['tool']} isn't offered on {row['capabilities']}")
        cases.append(RouteCase(
            id=row["id"], capabilities=row["capabilities"], screen=row["screen_text"], recent=list(row.get("recent") or ()),
            utterance=row["utterance"], tool=row["tool"], args=row.get("args") or {}, accept=accept,
            ambiguous=bool(row.get("ambiguous")), task=row.get("task"), open_apps=tuple(row.get("open_apps") or ()),
        ))
    return cases


def load_intents(path: Path | None = None, tasks_path: Path | None = None) -> list[IntentCase]:
    tasks = json.loads((tasks_path or HERE / "tasks.json").read_text())
    cases: list[IntentCase] = []
    seen: set[str] = set()
    for n, line in enumerate((path or HERE / "intent.jsonl").read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        where = f"intent.jsonl:{n}"
        if row["id"] in seen:
            raise DatasetError(f"{where}: duplicate id {row['id']}")
        seen.add(row["id"])
        tool = row["expect"]["tool"]
        accept = frozenset(row.get("accept") or ()) | {tool}
        if not accept <= INTENT_CHOICES:
            raise DatasetError(f"{where}: unknown tool in {sorted(accept)}")
        if row.get("task") is not None and row["task"] not in tasks:
            raise DatasetError(f"{where}: unknown task {row['task']!r}")
        cases.append(IntentCase(
            id=row["id"], utterance=row["utterance"], recent=list(row.get("recent") or ()),
            task=tasks[row["task"]] if row.get("task") else None, tool=tool, args=row["expect"].get("args") or {},
            accept=accept, ambiguous=bool(row.get("ambiguous")), apps=tuple(row.get("apps") or ()),
        ))
    return cases


STEP_FORMAT = "voice_agent.step/1"
#: The recorder's rows with the step's raw observe answer (cowork scripts/voice-eval/record-steps.ts).
STEP_FORMAT_OBSERVE = "voice_agent.step/2"
STEP_FORMATS = frozenset({STEP_FORMAT, STEP_FORMAT_OBSERVE})


def load_steps(directory: Path | None = None, *, include_synthetic: bool = False) -> list[StepCase]:
    cases: list[StepCase] = []
    seen: set[str] = set()
    for path in sorted((directory or HERE / "steps").glob("*.jsonl")):
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            where = f"{path.name}:{n}"
            if row.get("format") not in STEP_FORMATS:
                raise DatasetError(f"{where}: format isn't one of {sorted(STEP_FORMATS)}")
            observe = row.get("observe") if row["format"] == STEP_FORMAT_OBSERVE else None
            if row["format"] == STEP_FORMAT_OBSERVE and not isinstance(observe, dict):
                raise DatasetError(f"{where}: a {STEP_FORMAT_OBSERVE} row carries its observe answer")
            if row.get("expected") is None or (row.get("synthetic") and not include_synthetic):
                continue
            case_id = f"{row['episode']}#{row['n']}"
            if case_id in seen:
                raise DatasetError(f"{where}: {case_id} twice")
            seen.add(case_id)
            candidates = row.get("candidates") or []
            if observe is None and len(candidates) > MAX_CANDIDATES:
                raise DatasetError(f"{where}: more than {MAX_CANDIDATES} candidates")
            ids = [c.get("id") for c in candidates]
            if observe is not None:
                # Any control of the table: the server's cut may leave the
                # labelled target out, which the eval counts as a miss.
                ids = [f"c{i['n']}" for i in (observe.get("elements") or {}).get("items") or [] if isinstance(i, dict) and "n" in i]
            case = StepCase(
                id=case_id, episode=row["episode"], synthetic=bool(row.get("synthetic")),
                objective=row["objective"]["text"], app=row.get("app") or "", window=row.get("window") or "",
                candidates=candidates, inputs=list(row["objective"].get("inputs") or ()),
                history=list(row.get("history") or ()), tool=row["expected"]["name"],
                args=row["expected"].get("arguments") or {},
                accept=frozenset(row.get("accept") or ()) | {row["expected"]["name"]},
                also_right=tuple(
                    {"name": c["name"], "arguments": dict(c.get("arguments") or {})} for c in row.get("also_right") or ()
                ),
                observe=observe, platform=row.get("platform") or computer_platform.DARWIN,
                apps=tuple(row.get("apps") or ()), windows=tuple(row.get("other_windows") or ()),
            )
            if case.platform not in computer_platform.PLATFORMS:
                raise DatasetError(f"{where}: platform isn't one of {sorted(computer_platform.PLATFORMS)}")
            try:
                tools = {t["function"]["name"] for t in voice_tools.tools_for(case.purpose, case.state(), platform=case.platform)}
            except ValueError as exc:
                raise DatasetError(f"{where}: {exc}") from None
            if not case.accept <= tools | {voice_tools.NONE}:
                raise DatasetError(f"{where}: {sorted(case.accept)} aren't all among this step's tools {sorted(tools)}")
            for call in ({"name": case.tool, "arguments": case.args}, *case.also_right):
                if call["name"] not in tools | {voice_tools.NONE}:
                    raise DatasetError(f"{where}: {call['name']!r} isn't one of this step's tools {sorted(tools)}")
                key = call["arguments"].get("key")
                if call["name"] == voice_tools.PRESS_KEY and key not in voice_tools.keys_for(
                    case.platform, windows=bool(case.windows),
                ):
                    raise DatasetError(f"{where}: key {key!r} isn't one of a {case.platform} step's keys")
                app = call["arguments"].get("app")
                if call["name"] == voice_tools.SWITCH_APP and app not in voice_tools.switch_targets(
                    case.objective, case.state()["app"], list(case.apps),
                ):
                    raise DatasetError(f"{where}: switch_app's app {app!r} isn't one it offers")
                target = call["arguments"].get("target")
                if target is not None and target not in ids:
                    raise DatasetError(f"{where}: target {target!r} isn't a candidate")
            cases.append(case)
    return cases
