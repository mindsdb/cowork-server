"""Both ways for the three gates a work item's kind of work decides, cell by cell, through the routes desktop calls
and the MCP tool an agent calls.

- The hand-off: the agent's ``step_done`` over MCP, the window's gate route, the person's answers to the sign-off
  and to an ended agent's card, and ``step_done`` once the work item is closed, or closed and reopened.
- The go check: a first start from the Start request on each harness, a hand-off's go after the person changes the
  kind, whole flows of a work item with a kind from its Start, and a go after the person drops, closes or reopens
  the work item.
- The kind PATCH: the person's Change (``PATCH /work-items/{id}``) on a draft, a started, an advanced, a closed and
  a reopened work item.

A cell (``KindGateCell``) is one gated action on a fresh work item of its own, with the steps that lead to it. Its
outcome (``KindGateOutcome``) is each step's answer, up to the first step that refuses, and then the state that
matters: the work item's kind and whether it is fixed, and every ask on the work item with its agent and kind. A
cell's id never names a session, an ask or a work item, and its texts name the work item by placeholders, so a
capture holds each outcome as it was otherwise.

The module imports only what 73dd01a8174d had, so the same cells run at the base and at the head. The window's
Close, Drop and Reopen (``Trace.lifecycle``) run through their routes at both commits. Where no route reaches a
cell's starting state at the base, the cell writes it to the store at both commits (``reach`` says which commit's
routes reach it):

- ``running`` (tests/factory/test_handoffs.py) starts an agent with ``create_work_item`` and ``start_work_item``,
  at any flow step and with any kind or none. A work item started with a kind has it fixed, at both commits.
- ``Trace.draft`` makes a draft with ``create_work_item``, which no route calls at either commit: the Start request
  makes the work item and its first start in one write.
- ``Trace.running`` and ``Trace.draft`` make a Fix my PR work item (``pr_fix``) with no kind and then write the
  kind, fixed, and its PR's head branch, as the Start request leaves one. Only that Start makes one, once GitHub
  says the linked PR is the user's own, and the harness has no GitHub, so ``reach`` counts no ``pr_fix`` work item
  as reached: its Start request refuses ``pr_link_missing`` at both commits.
- ``Trace.store_pick`` writes an agent's pick of the kind that isn't fixed yet, as the head's Start work leaves it
  with its sign-off. The base's ``step_done`` takes no ``work_kind``, so the pick can't arrive there over MCP.
- ``Trace.advance`` starts the agent after Start work with ``launch_work_item_in_transaction(advance=True)``, the
  write both real callers make, as tests/factory/test_no_kind_start.py does. It passes the clicked mode only where
  the function takes one, as the base's does.
- A Codex · MindsHub go binds with ``use_go_in_transaction``, as ``engine_launch.launch_engine`` does before its
  engine's task starts.

test_kind_gates_both_ways.py runs every cell at the head and diffs it with the fixture
fixtures/kind_gates_73dd01a81.json, which the same module captured in an export of 73dd01a8174d: run there as a test
file, with KIND_GATES_BOTH_WAYS_CAPTURE naming the fixture's path and KIND_GATES_BOTH_WAYS_COMMIT the commit,
``test_capture_kind_gates`` runs every cell and writes the fixture once all three gates ran. The fixture is compact
(``KindGatesColumn``): each text, run of steps and end state once, and each cell by its places in them.
"""

import inspect
import json
import os
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, get_args
from uuid import uuid4

import httpx
import pytest
from pydantic import BaseModel, ConfigDict
from sqlmodel import col, select

import cowork
from cowork.capability_tokens import SessionScope, mint
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH, GoCheckAnswer, GoCheckRequest, StartHarness
from cowork.factory.handoffs import StepDoneInput
from cowork.factory.launches import GoRefused, use_go_in_transaction
from cowork.factory.models import AskRow, FactoryWorkItemRow
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.work_item_contracts import (
    PR_FIX,
    FlowAgent,
    WorkItemCreate,
    WorkItemState,
    WorkKind,
    short_work_item_id,
)
from cowork.factory.work_items import create_work_item, get_work_item, launch_work_item_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box as start_box
from tests.factory.test_codex_tab import CODEX_START_PICK, codex_check
from tests.factory.test_handoff_answers import _spawn
from tests.factory.test_handoffs import end_event, running
from tests.factory.test_launch_go import OWNER, check
from tests.factory.test_start_box import PICK, START

# The fixtures a run takes: the agent's MCP client, and the window's API client with the signed-in account.
caller = mcp.caller
api = start_box.api

Gate = Literal["hand_off", "kind_patch", "go"]
GATES: tuple[Gate, ...] = get_args(Gate)
#: The agents that run on a work item; the coordinator runs on none, so ``step_done`` refuses it before any kind.
WorkItemAgent = Literal["start_work", "build", "review", "debug", "answer", "pr_review"]
WORK_ITEM_AGENTS: tuple[WorkItemAgent, ...] = get_args(WorkItemAgent)
#: Every kind of work, and every kind Start work may pick: all but PR review and Fix my PR, whose flows have no
#: Start work.
KINDS: tuple[WorkKind, ...] = get_args(WorkKind)
PICKABLE: tuple[WorkKind, ...] = tuple(kind for kind in KINDS if kind not in ("pr_review", PR_FIX))
#: Each kind's agents in order, written out so that no cell reads the code under test.
FLOWS: dict[WorkKind, tuple[FlowAgent, ...]] = {
    kind: ("pr_review",) if kind == "pr_review" else ("review",) if kind == PR_FIX
    else ("start_work", "answer") if kind == "general"
    else ("start_work", "debug" if kind == "debug" else "build", "review")
    for kind in KINDS
}
#: The agents whose Start needs a branch first, which this harness never makes, so their cards are left waiting.
CODE_FIRST: frozenset[FlowAgent] = frozenset({"build", "debug"})
#: The PR head branch a Fix my PR work item takes, as its Start leaves it.
PR_HEAD = "fix-login-flake"
#: The picks a Start request sends on each harness.
START_PICKS: dict[StartHarness, dict] = {
    "claude_code": PICK, "codex_tab": CODEX_START_PICK,
    "codex_engine": {"model": None, "effort": "high", "ultracode": False, "harness": "codex_engine"},
}
#: Which commits' routes reach a cell's starting state; the rest of it is written to the store.
Reach = Literal["both", "head", "neither"]
#: The kind a PATCH sends, ``"null"`` for JSON null, or None for a PATCH of the title alone.
PatchValue = WorkKind | Literal["null"] | None
#: The window's moves on a work item's lifecycle, each a route of its own.
LifecycleAction = Literal["done", "drop", "reopen"]

TITLE = "Retry the sync job once when the login test flakes"
RETITLED = "Retry the sync job when the login test flakes"
DRAFT = "Retry the sync job once, and add a test that fails without the retry."
REVISED = "Retry the sync job once, log the retry, and add a test that fails without it."
HAND_OFF = "Ready for the next agent."
NOTE = "Name the job the retry wraps."
#: The capture's settings: the fixture's path, and the commit the run is at.
CAPTURE_PATH_VAR = "KIND_GATES_BOTH_WAYS_CAPTURE"
CAPTURE_COMMIT_VAR = "KIND_GATES_BOTH_WAYS_COMMIT"


class KindGateCell(BaseModel):
    """One gated action: its gate and scenario, the harness the agent runs on, the agent that calls (the hand-off
    only), the work item's kind before the action, and the kind the action sends."""

    model_config = ConfigDict(frozen=True)

    gate: Gate
    scenario: str
    harness: StartHarness = "claude_code"
    agent: FlowAgent | None = None
    kind: WorkKind | None = None
    value: PatchValue = None


class StepResult(BaseModel):
    """One step's answer. ``code`` is None when the step was accepted."""

    model_config = ConfigDict(frozen=True)

    step: str
    #: A route's HTTP status; None for an MCP call, an engine's go, or a crash.
    status: int | None = None
    code: str | None = None
    #: The hint an MCP refusal gives the agent.
    hint: str | None = None
    #: The start line a go answered.
    start_line: str | None = None


class ItemState(BaseModel):
    model_config = ConfigDict(frozen=True)

    state: WorkItemState
    flow_step: FlowAgent | None = None
    work_kind: WorkKind | None = None
    work_kind_fixed: bool = False


class AskState(BaseModel):
    """One ask on the work item, oldest opening first."""

    model_config = ConfigDict(frozen=True)

    ask: str
    #: The hand-off's kind (next, ended, final, sign_off), or None for the first start.
    handoff: str | None = None
    #: The agent and kind the ask's proposal offers; None for an ask with no proposal, like an ended agent's card.
    agent: FlowAgent | None = None
    work_kind: WorkKind | None = None
    state: str
    decision: str | None = None


class KindGateOutcome(BaseModel):
    model_config = ConfigDict(frozen=True)

    #: Every step was accepted.
    accepted: bool
    steps: list[StepResult]
    #: None when no work item came to exist, as when the Start request is refused.
    item: ItemState | None = None
    asks: list[AskState] = []


class KindGateRecord(BaseModel):
    cell: KindGateCell
    outcome: KindGateOutcome


def cell_id(cell: KindGateCell) -> str:
    value = "title" if cell.gate == "kind_patch" and cell.value is None else cell.value or "-"
    return ":".join((cell.gate, cell.scenario, cell.harness, cell.agent or "-", cell.kind or "none", value))


# The fixture: compact, with every outcome a test compares.


class StoredStep(BaseModel):
    """A step as the fixture holds it, with its hint and start line by their places in the fixture's texts."""

    model_config = ConfigDict(frozen=True)

    step: str
    status: int | None = None
    code: str | None = None
    hint: int | None = None
    start_line: int | None = None


class StoredState(BaseModel):
    """The state a cell ended in: its work item and the work item's asks."""

    model_config = ConfigDict(frozen=True)

    item: ItemState | None = None
    asks: list[AskState] = []


class KindGatesColumn(BaseModel):
    """A fixture: the commit its cells ran at, each hint and start line once (``texts``), each distinct run of steps
    once (``steps``), each distinct end state once (``states``), and each cell under its gate and scenario and then
    the rest of its id. A cell holds its places in ``steps`` and ``states``; its outcome is accepted when no step
    refused, as ``Trace.outcome`` decides."""

    commit: str
    texts: list[str]
    steps: list[list[StoredStep]]
    states: list[StoredState]
    cells: dict[str, dict[str, tuple[int, int]]]

    @classmethod
    def of(cls, *, commit: str, records: list[KindGateRecord]) -> "KindGatesColumn":
        texts: dict[str, int] = {}
        steps: dict[str, int] = {}
        states: dict[str, int] = {}
        stored_steps: list[list[StoredStep]] = []
        stored_states: list[StoredState] = []
        cells: dict[str, dict[str, tuple[int, int]]] = {}

        def text(value: str | None) -> int | None:
            return None if value is None else texts.setdefault(value, len(texts))

        for record in records:
            run = [StoredStep(step=step.step, status=step.status, code=step.code, hint=text(step.hint),
                              start_line=text(step.start_line)) for step in record.outcome.steps]
            state = StoredState(item=record.outcome.item, asks=record.outcome.asks)
            if (run_key := _run_json(run)) not in steps:
                steps[run_key] = len(stored_steps)
                stored_steps.append(run)
            if (state_key := state.model_dump_json(exclude_defaults=True)) not in states:
                states[state_key] = len(stored_states)
                stored_states.append(state)
            gate, scenario, rest = cell_id(record.cell).split(":", 2)
            cells.setdefault(f"{gate}:{scenario}", {})[rest] = (steps[run_key], states[state_key])
        return cls(commit=commit, texts=list(texts), steps=stored_steps, states=stored_states, cells=cells)

    def by_cell(self) -> dict[str, KindGateOutcome]:
        """Each cell's outcome by its id, with its texts in place."""
        def text(place: int | None) -> str | None:
            return None if place is None else self.texts[place]

        runs = [[StepResult(step=step.step, status=step.status, code=step.code, hint=text(step.hint),
                            start_line=text(step.start_line)) for step in run] for run in self.steps]
        return {
            f"{group}:{rest}": KindGateOutcome(
                accepted=all(step.code is None for step in runs[run]), steps=runs[run],
                item=self.states[state].item, asks=self.states[state].asks,
            )
            for group, cells in self.cells.items() for rest, (run, state) in cells.items()
        }

    def dump(self) -> str:
        """The fixture's JSON with one line for each text, run of steps, end state and cell, so a recapture's diff
        reads line by line."""
        def block(entries: list[str], indent: str) -> str:
            return ",\n".join(indent + entry for entry in entries)

        groups = []
        for group, cells in self.cells.items():
            rows = block([f"{json.dumps(rest)}: [{run}, {state}]" for rest, (run, state) in cells.items()], "   ")
            groups.append(f"{json.dumps(group)}: {{\n{rows}\n  }}")
        texts = block([json.dumps(text) for text in self.texts], "  ")
        steps = block([_run_json(run) for run in self.steps], "  ")
        states = block([state.model_dump_json(exclude_defaults=True) for state in self.states], "  ")
        return (f'{{\n "commit": {json.dumps(self.commit)},\n "texts": [\n{texts}\n ],\n'
                f' "steps": [\n{steps}\n ],\n "states": [\n{states}\n ],\n'
                f' "cells": {{\n{block(groups, "  ")}\n }}\n}}\n')


def _run_json(run: list[StoredStep]) -> str:
    return json.dumps([step.model_dump(exclude_defaults=True) for step in run], separators=(",", ":"))


def _after(kind: WorkKind, agent: FlowAgent) -> FlowAgent | None:
    """The agent after ``agent`` in ``kind``'s flow; None after the last, or for an agent outside the flow."""
    flow = FLOWS[kind]
    if agent not in flow or flow.index(agent) + 1 == len(flow):
        return None
    return flow[flow.index(agent) + 1]


def other_kind(kind: WorkKind | None) -> WorkKind:
    """Another kind Start work may pick, with another next agent where the kind has one."""
    return "general" if kind != "general" else "small_fix"


def lifecycle_actions(scenario: str) -> tuple[LifecycleAction, ...]:
    """The window's moves in a scenario, in order. A ``closed_`` or ``reopened_`` hand-off or PATCH state makes them
    before its gated action: Drop for a draft, which can't be closed, Close for a started work item, and then Reopen
    for a reopened one. A go scenario names its own (``GO_MOVES``)."""
    if scenario in GO_MOVES:
        return GO_MOVES[scenario]
    if not scenario.startswith(("closed_", "reopened_")):
        return ()
    close: LifecycleAction = "drop" if "draft" in scenario else "done"
    return (close,) if scenario.startswith("closed_") else (close, "reopen")


#: The agents a work item reaches through the routes: each kind's flow, and Start work on no kind at the head. Fix my
#: PR's Review needs a PR the user opened, which ``reach`` counts as reached by neither commit here.
REACHED: tuple[tuple[WorkKind | None, WorkItemAgent], ...] = (
    (None, "start_work"), *((kind, agent) for kind in KINDS for agent in FLOWS[kind]),
)

# The hand-off. ``next`` names the agent after the caller in the flow of the work item's kind, or of the kind the
# call sends when it has none, or of a feature, which the base runs a work item with no kind as.
STEP_DONE_SHAPES = (
    "sign_off", "sign_off_kind", "sign_off_same_kind", "sign_off_pr_review", "sign_off_pr_fix", "sign_off_next",
    "sign_off_next_kind", "next", "next_kind", "progress", "progress_kind",
)
#: The window's ways to a hand-off: its gate route, opening the next agent's card or a sign-off the agent fills, and
#: Start or Run again on an ended agent's card.
WINDOW_HAND_OFFS = ("window_next", "window_sign_off", "ended_start", "ended_rerun")
#: An agent's ``step_done`` once the person closed its work item, and once they closed and reopened it.
LIFECYCLE_HAND_OFFS = tuple(f"{moves}_{shape}" for moves in ("closed", "reopened")
                            for shape in ("sign_off", "sign_off_kind", "next"))


def _picks(shape: str, kind: WorkKind | None, agent: FlowAgent) -> tuple[WorkKind | None, ...]:
    """The kinds a ``step_done`` of ``shape`` sends, one cell each."""
    if shape == "sign_off_kind" and kind is None and agent == "start_work":
        # Start work's own pick on a work item with no kind: each kind it may pick.
        return PICKABLE
    if shape == "sign_off_same_kind":
        return (kind,) if kind not in (None, "pr_review", PR_FIX) else ()
    if shape == "sign_off_pr_review":
        return ("pr_review",)
    if shape == "sign_off_pr_fix":
        return (PR_FIX,)
    return (other_kind(kind),) if shape.endswith("_kind") else (None,)


def _shape(scenario: str) -> str:
    """The ``step_done`` shape of a hand-off scenario, less the lifecycle moves before it."""
    return scenario.split("_", 1)[1] if lifecycle_actions(scenario) else scenario


def _hand_off_cells() -> Iterator[KindGateCell]:
    for kind in (None, *KINDS):
        for agent in WORK_ITEM_AGENTS:
            for shape in STEP_DONE_SHAPES:
                for pick in _picks(shape, kind, agent):
                    yield KindGateCell(gate="hand_off", scenario=shape, agent=agent, kind=kind, value=pick)
    # Codex · MindsHub, for the agents whose hand-off reads the harness, where the routes reach them.
    for kind, agent in REACHED:
        if agent in ("start_work", "build", "debug"):
            for shape in STEP_DONE_SHAPES:
                for pick in _picks(shape, kind, agent):
                    yield KindGateCell(gate="hand_off", scenario=shape, harness="codex_engine", agent=agent, kind=kind,
                                       value=pick)
    for kind, agent in REACHED:
        for scenario in WINDOW_HAND_OFFS:
            if scenario != "window_sign_off" or agent == "start_work":
                # Start work fills a window's sign-off with its pick when the work item has no kind.
                pick = "small_fix" if scenario == "window_sign_off" and kind is None else None
                yield KindGateCell(gate="hand_off", scenario=scenario, agent=agent, kind=kind, value=pick)
    for kind, agent in REACHED:
        for scenario in LIFECYCLE_HAND_OFFS:
            for pick in _picks(_shape(scenario), kind, agent):
                yield KindGateCell(gate="hand_off", scenario=scenario, agent=agent, kind=kind, value=pick)


#: The first step each agent reports as ordinary progress.
FIRST_STEP: dict[FlowAgent, str] = {
    "start_work": "draft", "build": "plan", "debug": "reproduce", "review": "fix_plan",
    "pr_review": "read_ask", "answer": "answer",
}


def _step_done_arguments(cell: KindGateCell) -> dict:
    assert cell.agent is not None
    shape = _shape(cell.scenario)
    sent = {} if cell.value is None else {"work_kind": cell.value}
    if shape.startswith("progress"):
        return {"agent_step": FIRST_STEP[cell.agent], **sent}
    flow_kind = cell.kind or (cell.value if shape.endswith("_kind") and cell.value != "null" else None)
    following = {"next": _after(flow_kind or "feature", cell.agent)}
    if shape.startswith("sign_off_next"):
        return {"agent_step": "sign_off", "summary": DRAFT, **following, **sent}
    if shape.startswith("sign_off"):
        return {"agent_step": "sign_off", "summary": DRAFT, **sent}
    return {"summary": HAND_OFF, **following, **sent}


# The kind PATCH: each starting state, and the kinds it holds there.
PATCH_STATES: dict[str, tuple[WorkKind | None, ...]] = {
    # A draft, as create_work_item leaves it with no first start, and as the Start request leaves it before its go.
    "draft": (None, *KINDS),
    "draft_started": (None, *KINDS),
    # Start work running on the kind the Start fixed, or on no kind.
    "start_work_fixed": KINDS,
    "start_work_no_kind": (None,),
    # Start work's pick, not fixed yet: with its sign-off open, with the next agent's card waiting, and once the
    # agent after Start work started, by the launch write or, for the Answer agent, through the routes.
    "pick_signed_off": PICKABLE,
    "pick_next_waiting": PICKABLE,
    "pick_next_started": PICKABLE,
    "pick_answer_started": ("general",),
    # The agent after Start work running on the kind the Start fixed.
    "kind_next_started": PICKABLE,
    # A closed work item: Start work's with its kind fixed, with its pick and with no kind, and a dropped draft,
    # before and after the Start request.
    "closed_fixed": KINDS,
    "closed_pick": PICKABLE,
    "closed_no_kind": (None,),
    "closed_draft": (None, *KINDS),
    "closed_draft_started": (None, *KINDS),
    # The same work items reopened: Start work's with its kind fixed and with its pick, and the started draft.
    "reopened_fixed": KINDS,
    "reopened_pick": PICKABLE,
    "reopened_draft_started": (None, *KINDS),
}


def _patch_cells() -> Iterator[KindGateCell]:
    for state, kinds in PATCH_STATES.items():
        for kind in kinds:
            values: list[PatchValue] = [value for value in (kind, other_kind(kind), "pr_review", PR_FIX, "null")
                                        if value]
            for value in (*dict.fromkeys(values), None):
                yield KindGateCell(gate="kind_patch", scenario=state, kind=kind, value=value)


# The go check. A flow's value is Start work's pick on a work item with no kind; a change's pair is the kind before
# and the kind the Change sends.
GO_FLOWS: dict[str, tuple[tuple[WorkKind | None, WorkKind | None], ...]] = {
    "first_start": tuple((kind, None) for kind in (None, *KINDS)),
    # Start work signs off, the person signs off, and the next agent starts unless it needs a branch.
    "flow": (*((kind, None) for kind in KINDS), (None, "general"), (None, "small_fix")),
    # Start work's draft sent back with a note, its redo started, and the redo's draft signed off.
    "flow_send_back": (*((kind, None) for kind in PICKABLE), (None, "small_fix")),
    # The first agent ended, run again, and its rerun signed off.
    "flow_rerun": (*((kind, None) for kind in KINDS), (None, "small_fix")),
    # The Start request, then the draft dropped before its go, or dropped and reopened.
    "dropped_first_start": tuple((kind, None) for kind in (None, *KINDS)),
    "reopened_first_start": tuple((kind, None) for kind in (None, *KINDS)),
    # The first agent ended and the person started its run again, then closed the work item before the go, or
    # closed and reopened it.
    "rerun_closed": tuple((kind, None) for kind in (None, *KINDS)),
    "rerun_reopened": tuple((kind, None) for kind in (None, *KINDS)),
}
#: The Start request, then a Change on the draft before its go.
DRAFT_CHANGES: tuple[tuple[WorkKind | None, WorkKind], ...] = (
    (None, "small_fix"), (None, "pr_review"), ("small_fix", "general"), ("small_fix", "pr_review"),
    ("small_fix", PR_FIX), ("general", "small_fix"), ("pr_review", "small_fix"),
)
GO_CHANGES: dict[str, tuple[tuple[WorkKind | None, WorkKind], ...]] = {
    "draft_change": DRAFT_CHANGES,
    # The same Change on the dropped draft, which is then reopened, and on the draft dropped and reopened first.
    "dropped_draft_change": DRAFT_CHANGES,
    "reopened_draft_change": DRAFT_CHANGES,
    # Start work's pick, its sign-off signed off, then a Change before the next agent's Start.
    "sign_off_change": (("small_fix", "general"), ("general", "small_fix"), ("small_fix", "debug"),
                        ("debug", "general"), ("docs", "tests"), ("small_fix", PR_FIX)),
    # Start work's pick, Start work ended, Run again, then a Change before the rerun's Start (S1).
    "rerun_change": (("small_fix", "general"), ("general", "small_fix"), ("docs", "tests")),
    # Start work on no kind ended, Run again, then a Change before the rerun's Start (S1).
    "rerun_no_kind_change": ((None, "small_fix"), (None, "general")),
    # Start work's pick, its sign-off sent back with a note, then a Change before the redo's Start (S1).
    "send_back_change": (("small_fix", "general"), ("general", "small_fix"), ("docs", "tests")),
    # The same three on a kind the Start fixed, whose Change is refused before the card's Start.
    "sign_off_change_fixed": (("general", "small_fix"),),
    "rerun_change_fixed": (("small_fix", "general"),),
    "send_back_change_fixed": (("small_fix", "general"),),
}


#: The window's moves in each go scenario that makes some. A dropped draft's Change comes between its Drop and its
#: Reopen; every other scenario makes its moves just before the go.
GO_MOVES: dict[str, tuple[LifecycleAction, ...]] = {
    "dropped_first_start": ("drop",), "reopened_first_start": ("drop", "reopen"),
    "rerun_closed": ("done",), "rerun_reopened": ("done", "reopen"),
    "dropped_draft_change": ("drop", "reopen"), "reopened_draft_change": ("drop", "reopen"),
}


def _go_cells() -> Iterator[KindGateCell]:
    for scenario, pairs in (*GO_FLOWS.items(), *GO_CHANGES.items()):
        for kind, value in pairs:
            yield KindGateCell(gate="go", scenario=scenario, kind=kind, value=value)
    for harness in ("codex_tab", "codex_engine"):
        for kind, _ in GO_FLOWS["first_start"]:
            yield KindGateCell(gate="go", scenario="first_start", harness=harness, kind=kind)


CELLS: list[KindGateCell] = [*_hand_off_cells(), *_patch_cells(), *_go_cells()]

#: The PATCH states and go scenarios that start from the Start request, which the base reaches with a kind.
_FROM_THE_START_REQUEST = frozenset({
    "draft_started", "closed_draft_started", "reopened_draft_started", *GO_FLOWS,
    "draft_change", "dropped_draft_change", "reopened_draft_change",
})


def reach(cell: KindGateCell) -> Reach:
    """Which commits' routes reach the cell's starting state."""
    if cell.kind == PR_FIX:
        # A Fix my PR work item needs a PR the user opened, which the harness can't link (``Trace.running``).
        return "neither"
    if cell.gate == "hand_off":
        if cell.kind is not None and cell.agent in FLOWS[cell.kind]:
            return "both"
        return "head" if cell.kind is None and cell.agent == "start_work" else "neither"
    if cell.scenario in ("draft", "closed_draft"):
        # Only the Start request makes a work item, and it records the first start, at both commits.
        return "neither"
    if cell.scenario in ("start_work_fixed", "kind_next_started") or cell.scenario.endswith("_fixed"):
        return "both"
    if cell.scenario in _FROM_THE_START_REQUEST:
        # The base's Start request needs a kind.
        return "both" if cell.kind is not None else "head"
    # Start work with no kind, and an agent's pick that isn't fixed: the head's routes alone reach them.
    return "head"


def holds_a_kind(cell: KindGateCell) -> bool:
    """Whether the work item holds a kind when the gated action runs: before the call or the PATCH, or, for a go
    after a Change, from the Change."""
    return cell.kind is not None or (cell.scenario in GO_CHANGES and cell.value is not None)


@dataclass
class Bench:
    """One store for many cells, each on a work item of its own."""

    caller: tuple
    project: str
    web: httpx.AsyncClient
    db_uri: str


@dataclass(frozen=True)
class AgentHandle:
    session_id: str
    token: str
    scope: SessionScope


@dataclass
class Trace:
    """A cell's steps as they run, on its own work item."""

    bench: Bench
    steps: list[StepResult] = field(default_factory=list)
    item_id: str | None = None

    def _named(self, text: str | None) -> str | None:
        """``text`` with the work item's id and its short form named by placeholders."""
        if text is None or self.item_id is None:
            return text
        return text.replace(self.item_id, "<work item id>").replace(short_work_item_id(self.item_id), "<short id>")

    def _route(self, step: str, response: httpx.Response, *, start_line: str | None = None) -> bool:
        accepted = response.status_code < 400
        self.steps.append(StepResult(
            step=step, status=response.status_code, code=None if accepted else _refusal_code(response),
            start_line=self._named(start_line),
        ))
        return accepted

    # Setup the routes can't reach at the base, written to the store at both commits.

    def running(self, agent: FlowAgent, kind: WorkKind | None, *, harness: StartHarness = "claude_code") -> AgentHandle:
        item, scope, name, token, _ = running(self.bench.caller, self.bench.project, role=agent,
                                              kind=None if kind == PR_FIX else kind, harness=harness)
        self.item_id = item.id
        if kind == PR_FIX:
            self._pr_fix()
        return AgentHandle(session_id=name, token=token, scope=scope)

    def _pr_fix(self) -> None:
        """Make the work item Fix my PR as its Start does: the kind fixed, and the PR's head as its branch."""
        with write_transaction(db_uri=self.bench.db_uri) as db:
            row = db.get(FactoryWorkItemRow, self.item_id)
            row.work_kind, row.work_kind_fixed, row.branch = PR_FIX, True, PR_HEAD
            db.add(row)

    def store_pick(self, kind: WorkKind) -> None:
        with write_transaction(db_uri=self.bench.db_uri) as db:
            row = db.get(FactoryWorkItemRow, self.item_id)
            row.work_kind, row.work_kind_fixed = kind, False
            db.add(row)

    def advance(self, agent: FlowAgent) -> None:
        session_id = f"{agent}-{uuid4()}"
        # The base's launch takes the clicked mode and sets it on the work item. The head's takes none, since a
        # start never changes a work item's mode.
        clicked = {"mode": "manual"} if "mode" in inspect.signature(launch_work_item_in_transaction).parameters else {}
        with write_transaction(db_uri=self.bench.db_uri) as db:
            launch_work_item_in_transaction(
                session=db, owner_user_id=OWNER, work_item_id=self.item_id, session_id=session_id,
                flow_step=agent, launch_id=session_id, start_line="Start the next agent", advance=True, **clicked,
            )

    def draft(self, kind: WorkKind | None) -> None:
        item = create_work_item(db_uri=self.bench.db_uri, owner_user_id=OWNER, project_id=self.bench.project,
                                item=WorkItemCreate(title=TITLE, work_kind=None if kind == PR_FIX else kind))
        self.item_id = item.id
        if kind == PR_FIX:
            self._pr_fix()

    # The steps a person and an agent take.

    async def step_done(self, agent: AgentHandle, **arguments) -> dict | None:
        _, _, client = self.bench.caller
        # The saved base predates review counts. Send the complete handoff each checkout accepts.
        if (agent.scope.flow_agent in {"review", "pr_review"} and "agent_step" not in arguments
                and "findings" in StepDoneInput.model_fields):
            arguments["findings"] = {"raised": 0, "confirmed": 0, "refuted": 0}
        answer = await mcp.library_call(client, agent.token, "step_done", **arguments)
        if isinstance(answer, str):
            code, _, hint = answer.partition(": ")
            self.steps.append(StepResult(step="step_done", code=code, hint=self._named(hint or None)))
            return None
        if "error" in answer:
            self.steps.append(StepResult(step="step_done", code=str(answer["error"])))
            return None
        self.steps.append(StepResult(step="step_done"))
        return answer

    async def sign_off(self, agent: AgentHandle, summary: str = DRAFT, *, pick: WorkKind | None = None) -> bool:
        sent = {} if pick is None else {"work_kind": pick}
        return await self.step_done(agent, agent_step="sign_off", summary=summary, **sent) is not None

    async def signed_off(self, receipt: dict | None) -> None:
        """The person signs off the sign-off a call opened, which opens the next agent's card from the kind."""
        if receipt is None or "gate_ask_id" not in receipt:
            return
        with read_transaction(db_uri=self.bench.db_uri) as db:
            opened = db.get(AskRow, receipt["gate_ask_id"])
        if opened.kind == "sign_off" and opened.state == "open":
            await self.answer(opened, "sign_off")

    def card(self, handoff: str) -> AskRow | None:
        """The newest open ask on the work item whose hand-off is ``handoff``."""
        with read_transaction(db_uri=self.bench.db_uri) as db:
            rows = db.exec(select(AskRow).where(
                AskRow.work_item_id == self.item_id, AskRow.state == "open",
            ).order_by(col(AskRow.opened_seq).desc())).all()
        return next((row for row in rows if (row.handoff or {}).get("kind") == handoff), None)

    async def answer(self, row: AskRow | None, decision: str, **fields) -> bool:
        if row is None:
            self.steps.append(StepResult(step=f"answer:{decision}", code="no_open_card"))
            return False
        response = await self.bench.web.post(f"/api/v1/factory/asks/{row.ask_id}/answer", headers=START,
                                             json={"decision": decision, "opened_seq": row.opened_seq, **fields})
        return self._route(f"answer:{decision}", response)

    async def open_gate(self, body: dict) -> bool:
        response = await self.bench.web.post(f"{FACTORY_WORK_ITEMS_PATH}/{self.item_id}/gate", headers=START,
                                             json=body)
        return self._route("gate", response)

    async def patch(self, value: PatchValue) -> bool:
        body = {"title": RETITLED} if value is None else {"work_kind": None if value == "null" else value}
        response = await self.bench.web.patch(f"{FACTORY_WORK_ITEMS_PATH}/{self.item_id}", headers=START, json=body)
        return self._route("patch", response)

    async def lifecycle(self, action: LifecycleAction) -> bool:
        """Close, drop or reopen the work item from the window. Where the window would ask first, as for a running
        agent or an open ask, the person confirms what it showed, and the step is named ``<action>:confirmed``."""
        path = f"{FACTORY_WORK_ITEMS_PATH}/{self.item_id}/{action}"
        response = await self.bench.web.post(path, headers=START, json={})
        step = action
        if response.status_code == 200 and response.json()["needs_confirm"] and response.json()["confirmation_token"]:
            step = f"{action}:confirmed"
            response = await self.bench.web.post(path, headers=START, json={
                "confirm": True, "confirmation_token": response.json()["confirmation_token"],
            })
        if response.status_code == 200 and response.json()["needs_confirm"]:
            self.steps.append(StepResult(step=step, status=200, code="needs_confirm"))
            return False
        return self._route(step, response)

    async def start_request(self, kind: WorkKind | None, harness: StartHarness = "claude_code") -> str | None:
        """The Start box's request; answers its first start's ask."""
        response = await self.bench.web.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={
            "request_id": str(uuid4()), "project_id": self.bench.project, "work_kind": kind, "text": TITLE,
            "pick": START_PICKS[harness], "memory_level": "warning",
        })
        if response.status_code < 400:
            self.item_id = response.json()["id"]
        if not self._route("start_request", response):
            return None
        return response.json()["proposal_ask_id"]

    async def go(self, ask_id: str, harness: StartHarness = "claude_code") -> str | None:
        """The go check for ``ask_id``'s recorded Start; answers the launched session."""
        session_id = str(uuid4())
        if harness == "codex_engine":
            return session_id if self._engine_go(ask_id, session_id) else None
        if harness == "codex_tab":
            response = await codex_check(self.bench.web, session_id=session_id, ask_id=ask_id)
        else:
            response = await check(self.bench.web, session_id=session_id, ask_id=ask_id)
        start_line = response.json()["start_line"] if response.status_code < 400 else None
        return session_id if self._route("go", response, start_line=start_line) else None

    def _engine_go(self, ask_id: str, session_id: str) -> bool:
        request = GoCheckRequest(ask_id=ask_id, session_id=session_id, telemetry="cowork", harness_version=None,
                                 harness="codex_engine")
        try:
            with writer_lock(db_uri=self.bench.db_uri), write_transaction(db_uri=self.bench.db_uri) as db:
                answer = use_go_in_transaction(session=db, request=request, memory_md="", extra_folders=[], library_folders=[])
        except GoRefused as refused:
            self.steps.append(StepResult(step="go", status=refused.status_code, code=refused.detail))
            return False
        if not isinstance(answer, GoCheckAnswer):
            self.steps.append(StepResult(step="go", code=answer))
            return False
        self.steps.append(StepResult(step="go", start_line=self._named(answer.start_line)))
        return True

    async def spawn(self, session_id: str) -> AgentHandle:
        """Confirm the hosted tab's process, as desktop main does, and give the agent its MCP token."""
        await _spawn(self.bench.web, session_id)
        self.steps.append(StepResult(step="spawn", status=204))
        item = get_work_item(db_uri=self.bench.db_uri, owner_user_id=OWNER, work_item_id=self.item_id)
        with read_transaction(db_uri=self.bench.db_uri) as db:
            launch = active_launch_in_transaction(session=db, session_id=session_id)
        scope = SessionScope(
            db_uri=self.bench.db_uri, user_id=OWNER, project_id=item.project_id, work_item_id=item.id,
            harness=launch.harness, flow_agent=item.flow_step, launch_mode=launch.data.get("launch_mode"),
            launch_seq=launch.seq,
        )
        return AgentHandle(session_id=session_id, token=mint(purpose="mcp", session_id=session_id, scope=scope),
                           scope=scope)

    async def launch(self, ask_id: str | None) -> AgentHandle | None:
        session_id = None if ask_id is None else await self.go(ask_id)
        return None if session_id is None else await self.spawn(session_id)

    async def start_card(self) -> str | None:
        """Start the newest waiting card for a next agent, and answer its ask. A card whose agent needs a branch
        stays waiting, since this harness makes none; its agent and kind show in the outcome's asks."""
        card = self.card("next")
        if card is None or (card.proposal or {}).get("flow_agent") in CODE_FIRST:
            return None
        if not await self.answer(card, "start", pick=PICK):
            return None
        return card.ask_id

    def end(self, agent: AgentHandle) -> None:
        end_event(agent.scope, agent.session_id, "end_agent")

    def outcome(self) -> KindGateOutcome:
        item = None
        asks: list[AskState] = []
        if self.item_id is not None:
            with read_transaction(db_uri=self.bench.db_uri) as db:
                row = db.get(FactoryWorkItemRow, self.item_id)
                item = ItemState(state=row.state, flow_step=row.flow_step, work_kind=row.work_kind,
                                 work_kind_fixed=row.work_kind_fixed)
                rows = db.exec(select(AskRow).where(AskRow.work_item_id == self.item_id)
                               .order_by(col(AskRow.opened_seq))).all()
            asks = [AskState(
                ask=ask.kind, handoff=(ask.handoff or {}).get("kind"), agent=(ask.proposal or {}).get("flow_agent"),
                work_kind=(ask.proposal or {}).get("work_kind"), state=ask.state, decision=ask.decision,
            ) for ask in rows]
        return KindGateOutcome(accepted=all(step.code is None for step in self.steps), steps=self.steps, item=item,
                               asks=asks)


def _refusal_code(response: httpx.Response) -> str:
    """A route's refusal code: its ``reason``, ``error`` or ``detail``, or ``request_invalid`` for a body the
    route's model refused."""
    try:
        body = response.json()
    except ValueError:
        return "unreadable"
    while isinstance(body, dict):
        value = next((body[key] for key in ("reason", "error", "detail") if key in body), None)
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            return "request_invalid"
        body = value
    return "unreadable"


async def _moves(trace: Trace, actions: tuple[LifecycleAction, ...]) -> bool:
    """The window's lifecycle moves, in order; False once one is refused."""
    for action in actions:
        if not await trace.lifecycle(action):
            return False
    return True


async def _hand_off_cell(trace: Trace, cell: KindGateCell) -> None:
    assert cell.agent is not None
    agent = trace.running(cell.agent, cell.kind, harness=cell.harness)
    if cell.scenario in STEP_DONE_SHAPES or cell.scenario in LIFECYCLE_HAND_OFFS:
        if await _moves(trace, lifecycle_actions(cell.scenario)):
            await trace.signed_off(await trace.step_done(agent, **_step_done_arguments(cell)))
    elif cell.scenario == "window_next":
        await trace.open_gate({})
    elif cell.scenario == "window_sign_off":
        if await trace.open_gate({"kind": "sign_off"}):
            sent = {} if cell.value is None else {"work_kind": cell.value}
            await trace.signed_off(await trace.step_done(agent, agent_step="sign_off", summary=DRAFT, **sent))
    else:
        trace.end(agent)
        await trace.answer(trace.card("ended"), "start" if cell.scenario == "ended_start" else "rerun")


async def _patch_cell(trace: Trace, cell: KindGateCell) -> None:
    state, kind = cell.scenario, cell.kind
    if state in ("draft", "closed_draft"):
        trace.draft(kind)
    elif state in ("draft_started", "closed_draft_started", "reopened_draft_started"):
        if await trace.start_request(kind) is None:
            return
    elif state in ("start_work_fixed", "start_work_no_kind", "closed_fixed", "closed_no_kind", "reopened_fixed"):
        trace.running("start_work", kind)
    elif state == "kind_next_started":
        assert kind is not None
        trace.running(_after(kind, "start_work"), kind)
    else:
        assert kind is not None
        agent = trace.running("start_work", None)
        trace.store_pick(kind)
        if state not in ("closed_pick", "reopened_pick"):
            if not await trace.sign_off(agent):
                return
            if state == "pick_next_started":
                trace.advance(_after(kind, "start_work"))
            elif state != "pick_signed_off":
                if not await trace.answer(trace.card("sign_off"), "sign_off"):
                    return
                if state == "pick_answer_started" and await trace.launch(await trace.start_card()) is None:
                    return
    if await _moves(trace, lifecycle_actions(state)):
        await trace.patch(cell.value)


async def _flow(trace: Trace, cell: KindGateCell) -> None:
    """A work item from its Start through the routes alone. On a work item with no kind, Start work's first sign-off
    sends the cell's pick. A flow stops at a card whose agent needs a branch, and after the PR review's or the
    Answer's hand-off."""
    ask_id = await trace.start_request(cell.kind, cell.harness)
    if ask_id is None:
        return
    if cell.scenario in ("first_start", "dropped_first_start", "reopened_first_start"):
        if await _moves(trace, lifecycle_actions(cell.scenario)):
            await trace.go(ask_id, cell.harness)
        return
    agent = await trace.launch(ask_id)
    if agent is None:
        return
    if cell.scenario.startswith(("flow_rerun", "rerun_")):
        trace.end(agent)
        if not await trace.answer(trace.card("ended"), "rerun"):
            return
        card = await trace.start_card()
        if cell.scenario != "flow_rerun":
            # The person closes the work item, or closes and reopens it, between the rerun's Start and its go.
            if card is not None and await _moves(trace, lifecycle_actions(cell.scenario)):
                await trace.go(card)
            return
        agent = await trace.launch(card)
        if agent is None:
            return
    if not await trace.sign_off(agent, pick=cell.value):
        return
    if cell.scenario == "flow_send_back":
        if not await trace.answer(trace.card("sign_off"), "send_back", note=NOTE):
            return
        agent = await trace.launch(await trace.start_card())
        if agent is None or not await trace.sign_off(agent, REVISED):
            return
    if not await trace.answer(trace.card("sign_off"), "sign_off"):
        return
    agent = await trace.launch(await trace.start_card())
    if agent is not None and agent.scope.flow_agent == "answer":
        # The Answer agent hands off past the last agent.
        await trace.step_done(agent, summary=HAND_OFF, next=None)


async def _change(trace: Trace, cell: KindGateCell) -> None:
    """A Change of the kind while a card waits, then that card's Start and go."""
    if cell.scenario in ("draft_change", "dropped_draft_change", "reopened_draft_change"):
        ask_id = await trace.start_request(cell.kind)
        if ask_id is None:
            return
        moves = lifecycle_actions(cell.scenario)
        # The dropped draft's Change comes before its Reopen. A refused Change leaves the first start to go as it was.
        before = moves[:1] if cell.scenario == "dropped_draft_change" else moves
        if not await _moves(trace, before):
            return
        await trace.patch(cell.value)
        if await _moves(trace, moves[len(before):]):
            await trace.go(ask_id)
        return
    if cell.scenario.endswith("_fixed"):
        agent = trace.running("start_work", cell.kind)
    else:
        agent = trace.running("start_work", None)
        if cell.kind is not None:
            trace.store_pick(cell.kind)
    if cell.scenario.startswith("rerun"):
        trace.end(agent)
        waiting = await trace.answer(trace.card("ended"), "rerun")
    elif cell.scenario.startswith("send_back"):
        waiting = await trace.sign_off(agent) and await trace.answer(trace.card("sign_off"), "send_back", note=NOTE)
    else:
        waiting = await trace.sign_off(agent) and await trace.answer(trace.card("sign_off"), "sign_off")
    if not waiting:
        return
    # The person's Change, then Start on the card that waits; a refused Change leaves the card to start as it was.
    await trace.patch(cell.value)
    started = await trace.start_card()
    if started is not None:
        await trace.go(started)


async def _go_cell(trace: Trace, cell: KindGateCell) -> None:
    if cell.scenario in GO_FLOWS:
        await _flow(trace, cell)
    else:
        await _change(trace, cell)


RUNNERS: dict[Gate, Callable[[Trace, KindGateCell], Awaitable[None]]] = {
    "hand_off": _hand_off_cell, "kind_patch": _patch_cell, "go": _go_cell,
}


async def run_cell(bench: Bench, cell: KindGateCell) -> KindGateRecord:
    trace = Trace(bench=bench)
    try:
        await RUNNERS[cell.gate](trace, cell)
    except Exception as error:  # noqa: BLE001 - a crash is the cell's outcome, and the capture records it
        trace.steps.append(StepResult(step="crash", code=type(error).__name__))
    return KindGateRecord(cell=cell, outcome=trace.outcome())


async def run_gate(bench: Bench, gate: Gate) -> list[KindGateRecord]:
    """Every cell of ``gate`` in ``CELLS`` order, each on a work item of its own in ``bench``'s store."""
    return [await run_cell(bench, cell) for cell in CELLS if cell.gate == gate]


# The diff of two columns, for the report and the test.
ChangeKind = Literal["new_allow", "new_refusal", "refusal_moved", "state_changed"]


class CellChange(BaseModel):
    cell: KindGateCell
    change: ChangeKind
    base: KindGateOutcome
    head: KindGateOutcome


def _refusal(outcome: KindGateOutcome) -> tuple[str, str | None] | None:
    refused = next((step for step in outcome.steps if step.code is not None), None)
    return None if refused is None else (refused.step, refused.code)


def changes(base: dict[str, KindGateOutcome], head: list[KindGateRecord]) -> list[CellChange]:
    """Every cell whose outcome differs, in ``head``'s order, with how it changed. ``base`` is the fixture's
    outcomes by cell id (``KindGatesColumn.by_cell``)."""
    found = []
    for record in head:
        was = base[cell_id(record.cell)]
        if was == record.outcome:
            continue
        if was.accepted != record.outcome.accepted:
            change: ChangeKind = "new_allow" if record.outcome.accepted else "new_refusal"
        elif _refusal(was) != _refusal(record.outcome):
            change = "refusal_moved"
        else:
            change = "state_changed"
        found.append(CellChange(cell=record.cell, change=change, base=was, head=record.outcome))
    return found


_captured: dict[Gate, list[KindGateRecord]] = {}


@pytest.fixture(scope="module")
def _capture_file():
    """Write the fixture once every gate ran, and nothing when one failed or was left out."""
    yield
    if set(_captured) == set(GATES):
        column = KindGatesColumn.of(commit=os.environ[CAPTURE_COMMIT_VAR],
                                    records=[record for gate in GATES for record in _captured[gate]])
        Path(os.environ[CAPTURE_PATH_VAR]).write_text(column.dump(), encoding="utf-8")


@pytest.mark.skipif(CAPTURE_PATH_VAR not in os.environ, reason=f"captures the fixture only with {CAPTURE_PATH_VAR} set")
@pytest.mark.parametrize("gate", GATES)
async def test_capture_kind_gates(caller, api, factory_work_item_project, factory_home, _capture_file, gate):
    # The capture measures the tree it runs in, never another checkout's editable install.
    print(f"cowork imported from {cowork.__file__}")
    assert Path(cowork.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[2])
    async with api as web:
        bench = Bench(caller=caller, project=factory_work_item_project, web=web, db_uri=factory_home.db_uri)
        _captured[gate] = await run_gate(bench, gate)
