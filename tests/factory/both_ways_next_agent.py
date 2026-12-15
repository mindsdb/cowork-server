"""Real runs of the work item page's Start and sign-off by hand, both ways, through the routes desktop calls.

A cell is one situation of a work item, one action of the page, and the window's proof sent or left out. The
situations cross a feature work item's state (a Draft, in progress, done, dropped and combined) with its current
agent (Start work, Build and Review) and what waits on that agent's session (``WAITS``). A work item with no kind
yet adds the situations of its Start work (``NO_KIND_WAITS``), which runs alone until its sign-off picks the
kind. The actions are the page's Start of the agent after the current one, its run again of the current agent,
both through ``POST .../next-agent``, and its sign-off by hand through ``POST .../gate`` with
``{"kind": "sign_off"}``.

Each cell builds its own work item from the start, through the Start box, the go check, the hosted tab's spawn,
desktop main's token registration, the agent's ``step_done`` over MCP, the Inbox's answers, the branch route, the
writers' branch folders and End agent. Only a combined item takes its state by hand, since no route combines a
work item. The run then sends the action once and reads the store: the action's status and body, the open hand-off
asks on the work item, the most open on one session, the asks the action opened, whether an ask that can start the
wanted agent is open, and whether the action wrote anything.

The module imports only what 39090ea71 had, which has no next-agent route, so a Start there answers the router's
404. test_next_agent_both_ways.py runs it at the head and compares each cell with
fixtures/next_agent_both_ways_39090ea71.json, which the same module captured in an export of 39090ea71: run there
as a test file, with NEXT_AGENT_BOTH_WAYS_CAPTURE naming the fixture's path and NEXT_AGENT_BOTH_WAYS_COMMIT the
full commit, ``test_capture_cells`` runs every group of cells (``GROUPS``), each in a store of its own, and writes
the fixture once all of them ran.
"""

import hashlib
import os
import secrets
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, NamedTuple
from uuid import uuid4

import httpx
import pytest
from pydantic import BaseModel, ConfigDict
from sqlmodel import col, select

from cowork import capability_tokens
from cowork.coding.project_models import RepositoryResource
from cowork.factory.contract import (
    FACTORY_SIGNED_IN_HEADER, FACTORY_WORK_ITEMS_PATH, HOSTED_TAB_PATH, LAUNCH_SEQ_HEADER, SESSION_END_PATH,
)
from cowork.factory.handoffs import StepDoneInput, flow_agents, following_agent
from cowork.factory.hooks import create_hook_app
from cowork.factory.models import AskRow, FactoryEventRow, FactoryWorkItemRow
from cowork.factory.work_item_contracts import WRITERS, FlowAgent, WorkItemState, WorkKind
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_start_box
from tests.factory.test_codex_tab_handoffs import CODEX, codex_go, codex_registers
from tests.factory.test_factory_mcp import library_call
from tests.factory.test_launch_go import BEARER, DESKTOP, WINDOW, check
from tests.factory.test_start_box import PICK, START
from tests.factory.test_worktrees import make_repository

api = test_start_box.api

KIND: WorkKind = "feature"
#: The page's Start. The head names it ``WORK_ITEM_NEXT_AGENT_PATH``; 39090ea71 has no such route.
NEXT_AGENT_PATH = FACTORY_WORK_ITEMS_PATH + "/{work_item_id}/next-agent"
GATE_PATH = FACTORY_WORK_ITEMS_PATH + "/{work_item_id}/gate"
WORKTREES_PATH = "/api/v1/factory/worktrees"
#: The window's headers with its proof left out.
NO_PROOF = {**BEARER, FACTORY_SIGNED_IN_HEADER: "1"}
#: The capture's settings: the fixture's path, and the commit the run is at.
CAPTURE_PATH_VAR = "NEXT_AGENT_BOTH_WAYS_CAPTURE"
CAPTURE_COMMIT_VAR = "NEXT_AGENT_BOTH_WAYS_COMMIT"

Wait = Literal[
    "first_go_pending", "running", "not_now", "not_now_ended", "next_open", "sign_off_open", "draft_pr_due",
    "ended_card", "plan_open", "go_pending", "ended",
]
Action = Literal["start_next", "run_again", "sign_off"]

#: What waits on the current agent's session in each situation:
#: - ``first_go_pending``: a Draft from the Start box, which records the first go with the item, its tab not
#:   started. Its card takes no Not now, which answers only a coordinator's proposal
#:   (``start_box.answer_first_proposal``).
#: - ``running``: the agent runs with no Cowork tools (``cowork_tools`` ``none``), so it can't hand off.
#: - ``not_now``: the user's Not now on the agent's next-agent ask, the agent still running.
#: - ``not_now_ended``: the same, then End agent, which opens no ended card when the agent's newest hand-off ask
#:   is a next-agent ask (``handoffs.agent_ended``).
#: - ``next_open``: the next agent's ask open; on Review, the feature kind's last agent, its final ask.
#: - ``sign_off_open``: the agent's own sign-off open.
#: - ``draft_pr_due``: the user's Sign off on a writer whose draft PR is due, which opens no next-agent ask and
#:   carries Cowork's line to the agent (``continue_line``), the agent still running and not handed off yet.
#: - ``ended_card``: End agent with no hand-off, which opens the ended card.
#: - ``plan_open``: the writer's Plan ask open: Build's split plan on Claude Code, Review's Fix plan on a Codex tab.
#: - ``go_pending``: Start on the next ask recorded and its tab not started; on Review, a Rerun's.
#: - ``ended``: End agent, then the item closes.
WAITS: dict[FlowAgent, tuple[Wait, ...]] = {
    "start_work": ("running", "not_now", "not_now_ended", "next_open", "sign_off_open", "ended_card", "go_pending"),
    "build": (
        "running", "not_now", "not_now_ended", "next_open", "sign_off_open", "draft_pr_due", "ended_card", "plan_open",
        "go_pending",
    ),
    "review": ("running", "next_open", "sign_off_open", "ended_card", "plan_open", "go_pending"),
}
#: What waits on Start work's session on a work item with no kind yet. Start work's sign-off picks the kind
#: (``handoffs._take_kind_pick``), so each situation comes before it, and End agent always opens the ended card,
#: since such an item has no next-agent ask: Start work runs, its ended card is open, or the card's Rerun recorded
#: a go its tab hasn't used.
NO_KIND_WAITS: tuple[Wait, ...] = ("running", "ended_card", "go_pending")
AGENTS: tuple[FlowAgent, ...] = flow_agents(KIND)
CLOSED: tuple[WorkItemState, ...] = ("done", "dropped", "combined")
SUMMARIES: dict[FlowAgent, str] = {
    "start_work": "Add retries to the sync job, with a test for each failure",
    "build": "Retries added and tested",
    "review": "The retry change reads well and its tests pass",
}
PARTS = [{"label": "a", "behavior": "Retry the sync job", "low_hours": 1, "high_hours": 2, "repository_ids": []}]
PLAN = "Patch the retry loop"


class Situation(BaseModel):
    """A work item's state, its current agent (None on a Draft), what waits on that agent's session, and its kind:
    the feature kind, or None before Start work picks one."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    state: WorkItemState
    agent: FlowAgent | None
    wait: Wait
    work_kind: WorkKind | None = KIND


class Cell(BaseModel):
    """One action of the page in one situation, with the window's proof or without it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    situation: Situation
    action: Action
    proof: bool

    @property
    def id(self) -> str:
        situation = self.situation
        agent = situation.agent or "-"
        return " / ".join((situation.state, agent if situation.work_kind else f"{agent}, no kind", situation.wait,
                           self.action, "proof" if self.proof else "no proof"))

    @property
    def wanted(self) -> FlowAgent | None:
        """The agent the action asks to start: the one after the current agent, the first on a Draft, or the
        current one again. None for a sign-off. On a work item with no kind yet, Start asks for the agent a feature
        item starts after Start work, which the item can't run until Start work picks its kind."""
        agent = self.situation.agent
        if self.action == "sign_off":
            return None
        if agent is None:
            return AGENTS[0]
        return agent if self.action == "run_again" else following_agent(work_kind=KIND, flow_agent=agent)


class CellRun(BaseModel):
    """What one cell's action answered, and the store after it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cell: Cell
    status: int
    #: The body's refusal code, and the ask it names: ``opened`` for one the action opened, ``held`` for one that
    #: was there before, with its hand-off kind. A route the commit lacks answers the router's ``Not Found``.
    answer: str
    #: The work item's open hand-off asks after the action.
    open_handoffs: int
    #: The most open hand-off asks any one session holds after the action.
    most_on_one_session: int
    #: The hand-off kind of each ask the action opened.
    opened: list[str]
    #: Whether an open ask can start the wanted agent after the action: a next-agent ask or a first agent's
    #: proposal that names it, or an ended card whose Rerun or Start runs it. For a sign-off, whether the current
    #: agent's sign-off ask is open.
    wanted_open: bool
    #: Whether the action changed an ask, the work item or the event log.
    wrote: bool

    @property
    def outcome(self) -> str:
        return f"{self.status} {self.answer}".rstrip()


class CellRuns(BaseModel):
    """A fixture: every cell's run in ``CELLS`` order, with the commit it ran at."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    commit: str
    runs: list[CellRun]


def _actions(situation: Situation) -> tuple[Action, ...]:
    if situation.agent is None:
        # A Draft has no current agent to run again.
        return ("start_next", "sign_off")
    if following_agent(work_kind=KIND, flow_agent=situation.agent) is None:
        # Review is the feature kind's last agent, so the page has no agent to start after it.
        return ("run_again", "sign_off")
    return ("start_next", "run_again", "sign_off")


SITUATIONS: list[Situation] = [
    Situation(state="draft", agent=None, wait="first_go_pending"),
    *(Situation(state="in_progress", agent=agent, wait=wait) for agent in AGENTS for wait in WAITS[agent]),
    *(Situation(state=state, agent=agent, wait="ended") for state in CLOSED for agent in AGENTS),
    *(Situation(state="in_progress", agent="start_work", wait=wait, work_kind=None) for wait in NO_KIND_WAITS),
]
CELLS: list[Cell] = [
    Cell(situation=situation, action=action, proof=proof)
    for situation in SITUATIONS for action in _actions(situation) for proof in (True, False)
]
#: Each run builds one group's cells in a store of its own: the Draft's, each current agent's, and those of the
#: work items with no kind yet.
GROUPS: tuple[str, ...] = ("draft", *AGENTS, "no_kind")


def group_of(cell: Cell) -> str:
    if cell.situation.work_kind is None:
        return "no_kind"
    return cell.situation.agent or "draft"


@dataclass(frozen=True)
class Desk:
    """The app as the window and desktop main call it, and the hook app an agent's MCP calls reach."""

    client: httpx.AsyncClient
    hooks: httpx.AsyncClient
    db_uri: str
    project_id: str


@dataclass(frozen=True)
class Agent:
    """A launched agent: its session, and the MCP token desktop main registered for it, if it has Cowork's tools."""

    session_id: str
    token: str | None


@dataclass
class Item:
    """A work item a cell built, its current agent, every session it launched, and the writer that holds its
    branch's folders."""

    item_id: str
    flow_agent: FlowAgent | None = None
    agent: Agent | None = None
    sessions: list[str] = field(default_factory=list)
    holder: str | None = None

    def launched(self, *, flow_agent: FlowAgent, agent: Agent) -> None:
        self.flow_agent, self.agent = flow_agent, agent
        self.sessions.append(agent.session_id)
        if flow_agent in WRITERS:
            self.holder = agent.session_id


class Folders(BaseModel):
    """The folders a tab's spawn names, as desktop main sends them."""

    cwd: str
    worktree: str | None
    extra_dirs: list[str]


#: The folder an agent that writes no code starts in.
PROJECT_FOLDER = Folders(cwd="/work", worktree=None, extra_dirs=[])


class Draft(NamedTuple):
    """A Draft from the Start box, and its card, whose go the Start box recorded."""

    item: Item
    card: AskRow


class StoreMarks(NamedTuple):
    """What a write would change: the newest event, the work item's asks, and its row."""

    newest_seq: int | None
    asks: list[tuple[str, str, str | None, datetime | None, datetime | None]]
    item: tuple[str, str | None, str | None]


@pytest.fixture
async def desk(*, api, factory_home, factory_work_item_project, add_work_item_project_resources, tmp_path,
               monkeypatch):
    """A store whose Project has one repository, with the app and the hook app on it."""
    monkeypatch.setattr(capability_tokens, "_records", {})
    monkeypatch.setattr(capability_tokens, "_hosted_launches", {})
    checkout = make_repository(tmp_path, "parser")
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser", local_path=str(checkout),
        default_branch="staging",
    ))
    hooks = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_hook_app(db_uri=factory_home.db_uri)),
                              base_url="http://cowork")
    async with api as client, hooks:
        yield Desk(client=client, hooks=hooks, db_uri=factory_home.db_uri, project_id=factory_work_item_project)


def _asks(*, desk: Desk, item_id: str) -> dict[str, AskRow]:
    with read_transaction(db_uri=desk.db_uri) as db:
        return {row.ask_id: row for row in db.exec(select(AskRow).where(AskRow.work_item_id == item_id)).all()}


def _open_handoff(*, desk: Desk, item_id: str, kind: str) -> AskRow:
    """The work item's one open hand-off ask of ``kind``."""
    found, = (row for row in _asks(desk=desk, item_id=item_id).values()
              if row.state == "open" and row.handoff and row.handoff["kind"] == kind)
    return found


async def _answer(*, desk: Desk, ask_id: str, decision: str, **fields) -> None:
    """The Inbox's answer on an ask, at the ``opened_seq`` it shows."""
    with read_transaction(db_uri=desk.db_uri) as db:
        opened_seq = db.get(AskRow, ask_id).opened_seq
    answered = await desk.client.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=START,
                                      json={"decision": decision, "opened_seq": opened_seq, **fields})
    assert answered.status_code == 200, answered.text


async def _register_mcp(*, desk: Desk, session_id: str, seq: int) -> str:
    """Desktop main's registration of the agent's MCP token against the launch its go recorded."""
    token = secrets.token_urlsafe(32)
    registered = await desk.client.put(
        f"/api/v1/factory/sessions/{session_id}/tokens", headers={**BEARER, LAUNCH_SEQ_HEADER: str(seq)},
        json={"mcp": hashlib.sha256(token.encode()).hexdigest()},
    )
    assert registered.status_code == 204, registered.text
    return token


async def _folders(*, desk: Desk, item: Item, ask: AskRow, session_id: str) -> Folders:
    """The spawn's folders: a writer's branch folders, which desktop main prepares after the go check once the
    writer before it released them, or the project folder any other agent starts in."""
    flow_agent = ask.proposal["flow_agent"]
    if flow_agent not in WRITERS:
        return PROJECT_FOLDER
    if item.holder is not None:
        released = await desk.client.post(WORKTREES_PATH + "/release", headers=WINDOW,
                                          json={"session_id": item.holder})
        assert released.status_code == 200, released.text
    prepared = await desk.client.post(WORKTREES_PATH, headers=WINDOW, json={
        "work_item_id": item.item_id, "flow_agent": flow_agent, "ask_id": ask.ask_id, "opened_seq": ask.opened_seq,
        "session_id": session_id, "expected_holder_session_id": None, "env": {},
    })
    assert prepared.status_code == 200, prepared.text
    first, *others = prepared.json()["worktrees"]
    return Folders(cwd=first["path"], worktree=first["worktree_id"], extra_dirs=[entry["path"] for entry in others])


async def _go(*, desk: Desk, item: Item, ask: AskRow, tools: Literal["flags", "none"]) -> Agent:
    """Desktop main's go check on a Claude Code tab, its folders, its spawn with or without Cowork's tools, and
    its tokens. A tab with no Cowork tools gets no MCP token."""
    session_id = str(uuid4())
    answer = await check(desk.client, session_id=session_id, ask_id=ask.ask_id)
    assert answer.status_code == 200, answer.text
    seq = answer.json()["launch_seq"]
    folders = await _folders(desk=desk, item=item, ask=ask, session_id=session_id)
    spawned = await desk.client.put(HOSTED_TAB_PATH.format(session_id=session_id),
                                    headers={**DESKTOP, LAUNCH_SEQ_HEADER: str(seq)}, json={
        "harness_session_id": str(uuid4()), "pid": 4242, **folders.model_dump(), "resume_effort": None,
        "permission_pick": None, "cowork_tools": tools,
    })
    assert spawned.status_code == 204, spawned.text
    token = None if tools == "none" else await _register_mcp(desk=desk, session_id=session_id, seq=seq)
    return Agent(session_id=session_id, token=token)


async def _codex_go(*, desk: Desk, item: Item, ask: AskRow) -> Agent:
    """Desktop main's go check on a Codex tab, its folders, its process's registration, and its tokens."""
    session_id, seq = await codex_go(desk.client, ask.ask_id)
    folders = await _folders(desk=desk, item=item, ask=ask, session_id=session_id)
    await codex_registers(desk.client, session_id, seq, **folders.model_dump())
    return Agent(session_id=session_id, token=await _register_mcp(desk=desk, session_id=session_id, seq=seq))


async def _step_done(*, desk: Desk, item: Item, **arguments) -> str:
    """The current agent's ``step_done`` over MCP, and the ask it names."""
    assert item.agent is not None and item.agent.token is not None
    receipt = await library_call(desk.hooks, item.agent.token, "step_done", **arguments)
    assert isinstance(receipt, dict) and "gate_ask_id" in receipt, receipt
    return receipt["gate_ask_id"]


async def _signed_off(*, desk: Desk, item: Item) -> None:
    """The current agent's sign-off, and the user's Sign off on it. Start work's carries its draft."""
    assert item.flow_agent is not None
    ask_id = await _step_done(desk=desk, item=item, agent_step="sign_off", summary=SUMMARIES[item.flow_agent])
    await _answer(desk=desk, ask_id=ask_id, decision="sign_off")


def _draft_pr_due(*, desk: Desk, item: Item) -> bool:
    """Whether the user's Sign off on the current agent opened no next-agent ask, as a writer's does while its draft
    PR is due. Such a Sign off carries Cowork's line to the agent (``continue_line``)."""
    assert item.agent is not None
    asks = _asks(desk=desk, item_id=item.item_id).values()
    if any(row.state == "open" and row.handoff and row.handoff["kind"] == "next" for row in asks):
        return False
    signed, = (row for row in asks if row.state == "answered" and row.handoff
               and row.handoff["kind"] == "sign_off" and row.session_id == item.agent.session_id)
    assert signed.handoff.get("continue_line"), signed.handoff
    return True


async def _handed_off(*, desk: Desk, item: Item) -> AskRow:
    """The current agent's sign-off, the user's Sign off on it, and the following agent's ask it leads to. A writer
    whose draft PR is due goes on to its draft PR after Sign off, which then opens no ask (``_draft_pr_due``). Here
    the agent then hands off itself, as it would once its draft PR is open, and the harness opens no draft PR."""
    assert item.flow_agent is not None
    await _signed_off(desk=desk, item=item)
    if _draft_pr_due(desk=desk, item=item):
        await _step_done(desk=desk, item=item, summary=SUMMARIES[item.flow_agent],
                         next=following_agent(work_kind=KIND, flow_agent=item.flow_agent))
    return _open_handoff(desk=desk, item_id=item.item_id, kind="next")


async def _end_agent(*, desk: Desk, session_id: str) -> None:
    """The user's End agent."""
    ended = await desk.client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)
    assert ended.status_code == 204, ended.text


async def _draft(*, desk: Desk, work_kind: WorkKind | None = KIND) -> Draft:
    """A Draft from the Start box, of ``work_kind`` or with no kind, which launches Start work first."""
    created = await desk.client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={
        "request_id": str(uuid4()), "project_id": desk.project_id, "work_kind": work_kind,
        "text": "Add retries to the sync job", "pick": PICK, "memory_level": None,
    })
    assert created.status_code == 201, created.text
    receipt = created.json()
    with read_transaction(db_uri=desk.db_uri) as db:
        card = db.get(AskRow, receipt["proposal_ask_id"])
    return Draft(item=Item(item_id=receipt["id"]), card=card)


async def _branch_start(*, desk: Desk, item: Item, ask: AskRow) -> None:
    """Start on a hand-off to an agent that takes the item's branch, through the branch route, which records the
    go."""
    started = await desk.client.post(f"{FACTORY_WORK_ITEMS_PATH}/{item.item_id}/branch", headers=START, json={
        "ask_id": ask.ask_id, "flow_agent": ask.proposal["flow_agent"], "name": f"work-item-{uuid4().hex[:8]}",
        "environment": {}, "approval": {"decision": "start", "opened_seq": ask.opened_seq, "pick": PICK},
    })
    assert started.status_code == 200, started.text


async def _start(*, desk: Desk, item: Item, ask: AskRow) -> None:
    """Start on a next-agent ask: through the branch route for Build, which takes the item's branch, and through
    the Inbox's answer for any other agent."""
    if ask.proposal["flow_agent"] == "build":
        await _branch_start(desk=desk, item=item, ask=ask)
    else:
        await _answer(desk=desk, ask_id=ask.ask_id, decision="start", pick=PICK)


async def _launched(*, desk: Desk, agent: FlowAgent, tools: Literal["flags", "none"], codex: bool) -> Item:
    """A feature work item whose current agent is ``agent``, each agent before it signed off and its successor
    started from the ask the sign-off opened. ``tools`` and ``codex`` set the current agent's launch alone."""
    item, card = await _draft(desk=desk)
    first = agent == "start_work"
    item.launched(flow_agent="start_work",
                  agent=await _go(desk=desk, item=item, ask=card, tools=tools if first else "flags"))
    for successor in AGENTS[1:AGENTS.index(agent) + 1]:
        ask = await _handed_off(desk=desk, item=item)
        assert ask.proposal["flow_agent"] == successor
        last = successor == agent
        if codex and last:
            await _answer(desk=desk, ask_id=ask.ask_id, decision="start", pick=CODEX)
            item.launched(flow_agent=successor, agent=await _codex_go(desk=desk, item=item, ask=ask))
            continue
        await _start(desk=desk, item=item, ask=ask)
        launched = await _go(desk=desk, item=item, ask=ask, tools=tools if last else "flags")
        item.launched(flow_agent=successor, agent=launched)
    return item


async def _waiting(*, desk: Desk, agent: FlowAgent, wait: Wait) -> Item:
    """An in-progress item whose current agent is ``agent``, with ``wait`` on its session."""
    item = await _launched(desk=desk, agent=agent, tools="none" if wait == "running" else "flags",
                           codex=wait == "plan_open" and agent == "review")
    assert item.agent is not None
    session_id = item.agent.session_id
    if wait == "running":
        pass
    elif wait == "sign_off_open":
        await _step_done(desk=desk, item=item, agent_step="sign_off", summary=SUMMARIES[agent])
    elif wait == "draft_pr_due":
        await _signed_off(desk=desk, item=item)
        assert _draft_pr_due(desk=desk, item=item)
    elif wait == "ended_card":
        await _end_agent(desk=desk, session_id=session_id)
    elif wait == "plan_open" and agent == "build":
        await _step_done(desk=desk, item=item, summary="Two changes", parts=PARTS, next="build")
    elif wait == "plan_open":
        await _step_done(desk=desk, item=item, agent_step="fix_plan", summary=PLAN)
    elif wait == "next_open" and agent == "review":
        # The kind's last agent hands off to the item's close: its final ask.
        await _signed_off(desk=desk, item=item)
        # The historical base's handoff schema predates findings.
        report = {"findings": {"raised": 0, "confirmed": 0, "refuted": 0}} if "findings" in StepDoneInput.model_fields else {}
        await _step_done(desk=desk, item=item, summary=SUMMARIES[agent], next=None, **report)
    elif wait == "go_pending" and agent == "review":
        # The last agent has no next-agent ask to start, so its pending go is its ended card's Rerun.
        await _end_agent(desk=desk, session_id=session_id)
        ended = _open_handoff(desk=desk, item_id=item.item_id, kind="ended")
        await _answer(desk=desk, ask_id=ended.ask_id, decision="rerun", memory_level="warning")
        await _start(desk=desk, item=item, ask=_open_handoff(desk=desk, item_id=item.item_id, kind="next"))
    elif wait in ("next_open", "go_pending", "not_now", "not_now_ended"):
        # The user's Sign off leads to the following agent's ask.
        ask = await _handed_off(desk=desk, item=item)
        if wait == "go_pending":
            await _start(desk=desk, item=item, ask=ask)
        elif wait != "next_open":
            await _answer(desk=desk, ask_id=ask.ask_id, decision="not_now", memory_level="warning")
        if wait == "not_now_ended":
            await _end_agent(desk=desk, session_id=session_id)
    else:
        raise AssertionError(wait)
    return item


async def _closed(*, desk: Desk, agent: FlowAgent, state: WorkItemState) -> Item:
    """An item whose current agent is ``agent``, ended by End agent along with every agent before it, then closed.
    No route combines a work item yet, so a combined item takes its state by hand, its ended card still open."""
    item = await _launched(desk=desk, agent=agent, tools="flags", codex=False)
    for session_id in reversed(item.sessions):
        await _end_agent(desk=desk, session_id=session_id)
    if state == "combined":
        with write_transaction(db_uri=desk.db_uri) as db:
            row = db.get(FactoryWorkItemRow, item.item_id)
            row.state = "combined"
            db.add(row)
        return item
    action = {"done": "done", "dropped": "drop"}[state]
    closed = await desk.client.post(f"{FACTORY_WORK_ITEMS_PATH}/{item.item_id}/{action}", headers=START, json={})
    assert closed.status_code == 200, closed.text
    return item


async def _no_kind(*, desk: Desk, wait: Wait) -> Item:
    """An in-progress item with no kind yet, whose Start work has ``wait`` on its session (``NO_KIND_WAITS``)."""
    assert wait in NO_KIND_WAITS, wait
    item, card = await _draft(desk=desk, work_kind=None)
    item.launched(flow_agent="start_work",
                  agent=await _go(desk=desk, item=item, ask=card, tools="none" if wait == "running" else "flags"))
    assert item.agent is not None
    if wait == "running":
        return item
    await _end_agent(desk=desk, session_id=item.agent.session_id)
    if wait == "go_pending":
        ended = _open_handoff(desk=desk, item_id=item.item_id, kind="ended")
        await _answer(desk=desk, ask_id=ended.ask_id, decision="rerun", memory_level="warning")
        await _start(desk=desk, item=item, ask=_open_handoff(desk=desk, item_id=item.item_id, kind="next"))
    return item


async def build_situation(*, desk: Desk, situation: Situation) -> Item:
    if situation.state == "draft":
        return (await _draft(desk=desk)).item
    if situation.work_kind is None:
        return await _no_kind(desk=desk, wait=situation.wait)
    assert situation.agent is not None
    if situation.state == "in_progress":
        return await _waiting(desk=desk, agent=situation.agent, wait=situation.wait)
    return await _closed(desk=desk, agent=situation.agent, state=situation.state)


def _marks(*, desk: Desk, item_id: str) -> StoreMarks:
    with read_transaction(db_uri=desk.db_uri) as db:
        newest = db.exec(select(FactoryEventRow.seq).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
        asks = db.exec(select(AskRow).where(AskRow.work_item_id == item_id).order_by(col(AskRow.ask_id))).all()
        row = db.get(FactoryWorkItemRow, item_id)
        return StoreMarks(
            newest_seq=newest,
            asks=[(ask.ask_id, ask.state, ask.decision, ask.go_recorded_at, ask.go_used_at) for ask in asks],
            item=(row.state, row.flow_step, row.agent_step),
        )


def _kind(row: AskRow) -> str:
    """An ask's hand-off kind, or its own kind when it carries no hand-off, as a Start box card."""
    return row.handoff["kind"] if row.handoff else row.kind


def _named(*, body: object, before: dict[str, AskRow], after: dict[str, AskRow]) -> str:
    """The body's code and the ask it names, with the ask's id left out: ids are new in every store."""
    if not isinstance(body, dict):
        return ""
    words = []
    code = next((body[key] for key in ("error", "reason", "detail") if key in body), None)
    if isinstance(code, str):
        words.append(code)
    elif code is not None:
        words.append("invalid request")
    ask_id = body.get("ask_id") or body.get("gate_ask_id")
    if isinstance(ask_id, str):
        row = after.get(ask_id) or before.get(ask_id)
        words.append(f"{'held' if ask_id in before else 'opened'} {_kind(row) if row else 'unknown ask'}")
    return " ".join(words)


def _can_start(row: AskRow, *, wanted: FlowAgent) -> bool:
    """Whether the open ask ``row`` can start ``wanted``: a next-agent ask or a first agent's proposal that names
    it, or an ended card whose Rerun runs it again or whose Start runs it next."""
    if row.state != "open" or row.kind != "next_agent":
        return False
    proposed = (row.proposal or {}).get("flow_agent")
    if row.handoff and row.handoff["kind"] == "ended":
        return wanted in (row.handoff["flow_agent"], proposed)
    return proposed == wanted


def _wanted_open(*, cell: Cell, item: Item, asks: dict[str, AskRow]) -> bool:
    if cell.action == "sign_off":
        return item.agent is not None and any(
            row.state == "open" and row.kind == "sign_off" and row.session_id == item.agent.session_id
            for row in asks.values()
        )
    assert cell.wanted is not None
    return any(_can_start(row, wanted=cell.wanted) for row in asks.values())


def _open_by_session(asks: dict[str, AskRow]) -> dict[str | None, int]:
    counts: dict[str | None, int] = {}
    for row in asks.values():
        if row.state == "open" and row.handoff:
            counts[row.session_id] = counts.get(row.session_id, 0) + 1
    return counts


async def _act(*, desk: Desk, cell: Cell, item: Item) -> httpx.Response:
    """The page's action: the gate's sign-off by hand, or Start through the next-agent route."""
    headers = START if cell.proof else NO_PROOF
    if cell.action == "sign_off":
        return await desk.client.post(GATE_PATH.format(work_item_id=item.item_id), headers=headers,
                                      json={"kind": "sign_off"})
    return await desk.client.post(NEXT_AGENT_PATH.format(work_item_id=item.item_id), headers=headers,
                                  json={"flow_agent": cell.wanted})


async def run_cell(*, desk: Desk, cell: Cell) -> CellRun:
    """Build ``cell``'s situation on a new work item, send its action once, and read what it did."""
    item = await build_situation(desk=desk, situation=cell.situation)
    before = _asks(desk=desk, item_id=item.item_id)
    # No situation starts with two open hand-off asks on one session, so the most after the action counts a
    # second one only when the action opened it.
    assert max(_open_by_session(before).values(), default=0) <= 1, cell.id
    marks = _marks(desk=desk, item_id=item.item_id)
    response = await _act(desk=desk, cell=cell, item=item)
    after = _asks(desk=desk, item_id=item.item_id)
    by_session = _open_by_session(after)
    try:
        body = response.json()
    except ValueError:
        body = None
    return CellRun(
        cell=cell, status=response.status_code, answer=_named(body=body, before=before, after=after),
        open_handoffs=sum(by_session.values()), most_on_one_session=max(by_session.values(), default=0),
        opened=sorted(_kind(row) for ask_id, row in after.items() if ask_id not in before),
        wanted_open=_wanted_open(cell=cell, item=item, asks=after),
        wrote=_marks(desk=desk, item_id=item.item_id) != marks,
    )


def cell_runs_fixture(*, commit: str, runs: list[CellRun]) -> CellRuns:
    """``runs`` as a fixture, in ``CELLS`` order."""
    order = {cell: index for index, cell in enumerate(CELLS)}
    return CellRuns(commit=commit, runs=sorted(runs, key=lambda run: order[run.cell]))


async def run_group(*, desk: Desk, group: str) -> list[CellRun]:
    """Every cell of ``group``, in ``CELLS`` order, each on a work item of its own."""
    return [await run_cell(desk=desk, cell=cell) for cell in CELLS if group_of(cell) == group]


_captured: list[CellRun] = []


@pytest.fixture(scope="module")
def _capture_file():
    """Write the fixture once every group ran, and nothing when one failed or was left out."""
    yield
    if len(_captured) == len(CELLS):
        fixture = cell_runs_fixture(commit=os.environ[CAPTURE_COMMIT_VAR], runs=_captured)
        Path(os.environ[CAPTURE_PATH_VAR]).write_text(fixture.model_dump_json(indent=2) + "\n", encoding="utf-8")


@pytest.mark.timeout(600)
@pytest.mark.skipif(CAPTURE_PATH_VAR not in os.environ, reason=f"captures the fixture only with {CAPTURE_PATH_VAR} set")
@pytest.mark.parametrize("group", GROUPS)
async def test_capture_cells(*, desk, _capture_file, group):
    _captured.extend(await run_group(desk=desk, group=group))
