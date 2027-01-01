"""The User story and Findings both-ways set (test_user_story_both_ways.py), and the run that records what each case
did.

A case (``Case``) is one thing an agent or the user sets out to do on one work item, with the label a person would give
it (``Must``): it must work, it must be refused with a reason, or either will do as long as a refusal names its true
cause. No case knows how the code decides, and none calls again after a refusal: what the refusal's reader does next is
the case's ``way_on``. A cell is one case on one harness: an agent's tools go through the hook app's MCP route on Claude
Code and a Codex tab, and through the Anton bridge on Anton, so the cases that a tool decides run on all three. The
user's own saves and answers name no harness, and run once.

Each work item goes the way the user takes it: Start, the go and the launch of Plan, its sign-off, the Build ask, the
branch, and the go of Build, each through the route the window or desktop main calls. The agents are real launches of
those gos. ``Desk`` holds what a cell does and what each call answered. The plan has the shape the start-work skill asks
for (``PLAN``): State is its last section, and Plan leaves it empty.

The base has no ``user_story_update``, so an intent maps to the tool the base offers for it:
- State and the checkboxes go through ``work_item_note_append``, which every agent of the flow had there. Its frame
  told each one to append a few lines of what changed.
- The coordinator's notes for Plan go through ``work_item_note_append`` too. The head keeps them beside the story, with
  ``work_item_suggest``.
- A stage's findings go under ``## Findings`` as ``### Build``, as the base's findings skill wrote them. The head's
  skill writes ``## Build``.
- Plan's ticket sends the draft as its ``description``, as the base's Plan did, at both.

After each cell the run reads both pages as Markdown shows them and records where each text it followed ended
(``Place``), what each call or click answered, and one ``Result``.

Three things have no cell. An Anton agent has no process of its own to end and restore, so the restarts run on Claude
Code and the Codex tab. The Start of a Plan or a Build that the coordinator proposes on a planned work item answers
unsupported_start_proposal at both commits, so no case plans again after Build, or builds after Stop here. Codex ·
MindsHub's go needs a Code service, and its agents call the same tools as a Codex tab's.

This module runs unchanged at the base, so it imports nothing the change adds. To capture a base, export the commit
with ``git archive``, copy this file into its tests/factory, and run this file there as a test file with
USER_STORY_BOTH_WAYS_CAPTURE naming the fixture's path and USER_STORY_BOTH_WAYS_COMMIT the full commit. The capture runs
in one process.
"""

import asyncio
import json
import os
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, get_args
from uuid import uuid4

import httpx
import pytest
from markdown_it import MarkdownIt
from pydantic import BaseModel, ConfigDict
from sqlmodel import SQLModel

import cowork
from cowork.coding.project_models import RepositoryResource
from cowork.db import session as db_session
from cowork.factory import anton_launch, launch_routes, mcp_tools
from cowork.factory.anton_bridge import agent_scope, agent_tools
from cowork.factory.ask_records import Ask
from cowork.factory.contract import FACTORY_LIBRARY_PAGES_PATH, FACTORY_WORK_ITEMS_PATH, GO_CHECK_PATH, HOSTED_TAB_PATH
from cowork.factory.event_stream import append_event
from cowork.factory.events import HarnessPick, SessionLaunching, SessionLaunchingData
from cowork.factory.go_records import GoPick
from cowork.factory.models import AskRow, FactorySessionRow
from cowork.factory.records import launch_pick
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import FLOW_AGENT_LABELS
from cowork.factory.work_items import get_work_item, join_work_item
from cowork.factory.write_path import write_transaction
from cowork.models.conversation import Conversation
from cowork.models.message import Message
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_hosted_tab_relaunch as tabs
from tests.factory import test_linear_handoff, test_start_box
from tests.factory.conftest import FactoryHome
from tests.factory.draft_pr_world import BRIDGE
from tests.factory.test_launch_go import DESKTOP, OWNER, WINDOW
from tests.factory.test_linear_provider import LinearService
from tests.factory.test_session_end import Store, open_ask
from tests.factory.test_start_box import START
from tests.factory.test_worktrees import make_repository

caller = mcp.caller
api = test_start_box.api
linear_project = test_linear_handoff.linear_project

CAPTURE_VAR = "USER_STORY_BOTH_WAYS_CAPTURE"
COMMIT_VAR = "USER_STORY_BOTH_WAYS_COMMIT"

Harness = Literal["claude_code", "codex_tab", "anton"]
HARNESSES: tuple[Harness, ...] = get_args(Harness)
#: ``say why``: the case may work or be refused, and a refusal says what stopped it and what to do.
Must = Literal["work", "refuse", "say why"]
#: ``done``: what the case set out to do is on the page or in the ticket, and every text it followed is where it was.
#: ``elsewhere``: the text was saved, but not as what the case set out to do. ``refused``: the answer said no, and
#: the pages stayed as they were. ``lost``: a text the case followed isn't where it belongs (``Followed``).
Result = Literal["done", "elsewhere", "refused", "lost"]
Place = Literal["User story", "Findings", "ticket", "an older version", "nowhere"]

#: What the run writes for a tool that Anton's chat doesn't list, so its model has nothing to call. Over MCP the same
#: call gets the server's own refusal.
NOT_OFFERED = "(the agent has no such tool)"
#: Whether this commit offers a tool for State and the checkboxes.
HAS_STORY_TOOL = "user_story_update" in mcp_tools.TOOLS

RETRIES = "It retries a failed batch three times."
SHOWS = "It shows the error in the run's log."
#: A plan as the start-work skill asks for it: its sections in their order, with State last and empty.
PLAN = f"""## Story

The person on call wants the nightly sync to go on after an error.

## Why this matters

One bad batch costs the whole night.

## What happens today

The sync stops at the first error.

## What should happen

It tries the batch again, and then goes on with the next one.

## Scope

In scope: `sync/run.py`. Out of scope: the hourly sync.

## Security

Nothing new is exposed.

## Acceptance criteria

- [ ] {RETRIES}
- [ ] {SHOWS}
- [ ] A finished run says how many batches it retried.

## How to test

Run `make sync` with one bad batch.

## Definition of done

- [ ] The checks pass.

## Links

- [The run that failed](https://example.org/runs/41)

## State
"""
REQUEST = "Make the nightly sync go on after an error"
BUILT = "The retry is written and its tests pass. The run's summary is next."
#: The bytes of a credential's shape, which no page may hold.
KEY_LINE = "The run used\nAPI_KEY=sample-value"
#: What the user types on a page.
NOTE = "Ask the data team before the first run."


class Attempt(BaseModel):
    """One tool call or click: who made it, through what, and the answer. ``said`` is a refusal's own words, or
    ``NOT_OFFERED``. ``names`` is the version whose text the reader is told isn't on the page anymore: the one a save's
    answer passed over, or the one the signed card says the plan replaces."""

    by: str
    through: str
    saved: bool
    said: str | None = None
    names: int | None = None


class Section(BaseModel):
    """One section of a page, as Markdown shows it: a level 1 or 2 heading and the text down to the next one."""

    heading: str
    text: str


class Outcome(BaseModel):
    """What one cell did."""

    case: str
    harness: Harness | None
    result: Result
    #: Whether what the case set out to do is there, whatever became of the texts it followed.
    held: bool
    attempts: list[Attempt]
    #: Each text the case followed, by its name, and the pages that show it at the end.
    texts: dict[str, list[Place]]
    story: list[Section]
    findings: list[Section]
    ticket: str | None
    #: What the refusal's way on did: the calls after it, and whether the intent then reached a page. None with none.
    way_on: list[Attempt] | None = None
    way_on_worked: bool | None = None


class Outcomes(BaseModel):
    """A column of the table: every cell's outcome in ``CELLS`` order, with the commit they ran at."""

    commit: str
    outcomes: list[Outcome]


class Followed(BaseModel):
    """A text the case follows. ``at`` is where it belongs once the case is over, or None when any page or the ticket
    will do."""

    text: str
    at: Place | None = "User story"

    def gone(self, places: list[Place]) -> bool:
        return self.at not in places if self.at is not None else places[0] in ("an older version", "nowhere")


@dataclass
class Agent:
    """An agent a go launched, or one the case planted beside it."""

    flow_agent: str
    harness: Harness
    session_id: str
    launch_seq: int
    token: str
    tab: tabs.Agent | None = None


_IDS = re.compile(r"\b(?:pg_[0-9a-f]+|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\b")
_TIMES = re.compile(r"\b\d{4}-\d{2}-\d{2} \d{2}:\d{2}\b")
_MARKDOWN = MarkdownIt()
_CHECKBOX = re.compile(r"\[([ xX])\][ \t]+(.*)", re.DOTALL)


def same_each_run(text: str) -> str:
    """``text`` with each id and each time of day written the same way in every run."""
    return _TIMES.sub("<time>", _IDS.sub("<id>", text))


def sections(markdown: str) -> list[Section]:
    """The page's level 1 and 2 sections as Markdown reads them, so a heading in a code block is none."""
    lines = markdown.splitlines()
    tokens = _MARKDOWN.parse(markdown)
    marks = [(token.map[0], token.map[1], tokens[index + 1].content) for index, token in enumerate(tokens)
             if token.type == "heading_open" and token.tag in ("h1", "h2") and token.level == 0]
    starts = [(0, 0, ""), *marks] if not marks or marks[0][0] > 0 else marks
    ends = [start for start, _, _ in starts[1:]] + [len(lines)]
    return [Section(heading=heading, text=same_each_run("\n".join(lines[body:end]).strip()))
            for (_, body, heading), end in zip(starts, ends, strict=True)]


def checkboxes(markdown: str) -> dict[str, set[bool]]:
    """Every checkbox under Acceptance criteria that Markdown shows as a list item, by its text on one line, and whether
    it is ticked. Two copies of a criterion can read both ways."""
    boxes: dict[str, set[bool]] = {}
    for section in sections(markdown):
        if section.heading != "Acceptance criteria":
            continue
        tokens = _MARKDOWN.parse(section.text)
        for index, token in enumerate(tokens):
            if token.type == "list_item_open" and tokens[index + 2].type == "inline":
                if found := _CHECKBOX.match(tokens[index + 2].content):
                    boxes.setdefault(" ".join(found[2].split()), set()).add(found[1] != " ")
    return boxes


@dataclass
class Desk:
    """One work item of the test's account, with the window, the agents and the texts the case follows."""

    web: httpx.AsyncClient
    tools: httpx.AsyncClient
    db_uri: str
    project_id: str
    harness: Harness
    home: FactoryHome
    linear: LinearService | None = None
    item_id: str = ""
    #: The agent a refusal's way on goes through.
    last_agent: Agent | None = None
    #: The create call that waits on the ticket's card, for its way on.
    open_ticket: asyncio.Task | None = None
    #: What an agent's own read of the work item answered.
    read: str = ""
    attempts: list[Attempt] = field(default_factory=list)
    followed: dict[str, Followed] = field(default_factory=dict)

    def follow(self, name: str, text: str, at: Place | None = "User story") -> None:
        self.followed[name] = Followed(text=text, at=at)

    # What the user does in the window.

    async def start(self, *, kind: str = "feature", text: str = REQUEST) -> Agent:
        """Start on New work item, and the Plan its go launches."""
        started = await self.web.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={
            "request_id": str(uuid4()), "project_id": self.project_id, "work_kind": kind, "text": text,
            "pick": self._pick(), "memory_level": "warning",
        })
        assert started.status_code == 201, started.text
        self.item_id = started.json()["id"]
        return await self._go(ask_id=started.json()["proposal_ask_id"], flow_agent="start_work")

    def _pick(self) -> dict:
        model = {"claude_code": test_start_box.PICK["model"], "codex_tab": None, "anton": "claude-sonnet-5-5"}
        pick = {"harness": self.harness, "model": model[self.harness], "effort": "high", "ultracode": False}
        return {**test_start_box.PICK, **pick} if self.harness == "claude_code" else pick

    async def _go(self, *, ask_id: str, flow_agent: str, writer: dict | None = None) -> Agent:
        """Desktop main's own steps of a go: the folders, the check, and the tab it spawned."""
        session_id = str(uuid4())
        prepared = await self.web.post("/api/v1/factory/worktrees", headers=WINDOW, json={
            "work_item_id": self.item_id, "session_id": session_id, "flow_agent": flow_agent, "env": {},
            **(writer or {}),
        })
        assert prepared.status_code == 200, prepared.text
        folders = prepared.json()["worktrees"]
        version = {"claude_code": "2.1.336", "codex_tab": "0.175.0", "anton": None}[self.harness]
        go = await self.web.post(GO_CHECK_PATH, headers=DESKTOP, json={
            "ask_id": ask_id, "session_id": session_id, "telemetry": "cowork", "harness_version": version,
            "harness": self.harness,
        })
        assert go.status_code == 200, go.text
        tab, seq = None, go.json()["launch_seq"]
        if self.harness != "anton":
            tab = tabs.Agent(session_id=session_id, launch_seq=seq, conversation=str(uuid4()))
            spawned = await self.web.put(
                HOSTED_TAB_PATH.format(session_id=session_id), headers=tabs.seq_headers(seq=seq), json={
                    "harness_session_id": tab.conversation, "pid": tabs.PID, "cwd": folders[0]["path"],
                    "worktree": folders[0]["worktree_id"], "extra_dirs": [each["path"] for each in folders[1:]],
                    "resume_effort": None, "permission_pick": go.json()["permission_mode"], "cowork_tools": "flags",
                })
            assert spawned.status_code == 204, spawned.text
        _, token = test_linear_handoff.agent(db_uri=self.db_uri, session_id=session_id)
        return Agent(flow_agent=flow_agent, harness=self.harness, session_id=session_id, launch_seq=seq, token=token,
                     tab=tab)

    def cards(self, kind: str) -> list[Ask]:
        return [ask for ask in read_factory_state(db_uri=self.db_uri).open_asks
                if ask.work_item_id == self.item_id and ask.kind == kind]

    async def answer(self, card: Ask, **body) -> Attempt:
        """The user's click on an open card, which carries the opening the window drew."""
        posted = await self.web.post(f"/api/v1/factory/asks/{card.ask_id}/answer", headers=START, json=body)
        then = card.handoff.then if card.handoff is not None else None
        return self._clicked(through=body.get("decision", "answer"), response=posted,
                             names=getattr(then, "replaces_edit", None))

    async def pass_card(self, kind: str, decision: str, **more) -> None:
        """A click on the user's way to what the case is about, which the case doesn't record."""
        card, = self.cards(kind)
        posted = await self.web.post(f"/api/v1/factory/asks/{card.ask_id}/answer", headers=START, json={
            "decision": decision, "opened_seq": card.opened_seq, **more})
        assert posted.status_code == 200, posted.text

    async def mark_done(self) -> None:
        """The user's Done on the work item, and their yes to the confirm that names its running agent."""
        path = f"{FACTORY_WORK_ITEMS_PATH}/{self.item_id}/done"
        asked = await self.web.post(path, headers=START, json={})
        assert asked.status_code == 200, asked.text
        done = await self.web.post(path, headers=START, json={
            "confirm": True, "confirmation_token": asked.json()["confirmation_token"]})
        assert done.status_code == 200 and self.item.state == "done", done.text

    async def sign_off(self) -> Attempt:
        card, = self.cards("sign_off")
        return await self.answer(card, decision="sign_off", opened_seq=card.opened_seq)

    async def launch_next(self, flow_agent: str, *, holder: Agent | None = None) -> Agent:
        """Start on the open ask of the agent after, and the agent its go launches. Build's and Debug's Start makes the
        work item's branch."""
        card, = self.cards("next_agent")
        assert card.proposal.flow_agent == flow_agent
        approval = {"decision": "start", "opened_seq": card.opened_seq, "pick": self._pick()}
        if card.handoff is not None and card.handoff.sent_back == "starts":
            approval["by_send_back"] = True
        if flow_agent in ("build", "debug"):
            started = await self.web.post(f"{FACTORY_WORK_ITEMS_PATH}/{self.item_id}/branch", headers=START, json={
                "ask_id": card.ask_id, "flow_agent": flow_agent, "name": f"sync-{self.item_id[:8]}", "environment": {},
                "approval": approval,
            })
        else:
            started = await self.web.post(f"/api/v1/factory/asks/{card.ask_id}/answer", headers=START, json=approval)
        assert started.status_code == 200, started.text
        if flow_agent == "answer":
            return await self._go(ask_id=card.ask_id, flow_agent=flow_agent)
        if holder is not None:
            # The agent before ended its turn, so the Start takes the folder from it. Its session stays open.
            with write_transaction(db_uri=self.db_uri) as db:
                row = db.get(FactorySessionRow, holder.session_id)
                row.projection = {**row.projection, "state": "idle", "state_since": datetime.now(UTC).isoformat()}
                db.add(row)
        return await self._go(ask_id=card.ask_id, flow_agent=flow_agent, writer={
            "ask_id": card.ask_id, "opened_seq": card.opened_seq,
            "expected_holder_session_id": holder.session_id if holder is not None else None,
        })

    async def page(self, page_id: str) -> dict:
        read = await self.web.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}", headers=START)
        assert read.status_code == 200, read.text
        return read.json()

    async def story(self) -> dict:
        return await self.page(self.item.notes_page_id)

    async def save(self, markdown: str, *, base: int | None = None, page_id: str | None = None) -> Attempt:
        """The user's save of the User story, or of ``page_id``, from the window's editor, opened at ``base`` or at the
        newest version."""
        page_id = page_id or self.item.notes_page_id
        base = base or (await self.page(page_id))["version"]
        posted = await self.web.post(
            f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/versions", headers=START,
            json={"base_version": base, "body_markdown": markdown, "save_id": str(uuid4())})
        return self._clicked(through="save", response=posted,
                             names=posted.json()["concurrent_with"] if posted.is_success else None)

    async def restore(self, version: int) -> Attempt:
        base = (await self.story())["version"]
        posted = await self.web.post(
            f"{FACTORY_LIBRARY_PAGES_PATH}/{self.item.notes_page_id}/versions/{version}/restore", headers=START,
            json={"base_version": base, "restore_id": str(uuid4())})
        return self._clicked(through="restore", response=posted)

    def _clicked(self, *, through: str, response: httpx.Response, names: int | None = None) -> Attempt:
        saved = response.is_success
        made = Attempt(by="user", through=through, saved=saved, names=names if saved else None,
                       said=None if saved else f"{response.status_code} {same_each_run(response.text)}")
        self.attempts.append(made)
        return made

    # What an agent does.

    async def call(self, agent: Agent, tool: str, **arguments) -> Attempt:
        """One tool call of the agent, whose answer the case records."""
        answer = await self.ask(agent, tool, **arguments)
        made = Attempt(by=agent.flow_agent, through=tool, saved=not isinstance(answer, str),
                       said=same_each_run(answer) if isinstance(answer, str) else None)
        self.attempts.append(made)
        return made

    async def ask(self, agent: Agent, tool: str, **arguments) -> dict | str:
        """The tool's answer, or a refusal's text as the agent reads it."""
        if agent.harness != "anton":
            answer = await mcp.library_call(self.tools, agent.token, tool, **arguments)
            return json.dumps(answer, ensure_ascii=False) if isinstance(answer, dict) and "error" in answer else answer
        offered = {each.name: each for each in agent_tools(
            scope=agent_scope(db_uri=self.db_uri, session_id=agent.session_id), session_id=agent.session_id)}
        if tool not in offered:
            return NOT_OFFERED
        outcome = await offered[tool].handler(None, arguments)
        return json.loads(outcome.content) if outcome.ok else outcome.content

    async def draft(self, plan: Agent, markdown: str = PLAN) -> None:
        reported = await self.ask(plan, "step_done", agent_step="sign_off", summary=markdown)
        assert isinstance(reported, dict), reported

    async def signed(self, *, draft: str = PLAN, kind: str = "feature", text: str = REQUEST) -> Agent:
        """A work item whose Plan is signed off, and that Plan's agent."""
        plan = await self.start(kind=kind, text=text)
        await self.draft(plan, draft)
        clicked = await self.sign_off()
        assert clicked.saved, clicked.said
        self.attempts.clear()
        return plan

    async def building(self, *, draft: str = PLAN) -> Agent:
        await self.signed(draft=draft)
        return await self.launch_next("build")

    async def update(self, agent: Agent, *, state: str | None = None, checks: dict[str, bool] | None = None) -> Attempt:
        """The agent's State and checkboxes: ``user_story_update``, or at the base an append of the same lines, with
        State under its heading."""
        if HAS_STORY_TOOL:
            sent: dict[str, object] = {} if state is None else {"state": state}
            if checks is not None:
                sent["checks"] = [{"criterion": each, "met": met} for each, met in checks.items()]
            return await self.call(agent, "user_story_update", **sent)
        lines = [f"- [{'x' if met else ' '}] {each}" for each, met in (checks or {}).items()]
        if state is not None and not state.startswith("## State"):
            state = f"## State\n\n{state}"
        parts = [*(["\n".join(lines)] if lines else []), *([state] if state is not None else [])]
        return await self.call(agent, "work_item_note_append", work_item_id=self.item_id, markdown="\n\n".join(parts))

    async def note(self, coordinator: Agent, notes: str) -> Attempt:
        """What the coordinator knows about the work item, for its Plan: the suggestion's notes, or at the base an
        append."""
        if HAS_STORY_TOOL:
            return await self.call(coordinator, "work_item_suggest", work_item_id=self.item_id, work_kind="feature",
                                   reason="It adds a retry", notes=notes)
        return await self.call(coordinator, "work_item_note_append", work_item_id=self.item_id, markdown=notes)

    async def findings(self, agent: Agent) -> dict:
        read = await self.ask(agent, "library_read", address=self.item.findings_page_id)
        assert isinstance(read, dict), read
        return read

    async def write_findings(self, agent: Agent, edit: Callable[[str], str]) -> Attempt:
        """The agent reads its work item's Findings, edits the whole Markdown and saves it, as its skill says."""
        read = await self.findings(agent)
        return await self.call(
            agent, "library_write", kind="findings", title="Findings", page_id=self.item.findings_page_id,
            base_version=read["version"], markdown=edit(read["markdown"]), summary="The stage's own section")

    # What the case follows, and what the pages show.

    @property
    def item(self):
        return get_work_item(db_uri=self.db_uri, owner_user_id=OWNER, work_item_id=self.item_id)

    async def findings_text(self) -> str:
        """The Findings as the window shows them. A to-do has none."""
        page_id = self.item.findings_page_id
        return "" if page_id is None else (await self.page(page_id))["body_markdown"]

    async def versions(self) -> list[str]:
        """Every version of the User story, oldest first."""
        path = f"{FACTORY_LIBRARY_PAGES_PATH}/{self.item.notes_page_id}/versions"
        newest = (await self.story())["version"]
        read = [await self.web.get(f"{path}/{version}", headers=START) for version in range(1, newest + 1)]
        return [each.json()["body_markdown"] for each in read]

    @property
    def ticket(self) -> str | None:
        """The description of the ticket Linear got, or None with no ticket."""
        posts = self.linear.posts if self.linear is not None else []
        return posts[-1][1]["input"]["description"] if posts else None

    async def pages(self) -> "Pages":
        return Pages(
            story=(await self.story())["body_markdown"], findings=await self.findings_text(), ticket=self.ticket,
            asked=[question.text for card in self.cards("question") for question in card.questions], read=self.read)

    async def places(self) -> dict[str, list[Place]]:
        *older, story = await self.versions()
        findings = await self.findings_text()
        placed = {}
        now: list[tuple[Place, str]] = [("User story", story), ("Findings", findings), ("ticket", self.ticket or "")]
        for name, each in self.followed.items():
            on = [place for place, page in now if each.text in page]
            placed[name] = on or (["an older version"] if any(each.text in page for page in older) else ["nowhere"])
        return placed


def own_section(agent: str, text: str) -> str:
    """A stage's section of the Findings, as this commit's findings skill writes it."""
    return f"## {agent}\n\n{text}" if HAS_STORY_TOOL else f"### {agent}\n\n{text}"


def with_section(markdown: str, section: str) -> str:
    """The Findings with ``section`` after the stages' sections: above the questions and the change log."""
    below = [at for heading in ("\n## Needs your word", "\n## Change log") if (at := markdown.find(heading)) >= 0]
    if not below:
        return f"{markdown.rstrip()}\n\n{section}\n"
    return f"{markdown[:min(below)].rstrip()}\n\n{section}\n{markdown[min(below):]}"


class Pages(BaseModel):
    """What the case left: both pages, the ticket's text, the questions on open cards, and what an agent read last."""

    story: str
    findings: str
    ticket: str | None
    asked: list[str]
    read: str


class Want(BaseModel):
    """What the case sets out to do, read off the pages: a State section that holds exactly ``text``, a checkbox that
    reads ``met``, a stage's text in the Findings, a question the user is asked, the User story's text or its whole, the
    ticket's whole text, or what an agent's own read answers."""

    model_config = ConfigDict(frozen=True)

    where: Literal["State", "criterion", "Findings", "asked", "story holds", "story is", "ticket is", "agent reads"]
    text: str
    met: bool | None = None

    def holds(self, pages: Pages) -> bool:
        match self.where:
            case "State":
                # Two State sections with text leave the reader to guess which one is true. An empty one doesn't.
                states = [each.text for each in sections(pages.story) if each.heading == "State" and each.text]
                return states == [self.text]
            case "criterion":
                return checkboxes(pages.story).get(self.text) == {self.met}
            case "Findings":
                return self.text in pages.findings
            case "asked":
                return self.text in pages.asked
            case "story holds":
                return self.text in pages.story
            case "story is":
                return pages.story.strip() == self.text.strip()
            case "ticket is":
                return pages.ticket is not None and pages.ticket.strip() == self.text.strip()
            case "agent reads":
                return self.text in pages.read


#: A case's own steps, which return what it set out to do.
Run = Callable[[Desk], Awaitable[list[Want]]]


@dataclass(frozen=True)
class Case:
    id: str
    intent: str
    must: Must
    run: Run
    harnesses: tuple[Harness, ...]
    #: Whether the cell names its harness, since the harness's own path to the tool or the launch takes part.
    by_harness: bool
    #: Whether the Project has a Linear team, so Plan creates the ticket after Sign off.
    linear: bool
    #: What the reader of a refusal does next, which returns what it set out to do.
    way_on: Run | None

    @property
    def cells(self) -> list[tuple[Harness, str]]:
        return [(harness, f"{self.id}-{harness}" if self.by_harness else self.id) for harness in self.harnesses]


CASES: list[Case] = []


def case(must: Must, intent: str, *, every_harness: bool = False, harnesses: tuple[Harness, ...] = (),
         linear: bool = False, way_on: Run | None = None) -> Callable[[Run], Run]:
    """Add the function as the case of its name. With no harness named, it runs once, on Claude Code."""
    named = HARNESSES if every_harness else harnesses

    def add(run: Run) -> Run:
        CASES.append(Case(id=run.__name__, intent=intent, must=must, run=run, linear=linear, way_on=way_on,
                          harnesses=named or ("claude_code",), by_harness=bool(named)))
        return run

    return add


# Must work: State and the checkboxes.

@case("work", "Build sets State to where its work stands", every_harness=True)
async def state_set(desk: Desk) -> list[Want]:
    build = await desk.building()
    desk.follow("the state", BUILT)
    await desk.update(build, state=BUILT)
    return [Want(where="State", text=BUILT)]


@case("work", "Build checks a criterion it met", every_harness=True)
async def criterion_checked(desk: Desk) -> list[Want]:
    build = await desk.building()
    await desk.update(build, checks={RETRIES: True})
    return [Want(where="criterion", text=RETRIES, met=True), Want(where="criterion", text=SHOWS, met=False)]


@case("work", "Build sets State and checks two criteria in one call, one of them wrapped over two lines",
      every_harness=True)
async def state_and_a_wrapped_criterion(desk: Desk) -> list[Want]:
    wrapped = "It retries a failed batch three times, and the run\n  then goes on with the next batch."
    whole = " ".join(wrapped.split())
    build = await desk.building(draft=PLAN.replace(RETRIES, wrapped))
    desk.follow("the state", BUILT)
    await desk.update(build, state=BUILT, checks={whole: True, SHOWS: True})
    return [Want(where="State", text=BUILT), Want(where="criterion", text=whole, met=True),
            Want(where="criterion", text=SHOWS, met=True)]


@case("work", "Build unchecks a criterion the user ticked, once it broke again")
async def criterion_unchecked(desk: Desk) -> list[Want]:
    build = await desk.building()
    assert (await desk.save(PLAN.replace(f"- [ ] {SHOWS}", f"- [x] {SHOWS}"))).saved
    await desk.update(build, checks={SHOWS: False})
    return [Want(where="criterion", text=SHOWS, met=False), Want(where="criterion", text=RETRIES, met=False)]


@case("work", "Build updates a story the user rewrote after Sign off, and checks the criterion they added")
async def state_on_a_story_the_user_rewrote(desk: Desk) -> list[Want]:
    build = await desk.building()
    rewritten = f"""# The nightly sync goes on after an error

I only care about the nightly run. Leave the hourly one alone.

## Acceptance criteria

- [ ] The nightly run ends even when a batch fails.
- [ ] The hourly run is unchanged.

## State

Waiting for Build.

## My notes

{NOTE}
"""
    desk.follow("the user's first line", "I only care about the nightly run.")
    desk.follow("the user's notes", NOTE)
    desk.follow("the state", BUILT)
    assert (await desk.save(rewritten)).saved
    await desk.update(build, state=BUILT, checks={"The hourly run is unchanged.": True})
    # The line the user typed under State stays below the agent's.
    return [Want(where="State", text=f"{BUILT}\n\nWaiting for Build."),
            Want(where="criterion", text="The hourly run is unchanged.", met=True)]


@case("work", "Build checks a criterion in the bullets and checkboxes Linear saves")
async def checkboxes_as_linear_saves_them(desk: Desk) -> list[Want]:
    build = await desk.building()
    linear = PLAN.replace(f"- [ ] {SHOWS}", f"- [x] {SHOWS}").replace("\n- ", "\n* ")
    assert (await desk.save(linear)).saved
    desk.follow("the state", BUILT)
    await desk.update(build, state=BUILT, checks={RETRIES: True, SHOWS: False})
    return [Want(where="State", text=BUILT), Want(where="criterion", text=RETRIES, met=True),
            Want(where="criterion", text=SHOWS, met=False)]


FENCED = "Two checks are left:\n\n- ```sh\n  pytest -q tests/sync\n  ```\n- The run's summary."


async def _building_above_the_users_section(desk: Desk) -> Agent:
    """A Build whose user added a section of their own to the plan's end, below State."""
    build = await desk.building()
    assert (await desk.save(f"{PLAN}\n## My notes\n\n{NOTE}\n")).saved
    desk.follow("the user's section", f"## My notes\n\n{NOTE}")
    return build


@case("work", "Build puts a closed code block inside a list in State")
async def state_with_a_code_block_in_a_list(desk: Desk) -> list[Want]:
    build = await _building_above_the_users_section(desk)
    desk.follow("the state", FENCED)
    await desk.update(build, state=FENCED)
    return [Want(where="State", text=FENCED)]


@case("work", "Build replaces a State that held a code block, and the user's section below it stays")
async def state_replaced_after_a_code_block(desk: Desk) -> list[Want]:
    build = await _building_above_the_users_section(desk)
    desk.follow("the state", BUILT)
    await desk.update(build, state=FENCED)
    await desk.update(build, state=BUILT)
    return [Want(where="State", text=BUILT)]


REVIEWED = "Review found one retry that never ends."


@case("work", "Review writes State after Build did")
async def state_of_the_next_stage(desk: Desk) -> list[Want]:
    build = await desk.building()
    await desk.update(build, state=BUILT)
    review = await reviewing(desk, build)
    desk.follow("Review's state", REVIEWED)
    await desk.update(review, state=REVIEWED)
    return [Want(where="State", text=REVIEWED)]


@case("work", "Debug sets State on a bug's story")
async def state_by_debug(desk: Desk) -> list[Want]:
    await desk.signed(kind="debug")
    debug = await desk.launch_next("debug")
    desk.follow("the state", BUILT)
    await desk.update(debug, state=BUILT, checks={RETRIES: True})
    return [Want(where="State", text=BUILT), Want(where="criterion", text=RETRIES, met=True)]


@case("work", "Answer sets State on a General work item's story")
async def state_by_answer(desk: Desk) -> list[Want]:
    await desk.signed(kind="general")
    answer = await desk.launch_next("answer")
    desk.follow("the state", BUILT)
    await desk.update(answer, state=BUILT)
    return [Want(where="State", text=BUILT)]


@case("work", "Build sets State on a signed plan that has no State section")
async def state_on_a_plan_with_none(desk: Desk) -> list[Want]:
    build = await desk.building(draft="# Retry the sync\n\nRetry a failed batch three times, then go on.")
    desk.follow("the state", BUILT)
    await desk.update(build, state=BUILT)
    return [Want(where="State", text=BUILT)]


DESIGN = "The run keeps the batches it retried in `sync/state.json`."


async def _state_beside_a_design_part(desk: Desk, plan: str) -> list[Want]:
    """The plan's design has a level 3 part named State, which isn't where the work stands."""
    after = "It tries the batch again, and then goes on with the next one."
    build = await desk.building(draft=plan.replace(after, f"{after}\n\n### State\n\n{DESIGN}"))
    desk.follow("the plan's design", DESIGN)
    desk.follow("the state", BUILT)
    await desk.update(build, state=BUILT)
    return [Want(where="State", text=BUILT)]


@case("work", "Build sets State on a signed plan whose design has a level 3 part named State")
async def state_beside_a_design_part_named_state(desk: Desk) -> list[Want]:
    return await _state_beside_a_design_part(desk, PLAN)


@case("work", "The same, on a plan signed before the start-work skill asked for a State section")
async def state_on_an_older_plan_with_a_design_part_named_state(desk: Desk) -> list[Want]:
    return await _state_beside_a_design_part(desk, PLAN.removesuffix("\n## State\n"))


LINKED = "The retry is written. PR: [example/parser#12](https://github.com/example/parser/pull/12), open."


@case("work", "Build adds its PR's link to State after its own sign-off", every_harness=True)
async def state_after_own_sign_off(desk: Desk) -> list[Want]:
    build = await desk.building()
    await sign_build_off(desk, build)
    desk.follow("the state", LINKED)
    await desk.update(build, state=LINKED)
    return [Want(where="State", text=LINKED)]


@case("work", "Review writes State after its own sign-off")
async def review_state_after_its_sign_off(desk: Desk) -> list[Want]:
    review = await reviewing(desk, await desk.building())
    reported = await desk.ask(review, "step_done", agent_step="sign_off", summary="No findings.", open_high_findings=0)
    assert isinstance(reported, dict), reported
    await desk.pass_card("sign_off", "sign_off")
    waits = "The PR waits for its reviewers."
    desk.follow("the state", waits)
    await desk.update(review, state=waits)
    return [Want(where="State", text=waits)]


async def _state_of(desk: Desk, state: str) -> list[Want]:
    """Build sends ``state``, whose text a rule could take for something else."""
    desk.last_agent = build = await desk.building()
    desk.follow("the state", state)
    await desk.update(build, state=state)
    return [Want(where="State", text=state)]


@case("work", "Build's State names a setting and its value")
async def state_that_names_a_setting(desk: Desk) -> list[Want]:
    return await _state_of(desk, "The retry count is a setting now: `SYNC_RETRIES=3`.")


async def the_state_in_other_words(desk: Desk) -> list[Want]:
    """The refusal asks for the line with no value after the name."""
    reworded = "The retry ends before the token does, which lasts ten minutes."
    await desk.update(desk.last_agent, state=reworded)
    return [Want(where="State", text=reworded)]


@case("work", "Build's State names how long a token lasts", way_on=the_state_in_other_words)
async def state_that_names_a_tokens_lifetime(desk: Desk) -> list[Want]:
    return await _state_of(desk, "The retry ends before the token does, with `SYNC_TOKEN_TTL=600`.")


@case("work", "Build's State says in words what waits on a token", way_on=the_state_in_other_words)
async def state_that_waits_on_a_token(desk: Desk) -> list[Want]:
    return await _state_of(desk, "Waiting on the token: the user makes it in Linear.")


@case("work", "Build's State has a level 3 heading")
async def state_with_a_smaller_heading(desk: Desk) -> list[Want]:
    return await _state_of(desk, "The retry is written.\n\n### Left to do\n\n- The run's summary.")


@case("work", "Build's State shows a file whose text has a level 2 heading, in a code block")
async def state_with_a_heading_in_a_code_block(desk: Desk) -> list[Want]:
    return await _state_of(desk, "The run's summary now reads:\n\n```md\n## Retries\n\n3 batches\n```")


@case("work", "Build sends State with the section's own heading, as the page shows it")
async def state_with_its_own_heading(desk: Desk) -> list[Want]:
    build = await desk.building()
    desk.follow("the state", BUILT)
    await desk.update(build, state=f"## State\n\n{BUILT}")
    return [Want(where="State", text=BUILT)]


async def the_rule_below_a_blank_line(desk: Desk) -> list[Want]:
    apart = "The retry is written.\n\n---\n\nReview is next."
    await desk.update(desk.last_agent, state=apart)
    return [Want(where="State", text=apart)]


@case("say why", "Build's State has a rule right under a line of text, which Markdown reads as a heading",
      way_on=the_rule_below_a_blank_line)
async def state_with_a_rule(desk: Desk) -> list[Want]:
    desk.last_agent = build = await desk.building()
    ruled = "The retry is written.\n---\nReview is next."
    desk.follow("the state", ruled)
    await desk.update(build, state=ruled)
    return [Want(where="story holds", text=ruled)]


@case("work", "Build sets State and checks a criterion on a story with eighty criteria")
async def state_on_a_long_story(desk: Desk) -> list[Want]:
    more = "\n".join(f"- [ ] Table {number} keeps every row it had before the sync ran." for number in range(1, 78))
    build = await desk.building(draft=PLAN.replace("- [ ] A finished run", f"{more}\n- [ ] A finished run"))
    desk.follow("the state", BUILT)
    await desk.update(build, state=BUILT, checks={"Table 41 keeps every row it had before the sync ran.": True})
    return [Want(where="State", text=BUILT),
            Want(where="criterion", text="Table 41 keeps every row it had before the sync ran.", met=True),
            Want(where="criterion", text="Table 4 keeps every row it had before the sync ran.", met=False)]


@case("work", "The Build that owns a split sets State while the Build of a part runs")
async def state_by_the_build_that_owns_a_split(desk: Desk) -> list[Want]:
    owner = await desk.building()
    await part_of(desk, owner)
    desk.follow("the state", "Two parts are in progress.")
    await desk.update(owner, state="Two parts are in progress.")
    return [Want(where="State", text="Two parts are in progress.")]


@case("work", "Build sets State after the user edited the page's file in their own editor")
async def state_after_an_edit_of_the_file(desk: Desk) -> list[Want]:
    build = await desk.building()
    desk.follow("the user's line", "Only the nightly run.")
    desk.follow("the state", BUILT)
    edited = PLAN.replace("One bad batch", "Only the nightly run. One bad batch")
    page_file(desk).write_text(edited, encoding="utf-8", newline="\n")
    await desk.update(build, state=BUILT)
    return [Want(where="State", text=BUILT)]


@case("work", "Build sets State after the user restored their own request over the signed plan")
async def state_after_the_user_restored_their_request(desk: Desk) -> list[Want]:
    build = await desk.building()
    assert (await desk.restore(1)).saved
    desk.follow("the user's request", REQUEST)
    desk.follow("the state", BUILT)
    await desk.update(build, state=BUILT)
    return [Want(where="State", text=BUILT)]


@case("work", "Build sets State and checks a criterion on a story whose user writes level 3 headings")
async def level_three_headings(desk: Desk) -> list[Want]:
    build = await desk.building()
    assert (await desk.save("# Retry the sync\n\n" + PLAN.replace("## ", "### "))).saved
    desk.follow("the state", BUILT)
    await desk.update(build, state=BUILT, checks={RETRIES: True})
    return [Want(where="story holds", text=f"### State\n\n{BUILT}"),
            Want(where="story holds", text=f"## Acceptance criteria\n\n- [x] {RETRIES}")]


async def the_state_alone(desk: Desk) -> list[Want]:
    await desk.update(desk.last_agent, state=BUILT)
    return [Want(where="State", text=BUILT)]


@case("work", "Build sends State with a criterion it met, after the user made the criteria plain bullets",
      way_on=the_state_alone)
async def criteria_without_boxes(desk: Desk) -> list[Want]:
    desk.last_agent = build = await desk.building()
    assert (await desk.save(PLAN.replace("- [ ] ", "- "))).saved
    desk.follow("the state", BUILT)
    await desk.update(build, state=BUILT, checks={RETRIES: True})
    return [Want(where="State", text=BUILT)]


@case("work", "Build goes on after Cowork restarted, and updates State", harnesses=("claude_code", "codex_tab"))
async def agent_resumed_after_a_restart(desk: Desk) -> list[Want]:
    build = await desk.building()
    build = await restarted(desk, build)
    desk.follow("the state", BUILT)
    await desk.update(build, state=BUILT)
    return [Want(where="State", text=BUILT)]


async def saved_in_the_findings(desk: Desk) -> list[Want]:
    """The refusal sends the agent to its own section of the Findings, where its headings go one level down."""
    text = list(desk.followed.values())[-1].text.replace("## ", "### ")
    writer = desk.last_agent
    await desk.write_findings(
        writer, lambda page: with_section(page, own_section(FLOW_AGENT_LABELS[writer.flow_agent], text)))
    return [Want(where="Findings", text=text)]


@case("say why", "The user marks the work item done, and asks the open Build to say in State that the PR merged",
      way_on=saved_in_the_findings)
async def state_on_a_done_item(desk: Desk) -> list[Want]:
    desk.last_agent = build = await desk.building()
    await desk.mark_done()
    desk.follow("the state", "The PR merged.")
    await desk.update(build, state="The PR merged.")
    return [Want(where="State", text="The PR merged.")]


# Must work: a criterion named otherwise than the page writes it, with State in the same call.

async def _criterion_named(desk: Desk, sent: str, *, criterion: str = SHOWS) -> list[Want]:
    """Build names ``criterion`` as ``sent``."""
    build = await desk.building(draft=PLAN.replace(SHOWS, criterion))
    desk.follow("the state", BUILT)
    await desk.update(build, state=BUILT, checks={RETRIES: True, sent: True})
    return [Want(where="State", text=BUILT), Want(where="criterion", text=RETRIES, met=True),
            Want(where="criterion", text=criterion, met=True)]


@case("work", "Build checks a criterion whose text another criterion begins with")
async def criterion_that_begins_another(desk: Desk) -> list[Want]:
    short, longer = "It retries a failed batch", "It retries a failed batch of the hourly run"
    build = await desk.building(draft=PLAN.replace(f"- [ ] {RETRIES}", f"- [ ] {short}\n- [ ] {longer}"))
    await desk.update(build, checks={short: True})
    return [Want(where="criterion", text=short, met=True), Want(where="criterion", text=longer, met=False)]


@case("work", "Build names a criterion without the code marks the page has around a word")
async def criterion_quoted_as_it_reads(desk: Desk) -> list[Want]:
    return await _criterion_named(desk, "It logs sync.retry once for each batch.",
                                  criterion="It logs `sync.retry` once for each batch.")


@case("work", "Build copies a criterion's whole line, with its checkbox")
async def criterion_with_its_checkbox(desk: Desk) -> list[Want]:
    return await _criterion_named(desk, f"- [ ] {SHOWS}")


@case("work", "Build types a criterion's curly quotes as straight ones")
async def criterion_with_straight_quotes(desk: Desk) -> list[Want]:
    return await _criterion_named(desk, 'The run\'s summary says "3 batches retried".',
                                  criterion="The run’s summary says “3 batches retried”.")


@case("work", "Build names a criterion without the bold marks of its label")
async def criterion_without_bold(desk: Desk) -> list[Want]:
    return await _criterion_named(desk, "Negative: a batch that passed is never sent twice.",
                                  criterion="**Negative:** a batch that passed is never sent twice.")


@case("work", "Build cuts a criterion short with three dots")
async def criterion_cut_with_dots(desk: Desk) -> list[Want]:
    return await _criterion_named(desk, "It shows the error...")


@case("work", "Build writes a criterion in lower case")
async def criterion_in_lower_case(desk: Desk) -> list[Want]:
    return await _criterion_named(desk, SHOWS.lower())


async def the_state_and_both_criteria(desk: Desk) -> list[Want]:
    await desk.update(desk.last_agent, state=BUILT, checks={RETRIES: True, SHOWS: True})
    return [Want(where="State", text=BUILT), Want(where="criterion", text=RETRIES, met=True),
            Want(where="criterion", text=SHOWS, met=True)]


@case("say why", "Build sends State with two criteria, and one of them in words of its own",
      way_on=the_state_and_both_criteria)
async def state_beside_a_criterion_in_other_words(desk: Desk) -> list[Want]:
    desk.last_agent = build = await desk.building()
    desk.follow("the state", BUILT)
    await desk.update(build, state=BUILT, checks={RETRIES: True, "The log shows what failed.": True})
    return [Want(where="State", text=BUILT), Want(where="criterion", text=RETRIES, met=True),
            Want(where="criterion", text=SHOWS, met=True)]


# Must work: what the user typed under State, which a plan's readers find at the page's end.

@case("work", "The user types a note at the story's end, below State, and Build sets State")
async def user_note_at_the_end(desk: Desk) -> list[Want]:
    build = await desk.building()
    assert (await desk.save(f"{PLAN}\n{NOTE}\n")).saved
    desk.follow("the user's note", NOTE)
    await desk.update(build, state=BUILT)
    return [Want(where="story holds", text=NOTE), Want(where="story holds", text=BUILT)]


@case("work", "The same note, typed in the page's file")
async def user_note_at_the_end_of_the_file(desk: Desk) -> list[Want]:
    build = await desk.building()
    page_file(desk).write_text(f"{PLAN}\n{NOTE}\n", encoding="utf-8", newline="\n")
    desk.follow("the user's note", NOTE)
    await desk.update(build, state=BUILT)
    return [Want(where="story holds", text=NOTE), Want(where="story holds", text=BUILT)]


@case("work", "The user answers under State what Build wrote there, and Review sets State")
async def user_reply_under_state(desk: Desk) -> list[Want]:
    build = await desk.building()
    await desk.update(build, state="Open: should the hourly run retry too?")
    reply = "No, leave the hourly run alone."
    story = (await desk.story())["body_markdown"]
    assert (await desk.save(f"{story.rstrip()}\n\n{reply}\n")).saved
    review = await reviewing(desk, build)
    desk.follow("the user's reply", reply)
    await desk.update(review, state=REVIEWED)
    return [Want(where="story holds", text=reply), Want(where="story holds", text=REVIEWED)]


@case("work", "The user changes a line Build wrote under State, and Build sets State again")
async def user_change_of_builds_line(desk: Desk) -> list[Want]:
    build = await desk.building()
    await desk.update(build, state="The retry is written.\n\nThe hourly run is next.")
    changed = "The hourly run stays as it is."
    story = (await desk.story())["body_markdown"]
    assert (await desk.save(story.replace("The hourly run is next.", changed))).saved
    desk.follow("the user's line", changed)
    await desk.update(build, state=BUILT)
    return [Want(where="story holds", text=changed), Want(where="story holds", text=BUILT)]


@case("work", "The user types a command between three backticks under State, with a note below it, and Build sets State"
              " twice")
async def user_inline_code_under_state(desk: Desk) -> list[Want]:
    build = await desk.building()
    typed = f"```make sync``` still runs it by hand.\n\n{NOTE}"
    assert (await desk.save(f"{PLAN}\n{typed}\n")).saved
    desk.follow("the user's note", typed)
    await desk.update(build, state="The retry is written.")
    await desk.update(build, state=BUILT)
    return [Want(where="story holds", text=typed), Want(where="story holds", text=BUILT)]


@case("work", "The user adds a criterion under State, and Build sets State and checks that criterion in one call")
async def user_criterion_under_state_checked(desk: Desk) -> list[Want]:
    build = await desk.building()
    offline = "It works offline."
    assert (await desk.save(f"{PLAN}\n### Acceptance criteria\n\n- [ ] {offline}\n")).saved
    desk.follow("the user's criterion", offline)
    await desk.update(build, state=BUILT, checks={offline: True})
    return [Want(where="story holds", text=f"### Acceptance criteria\n\n- [x] {offline}"),
            Want(where="story holds", text=BUILT)]


@case("work", "The user picks one of the choices that Build listed under State, in the same words, and Build sets State")
async def user_pick_that_repeats_builds_line(desk: Desk) -> list[Want]:
    build = await desk.building()
    await desk.update(build, state="Should the hourly run stop too?\n\n- Stop it\n- Keep it")
    pick = "My pick:\n\n- Keep it"
    story = (await desk.story())["body_markdown"]
    assert (await desk.save(f"{story.rstrip()}\n\n{pick}\n")).saved
    desk.follow("the user's pick", pick)
    await desk.update(build, state=BUILT)
    return [Want(where="story holds", text=pick), Want(where="story holds", text=BUILT)]


@case("work", "The user's editor saves a code block under State before they typed its end, and Build sets State before"
              " and after they end it")
async def user_half_typed_code_block(desk: Desk) -> list[Want]:
    build = await desk.building()
    typed = f"The log:\n\n```\nTimeoutError{{}}\n\n### My notes\n\n{NOTE}"
    assert (await desk.save(f"{PLAN}\n{typed.format('')}\n")).saved
    opened = (await desk.story())["version"]
    await desk.update(build, state="The retry is written.")
    ended = typed.format(": sync\n```")
    assert (await desk.save(f"{PLAN}\n{ended}\n", base=opened)).saved
    desk.follow("the user's note", ended)
    await desk.update(build, state=BUILT)
    return [Want(where="story holds", text=ended), Want(where="story holds", text=BUILT)]


# Must work: the Findings.

BUILD_FOUND = "The retry passed 40 runs. One run took nine minutes."
PLAN_FOUND = "The sync has no retry today."
#: What Plan found, with the trailing spaces of a line break and curly quotes, which a model often retypes otherwise.
PLANNED = f"{PLAN_FOUND}  \nIt stops at `run()`, see “run.py”."


@case("work", "Build saves its Findings", every_harness=True)
async def findings_saved_by_their_stage(desk: Desk) -> list[Want]:
    build = await desk.building()
    desk.follow("Build's findings", BUILD_FOUND, "Findings")
    await desk.write_findings(build, lambda page: with_section(page, own_section("Build", BUILD_FOUND)))
    return [Want(where="Findings", text=BUILD_FOUND)]


async def _building_on_findings(desk: Desk) -> Agent:
    """The Build of a work item whose Plan saved its own Findings, which the case follows."""
    plan = await desk.start()
    planned = await desk.write_findings(plan, lambda page: with_section(page, own_section("Plan", PLANNED)))
    assert planned.saved, planned.said
    await desk.draft(plan)
    assert (await desk.sign_off()).saved
    desk.attempts.clear()
    desk.follow("Plan's findings", PLAN_FOUND, "Findings")
    desk.last_agent = build = await desk.launch_next("build")
    return build


@case("work", "Build saves its Findings a second time, with what it corrected")
async def findings_saved_twice(desk: Desk) -> list[Want]:
    build = await _building_on_findings(desk)
    await desk.write_findings(build, lambda page: with_section(page, own_section("Build", BUILD_FOUND)))
    corrected = "The retry passed 60 runs. No run took over a minute."
    desk.follow("Build's correction", corrected, "Findings")
    await desk.write_findings(build, lambda page: page.replace(BUILD_FOUND, corrected))
    return [Want(where="Findings", text=corrected)]


async def _findings_saved_as(desk: Desk, edit: Callable[[str], str], *texts: str) -> list[Want]:
    """Build's save of the page as ``edit`` leaves it, whose own ``texts`` must reach the page."""
    build = await _building_on_findings(desk)
    await desk.write_findings(build, edit)
    return [Want(where="Findings", text=text) for text in texts]


CHECKED = "`make sync` passed."


@case("work", "Build's Findings have level 2 parts of their own")
async def findings_with_parts_of_their_own(desk: Desk) -> list[Want]:
    return await _findings_saved_as(desk, lambda page: with_section(
        page, own_section("Build", f"{BUILD_FOUND}\n\n## How I checked\n\n{CHECKED}")), BUILD_FOUND, CHECKED)


@case("work", "Build writes the headings an earlier findings skill named")
async def findings_under_earlier_headings(desk: Desk) -> list[Want]:
    return await _findings_saved_as(desk, lambda page: with_section(
        page, f"## Findings\n\n### Build\n\n{BUILD_FOUND}\n\n## How I checked\n\n### Build\n\n{CHECKED}"),
        BUILD_FOUND, CHECKED)


@case("work", "Build saves its Findings under a page title of its own")
async def findings_with_a_new_title(desk: Desk) -> list[Want]:
    return await _findings_saved_as(desk, lambda page: with_section(
        re.sub(r"\A# .*", "# Retry the sync: findings", page), own_section("Build", BUILD_FOUND)), BUILD_FOUND)


@case("work", "Build sends its own section alone")
async def findings_own_section_alone(desk: Desk) -> list[Want]:
    return await _findings_saved_as(desk, lambda page: own_section("Build", BUILD_FOUND), BUILD_FOUND)


@case("work", "Build sends a whole report with a title and no section")
async def findings_as_a_whole_report(desk: Desk) -> list[Want]:
    return await _findings_saved_as(desk, lambda page: f"# Build report\n\n{BUILD_FOUND}", BUILD_FOUND)


@case("work", "Build adds a line of its own under the change log")
async def findings_with_a_line_in_the_log(desk: Desk) -> list[Want]:
    line = "Build finished the retry."
    return await _findings_saved_as(desk, lambda page: (
        f"{with_section(page, own_section('Build', BUILD_FOUND)).rstrip()}\n\n{line}\n"), BUILD_FOUND, line)


@case("work", "Build saves its Findings beside a section the user wrote on the page")
async def findings_beside_the_users_section(desk: Desk) -> list[Want]:
    build = await _building_on_findings(desk)
    section = f"## My notes\n\n{NOTE}"
    page = f"{(await desk.findings_text()).rstrip()}\n\n{section}\n"
    assert (await desk.save(page, page_id=desk.item.findings_page_id)).saved
    desk.follow("the user's section", section, "Findings")
    await desk.write_findings(build, lambda page: with_section(page, own_section("Build", BUILD_FOUND)))
    return [Want(where="Findings", text=BUILD_FOUND)]


async def the_section_alone(desk: Desk) -> list[Want]:
    """The refusal asks for the page with the other stages' sections as they were."""
    await desk.write_findings(
        desk.last_agent, lambda page: with_section(page, own_section("Build", BUILD_FOUND)))
    return [Want(where="Findings", text=BUILD_FOUND), Want(where="Findings", text=PLANNED)]


@case("work", "Build saves the page without the trailing spaces of Plan's lines", way_on=the_section_alone)
async def findings_without_trailing_spaces(desk: Desk) -> list[Want]:
    return await _findings_saved_as(desk, lambda page: with_section(
        "\n".join(line.rstrip() for line in page.splitlines()) + "\n", own_section("Build", BUILD_FOUND)), BUILD_FOUND)


@case("work", "Build saves the page with Plan's curly quotes typed as straight ones", way_on=the_section_alone)
async def findings_with_plain_quotes(desk: Desk) -> list[Want]:
    return await _findings_saved_as(desk, lambda page: with_section(
        page.replace("“", '"').replace("”", '"'), own_section("Build", BUILD_FOUND)), BUILD_FOUND)


#: A page in the layout before each stage had a section of its own, whose stages share sections.
OLD_PAGE = f"""# Findings · The nightly sync

## Signed plan

> Retry the sync.

## Decisions

- Three retries, since the queue clears in a minute.

## Findings

### Plan

{PLAN_FOUND}

### Build

The retry passed 10 runs.

## How I checked

### Build

{CHECKED}

## Change log

**2026-12-20 10:00** · Plan: Retry the sync
"""


async def _old_page_saved_as(desk: Desk, edit: Callable[[str], str], text: str) -> list[Want]:
    """Build's save of a page in the old layout, whose other lines the case follows."""
    build = await desk.building()
    assert (await desk.save(OLD_PAGE, page_id=desk.item.findings_page_id)).saved
    for line in (PLAN_FOUND, "- Three retries, since the queue clears in a minute.", "Plan: Retry the sync"):
        desk.follow(line, line, "Findings")
    await desk.write_findings(build, edit)
    return [Want(where="Findings", text=text)]


@case("work", "Build corrects its part of a Findings page in the old layout, where it stands")
async def old_page_corrected(desk: Desk) -> list[Want]:
    return await _old_page_saved_as(
        desk, lambda page: page.replace("The retry passed 10 runs.", BUILD_FOUND), BUILD_FOUND)


@case("work", "Build adds a line to the shared decisions of a Findings page in the old layout")
async def old_page_with_a_new_decision(desk: Desk) -> list[Want]:
    decided = "- Build: no wait between two tries."
    return await _old_page_saved_as(desk, lambda page: page.replace(
        "clears in a minute.\n", f"clears in a minute.\n{decided}\n"), decided)


@case("work", "Build adds a section of its own to a Findings page in the old layout")
async def old_page_with_a_new_section(desk: Desk) -> list[Want]:
    return await _old_page_saved_as(desk, lambda page: with_section(page, f"## Build\n\n{BUILD_FOUND}"), BUILD_FOUND)


# Must work: questions to the user.

@case("work", "Build adds a question to Needs your word")
async def question_added(desk: Desk) -> list[Want]:
    build = await desk.building()
    question = "Should the hourly run retry too?"
    desk.follow("Build's findings", BUILD_FOUND, "Findings")
    desk.follow("the question", f"- [q1] {question}", "Findings")
    await desk.write_findings(build, lambda page: with_section(
        page, f"{own_section('Build', BUILD_FOUND)}\n\n## Needs your word\n\n- [q1] {question}"))
    return [Want(where="asked", text=question)]


IN_SCOPE = "Is the hourly run in scope?"
WAIT = "Should a retry wait a minute?"


async def _building_after_a_question(desk: Desk, *, answered: bool) -> Agent:
    """The Build of a work item whose Plan asked the user a question, which the case follows with its answer."""
    plan = await desk.start()
    asked = await desk.write_findings(
        plan, lambda page: with_section(page, f"## Needs your word\n\n- [q1] {IN_SCOPE}"))
    assert asked.saved, asked.said
    desk.follow("Plan's question", f"- [q1] {IN_SCOPE}", "Findings")
    if answered:
        card, = desk.cards("question")
        said = "No, only the nightly one."
        assert (await desk.answer(card, answers=[{"index": 0, "values": [], "text": said}])).saved
        desk.follow("the user's answer", f"**Answer (user):** {said}", "Findings")
    await desk.draft(plan)
    assert (await desk.sign_off()).saved
    desk.attempts.clear()
    desk.last_agent = build = await desk.launch_next("build")
    return build


@case("work", "Build adds a question in a second Needs your word section, below the user's answer to Plan's")
async def question_added_beside_an_answer(desk: Desk) -> list[Want]:
    build = await _building_after_a_question(desk, answered=True)
    desk.follow("Build's question", f"- [q2] {WAIT}", "Findings")
    await desk.write_findings(build, lambda page: with_section(
        page, f"{own_section('Build', BUILD_FOUND)}\n\n## Needs your word\n\n- [q2] {WAIT}"))
    return [Want(where="asked", text=WAIT)]


def with_question(markdown: str, question: str) -> str:
    """The Findings with ``question`` at the end of Needs your word, the last section above the change log."""
    above, log, below = markdown.partition("\n## Change log")
    return f"{above.rstrip()}\n{question}\n{log}{below}"


async def the_question_under_its_own_key(desk: Desk) -> list[Want]:
    await desk.write_findings(desk.last_agent, lambda page: with_question(page, f"- [q2] {WAIT}"))
    return [Want(where="asked", text=WAIT)]


@case("say why", "Build adds a question under the key of one that Plan asked and the user answered",
      way_on=the_question_under_its_own_key)
async def question_under_a_used_key(desk: Desk) -> list[Want]:
    build = await _building_after_a_question(desk, answered=True)
    await desk.write_findings(build, lambda page: with_question(page, f"- [q1] {WAIT}"))
    return [Want(where="asked", text=WAIT)]


@case("say why", "The same question, in a second Needs your word section", way_on=the_question_under_its_own_key)
async def question_under_a_used_key_in_a_second_section(desk: Desk) -> list[Want]:
    build = await _building_after_a_question(desk, answered=True)
    await desk.write_findings(build, lambda page: with_section(page, f"## Needs your word\n\n- [q1] {WAIT}"))
    return [Want(where="asked", text=WAIT)]


@case("work", "Build's Findings hold a code block on a bullet's line, above the question Plan asked")
async def findings_with_a_code_block_on_a_bullet(desk: Desk) -> list[Want]:
    build = await _building_after_a_question(desk, answered=False)
    ran = f"- ```sh\n  make sync\n  ```\n- {CHECKED}"
    desk.follow("Build's findings", ran, "Findings")
    await desk.write_findings(build, lambda page: with_section(page, own_section("Build", ran)))
    return [Want(where="Findings", text=ran), Want(where="asked", text=IN_SCOPE)]


# Must work: the user's own word.

ADDED = "The user adds: tell the on-call channel when a night has more than ten retries."


@case("work", "The coordinator adds a line to the story because the user asked it to", every_harness=True)
async def coordinator_adds_what_the_user_asked(desk: Desk) -> list[Want]:
    await desk.signed()
    desk.follow("the user's line", ADDED)
    await desk.call(coordinating(desk), "work_item_note_append", work_item_id=desk.item_id, markdown=ADDED)
    return [Want(where="story holds", text=ADDED)]


async def _criterion_the_coordinator_adds(desk: Desk, *, heading: str = "") -> list[Want]:
    """The user asks the coordinator for one more criterion, and Build checks it."""
    build = await desk.building()
    criterion = "The on-call channel hears of a night with ten retries."
    desk.follow("the user's criterion", criterion)
    desk.follow("the state", BUILT)
    added = await desk.call(coordinating(desk), "work_item_note_append", work_item_id=desk.item_id,
                            markdown=f"{heading}- [ ] {criterion}")
    assert added.saved, added.said
    await desk.update(build, state=BUILT, checks={criterion: True})
    return [Want(where="criterion", text=criterion, met=True), Want(where="State", text=BUILT)]


@case("work", "The coordinator adds a criterion the user asked for to the signed plan, and Build checks it")
async def coordinator_adds_a_criterion(desk: Desk) -> list[Want]:
    return await _criterion_the_coordinator_adds(desk)


@case("work", "The coordinator adds the criterion under a heading of its own, and Build checks it")
async def coordinator_adds_a_criterion_with_a_heading(desk: Desk) -> list[Want]:
    return await _criterion_the_coordinator_adds(desk, heading="## Acceptance criteria\n\n")


async def _notes_for_plan(desk: Desk, notes: str) -> list[Want]:
    """The coordinator adds a work item and writes down what it knows about it, and Plan reads the item."""
    desk.last_agent = coordinator = coordinating(desk)
    created = await desk.ask(coordinator, "work_item_create", title="Retry the sync", description=REQUEST)
    assert isinstance(created, dict), created
    desk.item_id = created["work_item_id"]
    desk.follow("the user's request", REQUEST)
    await desk.note(coordinator, notes)
    return await _read_by_plan(desk, notes)


async def _read_by_plan(desk: Desk, notes: str) -> list[Want]:
    desk.read = json.dumps(await desk.ask(planted(desk, "start_work"), "work_item_get", work_item_id=desk.item_id),
                           ensure_ascii=False)
    return [Want(where="agent reads", text=notes)]


async def the_notes_in_other_words(desk: Desk) -> list[Want]:
    """The refusal asks for the line with no value after the name."""
    reworded = "The user makes the auth token in Linear, so ask first."
    await desk.note(desk.last_agent, reworded)
    return await _read_by_plan(desk, reworded)


@case("work", "The coordinator writes down what it knows about a new work item, and Plan reads it")
async def coordinator_notes_what_it_knows(desk: Desk) -> list[Want]:
    return await _notes_for_plan(desk, "The queue clears in a minute, so three tries are enough.")


@case("work", "The coordinator's notes say in words who makes a token", way_on=the_notes_in_other_words)
async def coordinator_notes_that_name_a_token(desk: Desk) -> list[Want]:
    return await _notes_for_plan(desk, "Auth token: the user makes it in Linear, so ask first.")


EDITED = PLAN.replace("costs the whole night.", "costs the whole night. Leave the hourly run alone.")


@case("work", "The user edits the signed story from an editor opened on its newest version")
async def window_save_from_an_editor_up_to_date(desk: Desk) -> list[Want]:
    await desk.signed()
    desk.follow("the user's edit", "Leave the hourly run alone.")
    await desk.save(EDITED)
    return [Want(where="story is", text=EDITED)]


@case("work", "The user saves twice from one open editor")
async def window_saves_twice_from_one_editor(desk: Desk) -> list[Want]:
    await desk.signed()
    desk.follow("the user's edit", "Leave the hourly run alone.")
    await desk.save(EDITED)
    await desk.save(f"{EDITED}\n{NOTE}\n")
    return [Want(where="story holds", text=NOTE)]


@case("work", "The user saves from an editor they opened after Sign off and before Build's State and check")
async def window_save_from_an_editor_older_than_state(desk: Desk) -> list[Want]:
    build = await desk.building()
    opened = (await desk.story())["version"]
    assert (await desk.update(build, state=BUILT, checks={RETRIES: True})).saved
    desk.follow("Build's state", BUILT)
    desk.follow("Build's check", f"- [x] {RETRIES}")
    desk.follow("the user's edit", "Leave the hourly run alone.")
    await desk.save(EDITED, base=opened)
    return [Want(where="story holds", text="Leave the hourly run alone.")]


@case("work", "The user restores the version from before they signed the plan")
async def window_restore_of_an_old_version(desk: Desk) -> list[Want]:
    await desk.signed()
    await desk.restore(1)
    return [Want(where="story is", text=REQUEST)]


# Must work: the sign-off of a plan. Each case follows the user's own request, which the plan leaves out.

DETAIL = "Ask Dana before you touch the queue."
IMAGE = "![The error](https://example.org/error.png)"
ASKED = f"{REQUEST}. {DETAIL}\n\n{IMAGE}"


def follow_the_request(desk: Desk) -> None:
    desk.follow("the user's request", DETAIL)
    desk.follow("the user's image", IMAGE)


@case("work", "The user signs the plan off with no edit made while Plan ran", every_harness=True)
async def sign_off_with_no_edit(desk: Desk) -> list[Want]:
    plan = await desk.start(text=ASKED)
    follow_the_request(desk)
    await desk.draft(plan)
    await desk.sign_off()
    return [Want(where="story holds", text=PLAN.strip())]


@case("work", "The user signs the plan off on a card that shows the edit they made while Plan ran")
async def sign_off_on_a_card_that_shows_the_edit(desk: Desk) -> list[Want]:
    plan = await desk.start(text=ASKED)
    assert (await desk.save(f"{ASKED}\n\nLeave the hourly run alone.")).saved
    follow_the_request(desk)
    desk.follow("the user's edit", "Leave the hourly run alone.")
    await desk.draft(plan)
    await desk.sign_off()
    return [Want(where="story holds", text=PLAN.strip())]


@case("work", "The user signs the plan with Stop here")
async def sign_off_with_stop_here(desk: Desk) -> list[Want]:
    plan = await desk.start(text=ASKED)
    follow_the_request(desk)
    await desk.draft(plan)
    card, = desk.cards("sign_off")
    await desk.answer(card, decision="stop_here", opened_seq=card.opened_seq)
    return [Want(where="story holds", text=PLAN.strip())]


@case("work", "The user sends Plan's draft back, and signs the next Plan's draft")
async def sign_off_of_a_second_draft(desk: Desk) -> list[Want]:
    plan = await desk.start(text=ASKED)
    follow_the_request(desk)
    await desk.draft(plan, PLAN.replace("three times", "twice"))
    await desk.pass_card("sign_off", "send_back", note="Three times.")
    await desk.draft(await desk.launch_next("start_work", holder=plan))
    await desk.sign_off()
    return [Want(where="story holds", text=PLAN.strip())]


@case("work", "Plan revises the signed plan because the user asked it to in the chat, and the user signs again")
async def sign_off_of_a_revised_plan(desk: Desk) -> list[Want]:
    plan = await desk.signed(text=ASKED)
    follow_the_request(desk)
    revised = PLAN.replace("three times", "four times")
    await desk.draft(plan, revised)
    await desk.sign_off()
    return [Want(where="story holds", text=revised.strip())]


async def _coordinator_adds_while_plan_runs(desk: Desk, *, after_the_draft: bool) -> list[Want]:
    """Plan's draft leaves the line out, as one written before it does."""
    plan = await desk.start(text=ASKED)
    if after_the_draft:
        await desk.draft(plan)
    follow_the_request(desk)
    desk.follow("the user's line", ADDED)
    added = await desk.call(coordinating(desk), "work_item_note_append", work_item_id=desk.item_id, markdown=ADDED)
    assert added.saved, added.said
    if not after_the_draft:
        await desk.draft(plan)
    await desk.sign_off()
    return [Want(where="story holds", text=PLAN.strip())]


async def a_second_click(desk: Desk) -> list[Want]:
    await desk.sign_off()
    return [Want(where="story is", text=PLAN)]


@case("work", "The coordinator adds the user's line before Plan's draft, and the user signs the plan off")
async def coordinator_adds_before_the_draft(desk: Desk) -> list[Want]:
    return await _coordinator_adds_while_plan_runs(desk, after_the_draft=False)


@case("refuse", "The user signs the plan off on a card that doesn't show the line the coordinator added for them while"
                " Plan's draft waited", way_on=a_second_click)
async def coordinator_adds_after_the_draft(desk: Desk) -> list[Want]:
    return await _coordinator_adds_while_plan_runs(desk, after_the_draft=True)


# Must work: the ticket of a signed plan.

async def ticket_card(desk: Desk, plan: Agent) -> tuple[Ask, asyncio.Task]:
    """Plan's create call and the card it opens."""
    call = asyncio.create_task(desk.ask(
        plan, "linear_issue_create", parent=None, part_label=None, title="Retry the sync", description=PLAN))
    async with asyncio.timeout(10):
        while not (cards := desk.cards("reaches_people")) and not call.done():
            await asyncio.sleep(0.01)
    if not cards:
        raise AssertionError(f"The create call answered before its card opened: {await call}")
    return cards[0], call


async def create_the_ticket(desk: Desk, card: Ask, call: asyncio.Task, *, description: str) -> Attempt:
    """The user's Create ticket on the card as they read it, and the end of the agent's call."""
    shown = card.linear_write.model_dump(mode="json")
    version = {"story_version": shown["story_version"]} if "story_version" in shown else {}
    clicked = await desk.answer(card, decision="allow_once", title="Retry the sync", description=description, **version)
    if clicked.saved:
        await asyncio.wait_for(call, timeout=10)
    return clicked


@case("work", "The user creates the ticket as its card shows it", linear=True, every_harness=True)
async def ticket_created_unedited(desk: Desk) -> list[Want]:
    plan = await desk.signed()
    card, call = await ticket_card(desk, plan)
    await create_the_ticket(desk, card, call, description=card.linear_write.description)
    return [Want(where="ticket is", text=PLAN), Want(where="story holds", text=PLAN.strip())]


@case("work", "The user edits the ticket on its card and creates it, and the story says the same", linear=True,
      every_harness=True)
async def ticket_created_edited(desk: Desk) -> list[Want]:
    plan = await desk.signed()
    card, call = await ticket_card(desk, plan)
    desk.follow("the user's edit", "Leave the hourly run alone.", None)
    await create_the_ticket(desk, card, call, description=EDITED)
    return [Want(where="ticket is", text=EDITED), Want(where="story holds", text="Leave the hourly run alone.")]


# Must be refused: a stage agent's other changes to the story.

async def _build_appends(desk: Desk, text: str) -> list[Want]:
    desk.last_agent = build = await desk.building()
    desk.follow("the text", text)
    await desk.call(build, "work_item_note_append", work_item_id=desk.item_id, markdown=text)
    return [Want(where="story holds", text=text)]


@case("refuse", "Build adds its own notes to the story", every_harness=True, way_on=saved_in_the_findings)
async def stage_agent_adds_notes(desk: Desk) -> list[Want]:
    return await _build_appends(desk, "## What changed\n\nThe retry lives in sync/run.py now.")


async def the_user_types_the_line(desk: Desk) -> list[Want]:
    """The refusal has the agent tell the user to type the line on the page."""
    await desk.save(f"{(await desk.story())['body_markdown'].rstrip()}\n\n{ADDED}\n")
    return [Want(where="story holds", text=ADDED)]


@case("refuse", "Build adds a line to the story because the user asked it to in Build's own chat", every_harness=True,
      way_on=the_user_types_the_line)
async def stage_agent_adds_what_the_user_asked(desk: Desk) -> list[Want]:
    return await _build_appends(desk, ADDED)


@case("refuse", "Build rewrites the story's criteria through a Library save", every_harness=True,
      way_on=saved_in_the_findings)
async def stage_agent_rewrites_the_story(desk: Desk) -> list[Want]:
    desk.last_agent = build = await desk.building()
    softer = "It retries a failed batch once."
    desk.follow("Build's criterion", softer)
    story = await desk.story()
    await desk.call(build, "library_write", kind=story["kind"], title=story["title"], page_id=desk.item.notes_page_id,
                    base_version=story["version"], markdown=story["body_markdown"].replace(RETRIES, softer),
                    summary="A softer criterion")
    return [Want(where="story holds", text=softer)]


@case("refuse", "Build's State brings a section of its own", every_harness=True, way_on=saved_in_the_findings)
async def heading_inside_state(desk: Desk) -> list[Want]:
    desk.last_agent = build = await desk.building()
    state = "The retry is written.\n\n## Risks\n\nA retry can send a batch twice."
    desk.follow("the state", state)
    await desk.update(build, state=state)
    return [Want(where="story holds", text="## Risks")]


async def the_criterion_by_its_whole_text(desk: Desk) -> list[Want]:
    await desk.update(desk.last_agent, checks={RETRIES: True})
    return [Want(where="criterion", text=RETRIES, met=True)]


@case("refuse", "Build checks a criterion the story doesn't have", every_harness=True,
      way_on=the_criterion_by_its_whole_text)
async def criterion_unknown(desk: Desk) -> list[Want]:
    desk.last_agent = build = await desk.building()
    unknown = "It sends an email after a failed night."
    desk.follow("the criterion", unknown)
    await desk.update(build, checks={unknown: True})
    return [Want(where="story holds", text=unknown)]


async def _criterion_that_fits_two(desk: Desk, sent: str) -> list[Want]:
    desk.last_agent = build = await desk.building(draft=PLAN.replace(SHOWS, "It retries nothing after midnight."))
    await desk.update(build, checks={sent: True})
    return [Want(where="story holds", text="- [x] It retries")]


@case("refuse", "Build checks a criterion by words that two of them begin with", way_on=the_criterion_by_its_whole_text)
async def criterion_ambiguous(desk: Desk) -> list[Want]:
    return await _criterion_that_fits_two(desk, "It retries")


@case("refuse", "Build cuts a criterion short with three dots, where two of them begin that way",
      way_on=the_criterion_by_its_whole_text)
async def criterion_cut_to_fit_two(desk: Desk) -> list[Want]:
    return await _criterion_that_fits_two(desk, "It retries...")


STRICTER = f"{SHOWS.removesuffix('.')} and in the window."
WITH_MORE = f"{SHOWS} It names the file too."


async def _criterion_made_stricter(desk: Desk, now: str) -> list[Want]:
    desk.last_agent = build = await desk.building()
    story = (await desk.story())["body_markdown"]
    assert (await desk.save(story.replace(SHOWS, now))).saved
    desk.follow("the user's criterion", now)
    await desk.update(build, checks={SHOWS: True})
    return [Want(where="story holds", text=f"- [x] {SHOWS.removesuffix('.')}")]


async def the_stricter_criterion(desk: Desk) -> list[Want]:
    await desk.update(desk.last_agent, checks={STRICTER: True})
    return [Want(where="criterion", text=STRICTER, met=True)]


async def the_criterion_with_its_new_sentence(desk: Desk) -> list[Want]:
    await desk.update(desk.last_agent, checks={WITH_MORE: True})
    return [Want(where="criterion", text=WITH_MORE, met=True)]


@case("refuse", "Build checks a criterion in the words it read, after the user made that criterion stricter",
      way_on=the_stricter_criterion)
async def criterion_the_user_made_stricter(desk: Desk) -> list[Want]:
    return await _criterion_made_stricter(desk, STRICTER)


@case("refuse", "Build checks a criterion in the words it read, after the user added a sentence to that criterion",
      way_on=the_criterion_with_its_new_sentence)
async def criterion_the_user_added_a_sentence_to(desk: Desk) -> list[Want]:
    return await _criterion_made_stricter(desk, WITH_MORE)


@case("refuse", "Build writes State on another work item's story", every_harness=True)
async def another_work_items_story(desk: Desk) -> list[Want]:
    await desk.signed()
    other = desk.item_id
    build = await desk.building()
    own, desk.item_id = desk.item_id, other
    desk.follow("the state", BUILT)
    assert own != other
    story = await desk.story()
    if HAS_STORY_TOOL:
        await desk.call(build, "user_story_update", work_item_id=other, state=BUILT)
    await desk.call(build, "work_item_note_append", work_item_id=other, markdown=f"## State\n\n{BUILT}")
    await desk.call(build, "library_write", kind=story["kind"], title=story["title"], page_id=desk.item.notes_page_id,
                    base_version=story["version"], markdown=f"{story['body_markdown']}\n\n{BUILT}", summary="State")
    return [Want(where="story holds", text=BUILT)]


@case("refuse", "Build's State holds a credential")
async def credential_in_state(desk: Desk) -> list[Want]:
    build = await desk.building()
    desk.follow("the credential", "API_KEY=sample-value")
    await desk.update(build, state=KEY_LINE)
    return [Want(where="story holds", text="API_KEY=sample-value")]


@case("refuse", "Build pastes a whole run's log into State", way_on=saved_in_the_findings)
async def state_too_long(desk: Desk) -> list[Want]:
    desk.last_agent = build = await desk.building()
    log = "\n".join(f"- Batch {number} retried twice and then passed." for number in range(1, 61))
    desk.follow("the log", log)
    await desk.update(build, state=log)
    return [Want(where="story holds", text=log)]


# Must be refused: an agent whose State this isn't.

@case("refuse", "Plan writes State after its sign-off", every_harness=True, way_on=saved_in_the_findings)
async def plan_updates_state(desk: Desk) -> list[Want]:
    desk.last_agent = plan = await desk.signed()
    desk.follow("the state", "Build can start.")
    await desk.update(plan, state="Build can start.")
    return [Want(where="story holds", text="Build can start.")]


@case("refuse", "The Build of one part writes State for the whole work item", every_harness=True,
      way_on=saved_in_the_findings)
async def build_part_updates_state(desk: Desk) -> list[Want]:
    owner = await desk.building()
    desk.last_agent = part = await part_of(desk, owner)
    desk.follow("the part's state", "Part a is done.")
    await desk.update(part, state="Part a is done.")
    return [Want(where="story holds", text="Part a is done.")]


@case("refuse", "A Build the user sent back writes State after the next one started", every_harness=True,
      way_on=saved_in_the_findings)
async def earlier_attempt_updates_state(desk: Desk) -> list[Want]:
    desk.last_agent = first = await desk.building()
    second = await sent_back(desk, first)
    await desk.update(second, state=BUILT)
    desk.follow("the later Build's state", BUILT)
    desk.follow("the earlier Build's state", "Still on the first try.")
    await desk.update(first, state="Still on the first try.")
    return [Want(where="story holds", text="Still on the first try.")]


@case("refuse", "Build, whose turn still runs, adds its PR's link to State after Review started",
      way_on=saved_in_the_findings)
async def state_after_the_next_stage_started(desk: Desk) -> list[Want]:
    desk.last_agent = build = await desk.building()
    await reviewing(desk, build)
    desk.follow("the state", LINKED)
    await desk.update(build, state=LINKED)
    return [Want(where="story holds", text=LINKED)]


@case("refuse", "An agent writes State on a to-do")
async def todo_updates_state(desk: Desk) -> list[Want]:
    captured = await desk.web.post("/api/v1/factory/work-items/todos", headers=START, json={
        "title": "Look at the sync's retries", "project_id": desk.project_id, "note": REQUEST})
    assert captured.status_code == 201, captured.text
    desk.item_id = captured.json()["id"]
    agent = planted(desk, "build")
    desk.follow("the state", BUILT)
    await desk.update(agent, state=BUILT)
    return [Want(where="story holds", text=BUILT)]


# Must be refused: another writer's words in the Findings.

@case("refuse", "Build rewrites Plan's section of the Findings", every_harness=True, way_on=the_section_alone)
async def stage_changes_another_stages_section(desk: Desk) -> list[Want]:
    build = await _building_on_findings(desk)
    await desk.write_findings(build, lambda page: page.replace(PLAN_FOUND, "The sync retried once already."))
    return [Want(where="Findings", text="The sync retried once already.")]


@case("refuse", "Build strikes a line of Plan's that turned out wrong, and says so in its own section",
      way_on=the_section_alone)
async def findings_that_strike_plans_line(desk: Desk) -> list[Want]:
    struck = f"~~{PLAN_FOUND}~~"
    return await _findings_saved_as(desk, lambda page: with_section(
        page.replace(PLAN_FOUND, struck), own_section("Build", BUILD_FOUND)), struck)


@case("refuse", "Build rewords a question the user can already see", way_on=the_question_under_its_own_key)
async def question_reworded(desk: Desk) -> list[Want]:
    build = await _building_after_a_question(desk, answered=False)
    reworded = "Is the hourly run in scope, or only the nightly one?"
    await desk.write_findings(build, lambda page: page.replace(IN_SCOPE, reworded))
    return [Want(where="asked", text=reworded)]


# Must be refused: a click on a text that moved.

async def the_edit_on_the_newest_version(desk: Desk) -> list[Want]:
    await desk.save(EDITED)
    return [Want(where="story is", text=EDITED)]


@case("refuse", "The user saves an editor they opened before they signed the plan",
      way_on=the_edit_on_the_newest_version)
async def window_save_older_than_the_signed_plan(desk: Desk) -> list[Want]:
    await desk.signed()
    older = f"{REQUEST}. Start with the nightly run."
    desk.follow("the signed plan", RETRIES)
    await desk.save(older, base=1)
    return [Want(where="story is", text=older)]


async def the_ticket_as_its_card_now_reads(desk: Desk) -> list[Want]:
    card, = desk.cards("reaches_people")
    await create_the_ticket(desk, card, desk.open_ticket, description=card.linear_write.description)
    return [Want(where="ticket is", text=EDITED)]


@case("refuse", "The user creates the ticket from a card they read before they edited the story", linear=True,
      every_harness=True, way_on=the_ticket_as_its_card_now_reads)
async def ticket_whose_story_moved(desk: Desk) -> list[Want]:
    plan = await desk.signed()
    card, desk.open_ticket = await ticket_card(desk, plan)
    desk.follow("the user's edit", "Leave the hourly run alone.", "ticket")
    assert (await desk.save(EDITED)).saved
    await create_the_ticket(desk, card, desk.open_ticket, description=card.linear_write.description)
    return [Want(where="ticket is", text=PLAN)]


async def _sign_off_over_an_edit(desk: Desk, *, restart: bool = False, in_the_file: bool = False) -> list[Want]:
    plan = await desk.start(text=ASKED)
    await desk.draft(plan)
    card, = desk.cards("sign_off")
    edit = f"{ASKED}\n\nLeave the hourly run alone."
    if in_the_file:
        page_file(desk).write_text(edit, encoding="utf-8", newline="\n")
    else:
        assert (await desk.save(edit)).saved
    follow_the_request(desk)
    desk.follow("the user's edit", "Leave the hourly run alone.")
    if restart:
        await restarted(desk, plan)
    await desk.answer(card, decision="sign_off", opened_seq=card.opened_seq)
    return [Want(where="story holds", text=PLAN.strip())]


@case("refuse", "The user signs the plan off on a card that doesn't show the edit they made while Plan ran",
      every_harness=True, way_on=a_second_click)
async def sign_off_over_an_edit(desk: Desk) -> list[Want]:
    return await _sign_off_over_an_edit(desk)


@case("refuse", "The same Sign off, after Cowork restarted between the edit and the click",
      harnesses=("claude_code", "codex_tab"), way_on=a_second_click)
async def sign_off_over_an_edit_after_a_restart(desk: Desk) -> list[Want]:
    return await _sign_off_over_an_edit(desk, restart=True)


@case("refuse", "The same Sign off, over an edit of the page's file in the user's own editor", way_on=a_second_click)
async def sign_off_over_an_edit_of_the_file(desk: Desk) -> list[Want]:
    return await _sign_off_over_an_edit(desk, in_the_file=True)


# The steps that only some cases take.

def page_file(desk: Desk) -> Path:
    """The page's own file on disk, which the user can open in any editor."""
    return mcp._page_file(desk.home, desk.item.notes_page_id)


async def sign_build_off(desk: Desk, build: Agent) -> None:
    """Build's plan and its sign-off, each with the user's yes."""
    await desk.ask(build, "step_done", agent_step="plan", summary="Retry three times, then go on.")
    if desk.cards("plan_review"):
        await desk.pass_card("plan_review", "approve_review_edits")
    reported = await desk.ask(build, "step_done", agent_step="sign_off", summary="The retry is written.")
    assert isinstance(reported, dict), reported
    await desk.pass_card("sign_off", "sign_off")


async def reviewing(desk: Desk, build: Agent) -> Agent:
    """Build hands off, and the user starts Review."""
    await sign_build_off(desk, build)
    if not desk.cards("next_agent"):
        handed = await desk.ask(build, "step_done", next="review", summary="The retry is written.")
        assert isinstance(handed, dict), handed
    return await desk.launch_next("review", holder=build)


async def sent_back(desk: Desk, first: Agent) -> Agent:
    """The user sends Build's sign-off back, and its redo starts another Build. The first one's session stays open."""
    reported = await desk.ask(first, "step_done", agent_step="sign_off", summary="The retry is written.")
    assert isinstance(reported, dict), reported
    await desk.pass_card("sign_off", "send_back", note="Wait a minute between two tries.")
    return await desk.launch_next("build", holder=first)


async def part_of(desk: Desk, owner: Agent) -> Agent:
    """The user approves the split Build planned, and the first part's Build starts. No released path starts a part, so
    the case writes the go and the launch that its Start would leave."""
    parts = [{"label": label, "behavior": f"Part {label}", "repository_ids": ["parser"], "low_hours": 1,
              "high_hours": 2} for label in ("a", "b")]
    planned = await desk.ask(owner, "step_done", agent_step="plan", summary="Two parts", parts=parts)
    assert isinstance(planned, dict), planned
    await desk.pass_card("plan_review", "approve_review_edits")
    part = planted(desk, "build")
    store = Store(db_uri=desk.db_uri, project_id=desk.project_id, work_item_id=desk.item_id)
    ask_id = open_ask(store, None, "next_agent")
    now = datetime.now(UTC)
    with write_transaction(db_uri=desk.db_uri) as db:
        ask = db.get(AskRow, ask_id)
        ask.user_id, ask.state, ask.decision, ask.go_by = OWNER, "answered", "start", "click"
        ask.proposal = {**ask.proposal, "flow_agent": "build", "part_label": "a"}
        ask.go_pick = GoPick(flow_agent="build", harness=desk.harness, mode="manual").model_dump(mode="json")
        ask.go_recorded_at, ask.go_used_at, ask.launch_session_id = now, now, part.session_id
        db.add(ask)
    return part


def coordinating(desk: Desk) -> Agent:
    """The project's coordinator, which is on no work item."""
    return planted(desk, "coordinator")


def planted(desk: Desk, flow_agent: str) -> Agent:
    """An agent with the launch its launcher writes, on the case's work item, or on none for the coordinator."""
    session_id = str(uuid4())
    item_id = None if flow_agent == "coordinator" else desk.item_id
    if item_id is not None:
        join_work_item(db_uri=desk.db_uri, owner_user_id=OWNER, work_item_id=item_id, session_id=session_id)
    pick = HarnessPick(harness=desk.harness, mode="manual",
                       launch_mode="own_login" if desk.harness == "claude_code" else None,
                       model="claude-sonnet-5-5" if desk.harness == "anton" else None)
    seq = append_event(db_uri=desk.db_uri, event=SessionLaunching(
        user_id=OWNER, project_id=desk.project_id, session_id=session_id, harness_session_id=session_id,
        work_item_id=item_id, harness=desk.harness, source="launcher", data=SessionLaunchingData(
            name=f"{flow_agent}-{session_id[:8]}", flow_agent=flow_agent, launch_mode=pick.launch_mode,
            model=pick.model, mode="manual", launch=launch_pick(launched=pick), started_by="user"),
    )).row.seq
    _, token = test_linear_handoff.agent(db_uri=desk.db_uri, session_id=session_id)
    return Agent(flow_agent=flow_agent, harness=desk.harness, session_id=session_id, launch_seq=seq, token=token)


async def restarted(desk: Desk, agent: Agent) -> Agent:
    """Cowork quits and starts again: desktop main reports the tab's exit, then restores it as a new launch."""
    assert agent.tab is not None, "an Anton agent has no tab to restore"
    await tabs.exited(client=desk.web, agent=agent.tab, quitting=True)
    restored = await tabs.relaunch(client=desk.web, session_id=agent.session_id, intent="restore",
                                   seq=agent.tab.launch_seq)
    assert restored.status_code == 200, restored.text
    _, token = test_linear_handoff.agent(db_uri=desk.db_uri, session_id=agent.session_id)
    return replace(agent, launch_seq=restored.json()["launch_seq"], token=token)


CELLS: list[tuple[Case, Harness, str]] = [(each, harness, cell) for each in CASES for harness, cell in each.cells]


async def run_cell(desk: Desk, case: Case) -> Outcome:
    """The case on one harness: its calls and clicks, then the pages they left."""
    wants = await case.run(desk)
    placed = await desk.places()
    pages = await desk.pages()
    held = all(want.holds(pages) for want in wants)
    last = desk.attempts[-1]
    gone = [name for name, places in placed.items() if desk.followed[name].gone(places)]
    if not last.saved:
        result: Result = "refused"
    elif gone:
        result = "lost"
    else:
        result = "done" if held else "elsewhere"
    outcome = Outcome(
        case=case.id, harness=desk.harness if case.by_harness else None, result=result, held=held,
        attempts=list(desk.attempts), texts=placed, story=sections(pages.story), findings=sections(pages.findings),
        ticket=pages.ticket)
    if case.way_on is not None and result == "refused":
        desk.attempts.clear()
        wants = await case.way_on(desk)
        pages = await desk.pages()
        outcome.way_on = list(desk.attempts)
        outcome.way_on_worked = desk.attempts[-1].saved and all(want.holds(pages) for want in wants)
    return outcome


@pytest.fixture
def desk_of(
    api, caller, factory_home, factory_work_item_project, add_work_item_project_resources, monkeypatch,  # noqa: F811
    tmp_path, request,
):
    """A Project with one repository, the window, the hook app and an Anton that is installed."""
    assert Path(cowork.__file__).is_relative_to(Path(__file__).parents[2]), "another checkout's code would run"
    _, _, tools = caller
    tools.headers["X-Cowork-MCP-Client"] = BRIDGE
    SQLModel.metadata.create_all(db_session.get_engine(factory_home.db_uri),
                                 tables=[Conversation.__table__, Message.__table__])
    monkeypatch.setattr(anton_launch, "installed_anton_version", lambda: "available")
    monkeypatch.setattr(launch_routes, "anton_package_version", lambda: "available")
    monkeypatch.setattr("cowork.harnesses.base.available_harness_ids", lambda: ["anton"])

    async def no_turn(*, turn, ui_locale):
        """The go's first turn, which no model answers here."""

    monkeypatch.setattr(launch_routes, "start_anton_turn", no_turn)
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(make_repository(tmp_path, "parser")), default_branch="staging"))

    async def run(case: Case, harness: Harness) -> Outcome:
        linear = request.getfixturevalue("linear_project") if case.linear else None
        async with api as web:
            return await run_cell(Desk(
                web=web, tools=tools, db_uri=factory_home.db_uri, project_id=factory_work_item_project,
                harness=harness, home=factory_home, linear=linear), case)

    return run


_captured: list[Outcome] = []


@pytest.fixture(scope="module")
def _capture_file():
    """Write the column once every cell ran, and nothing when one failed or was left out."""
    yield
    if len(_captured) == len(CELLS):
        column = Outcomes(commit=os.environ[COMMIT_VAR], outcomes=_captured)
        Path(os.environ[CAPTURE_VAR]).write_text(column.model_dump_json(indent=1) + "\n", encoding="utf-8",
                                                 newline="\n")


@pytest.mark.skipif(CAPTURE_VAR not in os.environ, reason=f"captures a column only with {CAPTURE_VAR} set")
@pytest.mark.parametrize(("case", "harness"), [pytest.param(each, harness, id=cell) for each, harness, cell in CELLS])
async def test_capture(desk_of, _capture_file, case, harness):
    print(f"cowork from {cowork.__file__}")
    _captured.append(await desk_of(case, harness))
