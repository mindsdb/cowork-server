"""Both ways for kept cards (ENG-5583): one set of runs of hosted Claude Code agents whose asks a restart, a quit, the
ten-minute limit or the user's own steps cut off, recording what each run leaves in the Inbox.

A case launches its agents through the go check and the spawn route, as desktop main does, and drives them as the
agents' own processes do. Claude Code's hooks go through the hook adapter (``store_hook_with_permissions``): a
prompt, an ExitPlanMode or AskUserQuestion dialog, a Stop, a SessionEnd. ``ask_user`` calls and their cancels and
receipts go through the MCP route of the hook app, as the cowork-mcp bridge sends them. A quit hangs up each process,
whose hook holds and MCP calls drop, and then posts the exit receipt. A crash runs ``recover()`` as Cowork's next start
does. A restore, a resume or a Reopen goes through the relaunch route, and End agent through the end route. A draft PR
or Linear request, a Library page question and a secret question open through the ask broker with the fields their
own producers write, since their calls need a Build agent with repositories or a Linear connection that the go check's
agent lacks. Where a case needs a draft PR call itself, it runs in the world of draft_pr_world.py (``DRAFT_PR_CASES``).

Each run (``KeptRun``) records every ask the user can still act on in the Inbox once the case's steps are done
(``InboxAsk``): its kind, which of the case's asks it is or keeps, its state, whether the Inbox can answer it, and on a
kept card the cut and the actions it carries. It also records each of the case's own asks with its state and the
reasons it was withdrawn with (``AskSeen``), and each step's result.

The module imports only what the base commit 72d0a6e1d had, where no ask is kept. It reads a kept card's ``kept`` with
``getattr``, so an absent field reads as None. It ran in an export of that commit to capture
fixtures/kept_asks_both_ways_72d0a6e1d.json, and test_kept_asks_both_ways.py runs it at the head and compares. To
capture the base again, export the commit with `git archive`, copy this module into its tests/factory, and run this
module there as a test file, without xdist, with KEPT_ASKS_BOTH_WAYS_CAPTURE naming the fixture's path and
KEPT_ASKS_BOTH_WAYS_COMMIT the full commit: ``test_capture_runs`` and ``test_capture_draft_pr_runs`` run every case
and write the fixture once all of them ran. The export can borrow a checkout's virtual environment when the lock files
match: run from the export with PYTHONPATH naming the export and ``uv run --no-sync``, so that the environment's
editable install keeps pointing at its own checkout. Each capture test first checks that the cowork it imported is
the export's.
"""

import asyncio
import json
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from pydantic import BaseModel
from sqlmodel import select

import cowork
from cowork import app_secret
from cowork import capability_tokens as caps
from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.factory import mcp_questions
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, AskOption, AskQuestion, DraftPr, Grant
from cowork.factory.claude_hook_adapter import store_hook_with_permissions
from cowork.factory.claude_permission_asks import ClaudePermissions, HookWait
from cowork.factory.contract import (
    CLAUDE_CODE_INBOX_ANSWERS_VERSION, HOSTED_TAB_EXIT_PATH, SESSION_END_PATH, STOP_NOW_PATH, STOP_READY_PATH,
    HostedTabExit,
)
from cowork.factory.credentials import MCP_PATH, MCP_TOKEN_HEADER
from cowork.factory.draft_prs import ask_summary
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.events import HarnessPick, SessionLaunching, SessionLaunchingData
from cowork.factory.handoffs import StepDoneInput, step_done
from cowork.factory.hook_inputs import HOOK_INPUT
from cowork.factory.hooks import ReceivedHook, create_hook_app
from cowork.factory.lifecycle_receipt import read_receipt, stored_receipt
from cowork.factory.linear_contracts import LinearPart, LinearPartsCard, LinearTicketCard
from cowork.factory.mcp_bridge import QUESTION_DELIVERED, QUESTION_DISCONNECTED, QUESTION_RECEIPT_HEADER
from cowork.factory.mcp_bridge import QUESTION_RECEIPTS_SUPPORTED
from cowork.factory.models import AskRow, FactoryEventRow, FactoryWorkItemRow
from cowork.factory.records import launch_pick
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_close_ends import CLOSE_NOTE_WAIT
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import draft_pr_world
from tests.factory.draft_pr_world import CALL, RECORDED, short_deadline
from tests.factory.test_hosted_tab_relaunch import Agent, relaunch, seq_headers, spawned
from tests.factory.test_launch_go import (  # noqa: F401 - store is the capture's fixture
    DESKTOP, HANDOFF, OWNER, PICK, Store, _client, check, recorded_go, store,
)
from tests.factory.test_start_box import START
from tests.support.waits import HANG_SECONDS

#: The cowork-mcp bridge's client id, which names each call with its request id.
BRIDGE = "5" * 32
PID = 4242
PLAN = "# Plan\n\n1. Split the parser.\n2. Keep the cookie read.\n3. Retry the sync job three times."
PARSER = {"question": "Which parser?", "header": "Parser", "multiSelect": False, "options": [
    {"label": "streaming", "description": "Reads as it goes"}, {"label": "batch", "description": "Reads all"},
]}
DRAFT = DraftPr(repo="acme/alpha", head="work/retry", base="main", title="Retry the sync job",
                body="Retries the sync job three times.", agent="build")
TICKET = LinearTicketCard(team="ENG", priority=2, title="Retry the sync job", description="Retries it three times.")
#: The ``ask_user`` question each agent asks, and the option the user picks.
QUESTION = {"question": "Which parser should the sync job use?", "options": ["streaming", "batch"]}
PICKED = {"answers": [{"index": 0, "values": ["streaming"]}]}


class InboxAsk(BaseModel):
    """One ask the user can still act on once the case's steps are done: an open ask the snapshot lists."""

    kind: str
    #: The case's name for the ask, or for a kept card, the name of the ask it keeps. An ask the case didn't open
    #: itself, such as a hand-off's card, goes by its kind.
    of: str
    state: str
    #: Whether the Inbox can answer it, and not only the agent's tab.
    answerable: bool
    #: A kept card's cut and the actions it offers. None on every other ask, and on every ask at the base.
    cut: str | None = None
    actions: list[str] | None = None


class AskSeen(BaseModel):
    """One of the case's own asks once its steps are done: its state and every reason a withdrawal gave."""

    name: str
    kind: str
    state: str
    reasons: list[str]


class KeptRun(BaseModel):
    case: str
    #: Each step's result in order: a route's status, a call's result, or an answer's refusal.
    results: list[str]
    inbox: list[InboxAsk]
    asks: list[AskSeen]

    @property
    def kept(self) -> list[InboxAsk]:
        return [ask for ask in self.inbox if ask.kind == "kept_ask"]


class KeptRuns(BaseModel):
    commit: str
    runs: list[KeptRun]

    def case(self, name: str) -> KeptRun:
        run, = (run for run in self.runs if run.case == name)
        return run


@dataclass
class Tab:
    """One hosted Claude Code agent: its session, its newest launch and the conversation Claude Code runs."""

    session_id: str
    launch_seq: int
    conversation: str
    scope: SessionScope
    prompts: int = 0

    @property
    def agent(self) -> Agent:
        return Agent(session_id=self.session_id, launch_seq=self.launch_seq, conversation=self.conversation)


@dataclass
class World:
    """One case's Cowork: the store, desktop main's routes, the hook app's MCP route, and what the case opened."""

    store: Store
    desk: httpx.AsyncClient
    bridge: httpx.AsyncClient
    permissions: ClaudePermissions
    monkeypatch: pytest.MonkeyPatch
    results: list[str] = field(default_factory=list)
    #: The case's name for each ask it opened, by ask id.
    names: dict[str, str] = field(default_factory=dict)
    #: The hook holds of the dialogs each tab has on screen, by the case's name for the ask.
    holds: dict[str, HookWait] = field(default_factory=dict)
    #: When Claude Code wrote each dialog's call, by the case's name for the ask.
    called: dict[str, datetime] = field(default_factory=dict)
    #: The ``ask_user`` calls in flight, by the case's name for the ask: the tab, its request id and its task.
    calls: dict[str, tuple[Tab, int, asyncio.Task]] = field(default_factory=dict)
    requests: int = 100
    #: The draft PR world a ``DRAFT_PR_CASES`` case runs in, whose Build agents can call ``pr_create_draft``.
    draft: draft_pr_world.World | None = None

    @property
    def db_uri(self) -> str:
        return self.store.db_uri

    def row(self, name: str) -> AskRow:
        ask_id, = (ask_id for ask_id, named in self.names.items() if named == name)
        with read_transaction(db_uri=self.db_uri) as db:
            return db.get(AskRow, ask_id)

    def rows(self, **where: Any) -> list[AskRow]:
        with read_transaction(db_uri=self.db_uri) as db:
            query = select(AskRow).order_by(AskRow.opened_seq)
            for column, value in where.items():
                query = query.where(getattr(AskRow, column) == value)
            return list(db.exec(query).all())

    def named(self, *, before: set[str], name: str, **where: Any) -> str:
        """Name the one ask that opened since ``before`` and matches ``where``, and return its id."""
        ask_id, = (row.ask_id for row in self.rows(**where) if row.ask_id not in before)
        self.names[ask_id] = name
        return ask_id

    def ids(self) -> set[str]:
        return {row.ask_id for row in self.rows()}

    # Launches.

    async def launch(self, *, turns: int = 1, go: str = "next-build", store: Store | None = None) -> Tab:
        """A Start work agent on the store's work item, or on ``store``'s, launched through the go check and
        spawned, after ``turns`` turns of prompts and Stops."""
        store = store or self.store
        recorded_go(store, ask_id=go)
        session_id = str(uuid4())
        answer = await check(self.desk, session_id=session_id, ask_id=go,
                             harness_version=CLAUDE_CODE_INBOX_ANSWERS_VERSION)
        assert answer.status_code == 200, answer.text
        seq = answer.json()["launch_seq"]
        tab = Tab(session_id=session_id, launch_seq=seq, conversation=str(uuid4()), scope=SessionScope(
            db_uri=self.db_uri, user_id=OWNER, project_id=store.project_id, work_item_id=store.work_item_id,
            harness="claude_code", flow_agent=PICK.flow_agent, launch_mode=PICK.launch_mode, launch_seq=seq,
        ))
        await spawned(client=self.desk, agent=tab.agent, seq=seq)
        self.hook(tab, "SessionStart", source="startup")
        for _ in range(turns):
            self.prompt(tab)
            self.hook(tab, "Stop", prompt_id=f"p{tab.prompts}")
        return tab

    async def recorded(self, *, harness: str, flow_agent: str) -> Tab:
        """An agent on the store's work item that the launcher records on ``harness``. A Codex tab's process
        registers through the spawn route, as desktop main's does."""
        session_id = str(uuid4())
        launch_mode = "own_login" if harness == "claude_code" else None
        pick = HarnessPick(harness=harness, mode="manual", launch_mode=launch_mode)
        seq = append_event(db_uri=self.db_uri, event=SessionLaunching(
            user_id=OWNER, project_id=self.store.project_id, session_id=session_id, harness_session_id=session_id,
            work_item_id=self.store.work_item_id, harness=harness, source="launcher", data=SessionLaunchingData(
                name=f"{flow_agent}-{session_id[:8]}", flow_agent=flow_agent, launch_mode=launch_mode, mode="manual",
                launch=launch_pick(launched=pick), started_by="user",
            ),
        )).row.seq
        tab = Tab(session_id=session_id, launch_seq=seq, conversation=session_id, scope=SessionScope(
            db_uri=self.db_uri, user_id=OWNER, project_id=self.store.project_id, work_item_id=self.store.work_item_id,
            harness=harness, flow_agent=flow_agent, launch_mode=launch_mode, launch_seq=seq,
        ))
        if harness == "codex_tab":
            await spawned(client=self.desk, agent=tab.agent, seq=seq)
        return tab

    # Claude Code's hooks.

    def hook(self, tab: Tab, event: str, *, at: datetime | None = None, **fields: Any) -> HookWait | None:
        """One hook of the tab's Claude Code, received now or at ``at`` and stored as the hook route stores it; the
        hold its PermissionRequest's ask opened."""
        _, wait = store_hook_with_permissions(ReceivedHook(
            capability=CapabilityRecord(purpose="hooks", session_id=tab.session_id, scope=tab.scope),
            received_at=at or datetime.now(UTC), payload=HOOK_INPUT.validate_python({
                "session_id": tab.conversation, "hook_event_name": event, "cwd": "/work/wt",
                "transcript_path": str(self.transcript(tab)), **fields,
            }),
        ), permissions=self.permissions)
        return wait

    def prompt(self, tab: Tab, text: str = "Go on with the work item.") -> None:
        tab.prompts += 1
        self.hook(tab, "UserPromptSubmit", prompt=text, prompt_id=f"p{tab.prompts}", permission_mode="default")

    def dialog(self, tab: Tab, name: str, *, tool: str, tool_input: dict, **fields: Any) -> str:
        """A dialog the tab's agent opens in its current turn: its PermissionRequest, which opens a held ask."""
        before = self.ids()
        # Claude Code writes the call to its transcript before it sends the PermissionRequest.
        self.called[name] = datetime.now(UTC) - timedelta(milliseconds=50)
        wait = self.hook(tab, "PermissionRequest", prompt_id=f"p{tab.prompts}", tool_name=tool, tool_input=tool_input,
                         permission_mode="plan" if tool == "ExitPlanMode" else "default", **fields)
        ask_id = self.named(before=before, name=name, session_id=tab.session_id)
        if wait is not None:
            self.holds[name] = wait
        return ask_id

    def plan(self, tab: Tab, name: str = "plan", **fields: Any) -> str:
        return self.dialog(tab, name, tool="ExitPlanMode", tool_input={"plan": PLAN, "planFilePath": "/plans/sync.md"},
                           **fields)

    def ask_user_question(self, tab: Tab, name: str = "dialog") -> str:
        return self.dialog(tab, name, tool="AskUserQuestion", tool_input={"questions": [PARSER]})

    def applied(self, tab: Tab, name: str, *, tool: str, tool_input: dict) -> None:
        """Claude Code applies the Inbox's sent answer to the dialog ``name``: its transcript records the hook's
        decision, its PostToolUse reports the call, and the turn goes on."""
        use_id = f"toolu_{uuid4().hex[:12]}"
        settled = datetime.now(UTC) + timedelta(milliseconds=200)

        def stamp(at: datetime) -> str:
            return at.isoformat(timespec="milliseconds").replace("+00:00", "Z")

        lines = [
            {"type": "assistant", "timestamp": stamp(self.called[name]), "sessionId": tab.conversation, "message": {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": use_id, "name": tool, "input": tool_input}],
            }},
            {"type": "attachment", "timestamp": stamp(settled), "sessionId": tab.conversation, "attachment": {
                "type": "hook_permission_decision", "decision": "allow", "toolUseID": use_id,
                "hookEvent": "PermissionRequest"}},
            {"type": "user", "timestamp": stamp(settled), "sessionId": tab.conversation, "promptId": f"p{tab.prompts}",
             "permissionDecision": {"decision": "accept", "source": "hook"},
             "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": use_id, "content": "ok"}]}},
        ]
        transcript = self.transcript(tab)
        transcript.parent.mkdir(parents=True, exist_ok=True)
        transcript.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
        self.hook(tab, "PostToolUse", at=settled + timedelta(milliseconds=200), prompt_id=f"p{tab.prompts}",
                  tool_name=tool, tool_input=tool_input, tool_use_id=use_id, tool_response={"result": "ok"})
        self.holds.pop(name, None)

    def transcript(self, tab: Tab) -> Path:
        """Where Claude Code keeps the conversation: ``<config>/projects/<folder>/<session id>.jsonl``."""
        return self.store.home / "projects" / "-work" / f"{tab.conversation}.jsonl"

    # The MCP bridge.

    def mcp_token(self, tab: Tab) -> str:
        return caps.mint(purpose="mcp", session_id=tab.session_id, scope=tab.scope)

    async def rpc(self, tab: Tab, body: dict, *, retry: bool = False) -> httpx.Response:
        headers = {MCP_TOKEN_HEADER: self.mcp_token(tab), QUESTION_RECEIPTS_SUPPORTED: "1",
                   "X-Cowork-MCP-Client": BRIDGE}
        if retry:
            headers["X-Cowork-MCP-Retry"] = "1"
        return await self.bridge.post(MCP_PATH, headers=headers, json={"jsonrpc": "2.0", **body})

    async def call(self, tab: Tab, name: str, *, tool: str, arguments: dict, kind: str,
                   request_id: int | None = None, retry: bool = False) -> str:
        """The tab's call of ``tool``, which waits on the ask it opens; the ask's id once it opened."""
        if request_id is None:
            self.requests += 1
            request_id = self.requests
        before = self.ids()
        task = asyncio.create_task(self.rpc(tab, {"id": request_id, "method": "tools/call", "params": {
            "name": tool, "arguments": arguments}}, retry=retry))
        self.calls[name] = (tab, request_id, task)
        async with asyncio.timeout(HANG_SECONDS):
            while True:
                opened = [row for row in await asyncio.to_thread(self.rows, session_id=tab.session_id, kind=kind)
                          if row.ask_id not in before]
                if opened:
                    self.names[opened[0].ask_id] = name
                    return opened[0].ask_id
                assert not task.done(), (await task).text
                await asyncio.sleep(0.01)

    async def ask_user(self, tab: Tab, name: str = "question", *, request_id: int | None = None,
                       retry: bool = False) -> str:
        """The tab's ``ask_user`` call, which waits on its question."""
        return await self.call(tab, name, tool="ask_user", arguments=QUESTION, kind="question", request_id=request_id,
                               retry=retry)

    async def draft_pr_call(self, tab: Tab, name: str = "draft_pr") -> str:
        """The tab's ``pr_create_draft`` call, which waits on its draft PR request."""
        return await self.call(tab, name, tool="pr_create_draft", arguments=dict(CALL), kind="reaches_people")

    async def notify(self, tab: Tab, method: str, request_id: int, **params: Any) -> None:
        sent = await self.rpc(tab, {"method": method, "params": {"requestId": request_id, **params}})
        assert sent.status_code == 202, sent.text

    @property
    def questions(self) -> set[str]:
        return {name for name in self.names.values() if self.row(name).kind == "question"}

    async def call_result(self, name: str, *, confirm: bool = True) -> str:
        """What the call returned: an answer, or its refusal. The bridge confirms a delivered answer unless
        ``confirm`` is false, as when the process died before it could."""
        tab, request_id, task = self.calls.pop(name)
        async with asyncio.timeout(HANG_SECONDS):
            response = await task
        if response.status_code != 200:
            return f"{name}: HTTP {response.status_code}"
        reply = response.json()
        if "error" in reply:
            return f"{name}: error {reply['error']['message']}"
        result = reply["result"]
        receipt = response.headers.get(QUESTION_RECEIPT_HEADER)
        if confirm and receipt is not None:
            await self.notify(tab, QUESTION_DELIVERED, request_id, receipt=receipt)
        tool = "ask_user" if name in self.questions else "pr_create_draft"
        text = result["content"][0]["text"]
        return f"{tool}: {text}" if result["isError"] else f"{tool}: answered"

    # Other producers' asks.

    def open_ask(self, tab: Tab, name: str, *, kind: str, source: str, **fields: Any) -> str:
        """An ask the broker opens as its producer opens it."""
        ask_id = f"{name}-{uuid4().hex[:8]}"
        launch_seq = None if source == "sidecar" else tab.launch_seq
        opened = get_ask_broker(db_uri=self.db_uri).open(
            ask=Ask(ask_id=ask_id, kind=kind, session_id=tab.session_id, work_item_id=self.store.work_item_id,
                    harness=tab.scope.harness, **fields),
            user_id=OWNER, project_id=self.store.project_id, source=source, launch_seq=launch_seq,
            tool_name=(fields["grant"].tool_name if "grant" in fields else None),
        )
        assert opened is not None, name
        self.names[ask_id] = name
        return ask_id

    def draft_pr(self, tab: Tab, name: str = "draft_pr") -> str:
        """The draft PR request ``pr_create_draft`` opens and waits on for ten minutes."""
        return self.open_ask(
            tab, name, kind="reaches_people", source="mcp", summary=ask_summary(draft=DRAFT), draft_pr=DRAFT,
            grant=Grant(type="mcp_tool", tool_name="mcp__cowork__pr_create_draft"), answerable_in=["inbox", "tab"],
            expiry_effect="no_answer", expires_at=datetime.now(UTC) + timedelta(minutes=10),
        )

    def linear(self, tab: Tab, name: str = "linear") -> str:
        """The ticket request ``linear_issue_create`` opens and waits on."""
        return self.open_ask(
            tab, name, kind="reaches_people", source="mcp", summary=f"Create {TICKET.title} in Linear?",
            linear_write=TICKET, grant=Grant(type="mcp_tool", tool_name="mcp__cowork__linear_issue_create"),
            answerable_in=["inbox", "tab"], expiry_effect="no_answer",
            expires_at=datetime.now(UTC) + timedelta(minutes=10),
        )

    def page_question(self, tab: Tab, name: str = "page_question") -> str:
        """A question on the agent's Library page, which the sidecar opens and which waits on the user alone."""
        question = AskQuestion(text="Which parser?", options=[AskOption(label="streaming"), AskOption(label="batch")])
        return self.open_ask(tab, name, kind="question", source="sidecar", summary="Which parser?",
                             questions=[question], answerable_in=["inbox"], page_id="pg_findings", item_key="q1",
                             line=3)

    def sign_off(self, tab: Tab, name: str = "sign_off") -> str:
        """The agent's ``step_done`` on its sign-off, as its MCP call makes it."""
        before = self.ids()
        step_done(session_id=tab.session_id, scope=tab.scope,
                  args=StepDoneInput(agent_step="sign_off", summary="Retries the sync job three times.",
                                     work_kind="feature"))
        return self.named(before=before, name=name, session_id=tab.session_id, kind="sign_off")

    # The user's and Cowork's steps.

    async def answer(self, name: str, body: dict) -> None:
        row = self.row(name)
        try:
            answered = await asyncio.to_thread(get_ask_broker(db_uri=self.db_uri).answer, ask_id=row.ask_id, body=body,
                                               owner_for_mcp=lambda: OWNER)
        except AskError as refused:
            self.results.append(f"answer {name}: {refused.status_code}")
        else:
            self.results.append(f"answer {name}: {answered.state}")

    async def hang_up(self, tab: Tab, *, disconnect: bool = True) -> datetime:
        """Desktop main hangs the tab's process up: its dialogs' hook requests drop, and its MCP bridge reports each
        call in flight disconnected. The time desktop main read just before the hang-up."""
        hung_up_at = datetime.now(UTC)
        for name, wait in list(self.holds.items()):
            if self.row(name).session_id == tab.session_id:
                await wait.disconnect()
                del self.holds[name]
        if disconnect:
            for name, (called, request_id, _) in list(self.calls.items()):
                if called is tab:
                    await self.notify(tab, QUESTION_DISCONNECTED, request_id)
                    self.results.append(await self.call_result(name, confirm=False))
        return hung_up_at

    async def exit_receipt(self, tab: Tab, *, quitting: bool, exit_code: int | None,
                           hung_up_at: datetime | None = None) -> None:
        """Desktop main's exit receipt. A head that reads the hang-up time gets it, as the head's desktop sends it."""
        body: dict[str, Any] = {"quitting": quitting, "exit_code": exit_code, "pid": PID}
        if hung_up_at is not None and "hung_up_at" in HostedTabExit.model_fields:
            body["hung_up_at"] = hung_up_at.isoformat()
        posted = await self.desk.post(HOSTED_TAB_EXIT_PATH.format(session_id=tab.session_id),
                                      headers=seq_headers(seq=tab.launch_seq), json=body)
        self.results.append(f"exit receipt: {posted.status_code}")

    async def quit(self, *tabs: Tab) -> None:
        """Cowork quits: desktop main hangs each tab's process up, and then posts its quitting exit receipt."""
        for tab in tabs:
            hung_up_at = await self.hang_up(tab)
            await self.exit_receipt(tab, quitting=True, exit_code=None, hung_up_at=hung_up_at)

    async def crash(self) -> None:
        """Cowork crashed with its tabs, and starts again: its next start settles what the previous process held. A
        call that was in flight ended with that process."""
        await asyncio.to_thread(get_ask_broker(db_uri=self.db_uri).recover)
        self.holds.clear()
        for name, (_, _, task) in list(self.calls.items()):
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            del self.calls[name]
        self.results.append("crash")

    async def relaunch(self, tab: Tab, intent: str = "restore") -> None:
        """Desktop main's relaunch of the tab, and its new process's spawn and SessionStart."""
        answered = await relaunch(client=self.desk, session_id=tab.session_id, intent=intent, seq=tab.launch_seq,
                                  harness_version=CLAUDE_CODE_INBOX_ANSWERS_VERSION)
        self.results.append(f"{intent}: {answered.status_code}")
        if answered.status_code != 200:
            return
        tab.launch_seq = answered.json()["launch_seq"]
        tab.scope = replace(tab.scope, launch_seq=tab.launch_seq)
        await spawned(client=self.desk, agent=tab.agent, seq=tab.launch_seq, pid=PID)
        self.hook(tab, "SessionStart", source="startup" if intent == "reopen" else "resume")

    async def end_agent(self, tab: Tab) -> None:
        """The user's End agent: the end route, then desktop main stops the process."""
        ended = await self.desk.post(SESSION_END_PATH.format(session_id=tab.session_id), headers=DESKTOP)
        self.results.append(f"End agent: {ended.status_code}")
        await self.hang_up(tab)
        await self.exit_receipt(tab, quitting=False, exit_code=None)

    async def exit_command(self, tab: Tab) -> None:
        """The user types /exit: Claude Code's SessionEnd hook, the MCP bridge's disconnect, and exit code 0."""
        self.hook(tab, "SessionEnd", reason="prompt_input_exit")
        await self.hang_up(tab)
        await self.exit_receipt(tab, quitting=False, exit_code=0)

    async def close_work_item(self, action: str, *tabs: Tab) -> None:
        """The user's Done or Drop of the work item through the lifecycle route, with Stop chosen for each running
        agent, and the ends the close owes its agents (``work_item_close_ends``). Once the note's wait passed,
        desktop main reads the ready poll, ends each due agent through the end route with the close's body, and
        stops its process."""
        item_id = self.store.work_item_id
        route = f"/api/v1/factory/work-items/{item_id}/{action}"
        check = (await self.desk.post(route, headers=START, json={})).json()
        if check.get("needs_confirm"):
            check = (await self.desk.post(route, headers=START, json={
                "confirm": True, "confirmation_token": check["confirmation_token"],
            })).json()
        self.results.append(f"{action}: closed {check.get('closed') or check.get('dropped')}")
        for running in check.get("running_agents", []):
            stopped = await self.desk.post(STOP_NOW_PATH, headers=seq_headers(seq=running["launch_seq"]), json={
                "session_id": running["session_id"], "how": "wrap_up", "close_work_item_id": item_id,
            })
            self.results.append(f"Stop: {stopped.status_code}")
        with write_transaction(db_uri=self.db_uri) as db:
            # The note's wait passes, as the ready poll measures it from the close.
            item = db.get(FactoryWorkItemRow, item_id)
            receipt = read_receipt(stored=item.lifecycle_receipt)
            receipt.closed_at -= CLOSE_NOTE_WAIT
            item.lifecycle_receipt = stored_receipt(receipt=receipt)
        ready = (await self.desk.post(STOP_READY_PATH, headers=DESKTOP)).json()
        by_session = {tab.session_id: tab for tab in tabs}
        for due in ready.get("ending_agents", []):
            ended = await self.desk.post(SESSION_END_PATH.format(session_id=due["session_id"]), headers=DESKTOP, json={
                "close": {"work_item_id": due["work_item_id"], "launch_seq": due["launch_seq"]},
            })
            self.results.append(f"close end: {ended.status_code}")
            tab = by_session[due["session_id"]]
            await self.hang_up(tab)
            await self.exit_receipt(tab, quitting=False, exit_code=None)

    def age(self, name: str, elapsed: timedelta) -> None:
        """Move the close of the case's ask ``name`` back by ``elapsed``, as if that much time passed since it: the
        row's close and its withdrawal's event."""
        ask_id = self.row(name).ask_id
        with write_transaction(db_uri=self.db_uri) as db:
            row = db.get(AskRow, ask_id)
            row.closed_at = row.closed_at - elapsed
            for event in db.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "ask.withdrawn")).all():
                if event.data.get("ask_id") == ask_id:
                    event.received_at = event.received_at - elapsed

    def deadline(self, *names: str) -> None:
        """The wall clock passes the asks' ten minutes, and a snapshot settles their deadlines."""
        get_ask_broker(db_uri=self.db_uri).settle_deadlines(ask_ids=[self.row(name).ask_id for name in names],
                                                           now=datetime.now(UTC) + timedelta(minutes=11))

    def withdrawal_reasons(self, ask_id: str) -> list[str]:
        return [event.data["reason"] for event in events_after(db_uri=self.db_uri, after=0)
                if event.kind == "ask.withdrawn" and event.data.get("ask_id") == ask_id]

    def inbox(self) -> list[InboxAsk]:
        listed = []
        for ask in read_factory_state(db_uri=self.db_uri, owner_user_id=OWNER).open_asks:
            kept = getattr(ask, "kept", None)
            of = self.names.get(kept.kept_from if kept is not None else ask.ask_id, ask.kind)
            listed.append(InboxAsk(
                kind=ask.kind, of=of, state=ask.state, answerable="inbox" in ask.answerable_in,
                cut=kept.cut if kept is not None else None, actions=list(kept.actions) if kept is not None else None,
            ))
        return listed

    def seen(self) -> list[AskSeen]:
        seen = []
        for ask_id, name in self.names.items():
            with read_transaction(db_uri=self.db_uri) as db:
                row = db.get(AskRow, ask_id)
            seen.append(AskSeen(name=name, kind=row.kind, state=row.state, reasons=self.withdrawal_reasons(ask_id)))
        return seen


# The cases. Each starts a turn before its agent asks, as the user's prompt does.


async def _earlier_answers(world: World, tab: Tab, *, turns: int) -> None:
    """``turns`` earlier turns in which the agent asked a question that the user answered from the Inbox, and the
    bridge confirmed the answer, as in a long run."""
    for turn in range(turns):
        world.prompt(tab)
        await world.ask_user(tab, f"earlier_{turn + 1}")
        await world.answer(f"earlier_{turn + 1}", PICKED)
        world.results.append(await world.call_result(f"earlier_{turn + 1}"))
        world.hook(tab, "Stop", prompt_id=f"p{tab.prompts}")


async def _plan_quit_restore(world: World) -> None:
    """A long run: the agent's plan waits for approval when Cowork quits, and the next start restores the agent."""
    tab = await world.launch(turns=4)
    await _earlier_answers(world, tab, turns=2)
    world.prompt(tab)
    world.plan(tab)
    await world.quit(tab)
    await world.relaunch(tab, "restore")


async def _question_crash_restore(world: World) -> None:
    """The agent's ``ask_user`` question waits when Cowork crashes, and the next start restores the agent."""
    tab = await world.launch(turns=1)
    world.prompt(tab)
    await world.ask_user(tab)
    await world.crash()
    await world.relaunch(tab, "restore")


async def _dialog_quit(world: World) -> None:
    """The agent's AskUserQuestion dialog waits when Cowork quits."""
    tab = await world.launch(turns=2)
    world.prompt(tab)
    world.ask_user_question(tab)
    await world.quit(tab)


async def _draft_pr_quit(world: World) -> None:
    """The agent's draft PR request waits when Cowork quits, and the next start restores the agent."""
    tab = await world.launch(turns=3)
    world.prompt(tab)
    world.draft_pr(tab)
    await world.quit(tab)
    await world.relaunch(tab, "restore")


async def _linear_crash_restore(world: World) -> None:
    """The agent's Linear ticket request waits when Cowork crashes, and the next start restores the agent."""
    tab = await world.launch(turns=1)
    world.prompt(tab)
    world.linear(tab)
    await world.crash()
    await world.relaunch(tab, "restore")


async def _question_deadline(world: World) -> None:
    """Nobody answers the agent's ``ask_user`` question within its limit, which the case shortens."""
    world.monkeypatch.setattr(mcp_questions, "ASK_USER_TIMEOUT_SECONDS", 0.5)
    tab = await world.launch(turns=2)
    world.prompt(tab)
    await world.ask_user(tab)
    world.results.append(await world.call_result("question"))


async def _draft_pr_deadline(world: World) -> None:
    """Nobody answers the agent's draft PR request within its ten minutes."""
    tab = await world.launch(turns=1)
    world.prompt(tab)
    world.draft_pr(tab)
    world.deadline("draft_pr")


async def _resume_after_nonzero_exit(world: World) -> None:
    """The agent's Claude Code crashes alone with its plan open, exits with code 1, and the user resumes it."""
    tab = await world.launch(turns=3)
    world.prompt(tab)
    world.plan(tab)
    await world.hang_up(tab)
    await world.exit_receipt(tab, quitting=False, exit_code=1)
    await world.relaunch(tab, "resume")


async def _unconfirmed_answer_quit(world: World) -> None:
    """The user answers the agent's question from the Inbox, and Cowork quits before the bridge confirmed that the
    answer reached the agent."""
    tab = await world.launch(turns=2)
    world.prompt(tab)
    await world.ask_user(tab)
    await world.answer("question", PICKED)
    world.results.append(await world.call_result("question", confirm=False))
    await world.quit(tab)


async def _two_asks_quit(world: World) -> None:
    """The agent's ``ask_user`` question and its draft PR request both wait when Cowork quits, and the next start
    restores the agent."""
    tab = await world.launch(turns=5)
    await _earlier_answers(world, tab, turns=1)
    world.prompt(tab)
    await world.ask_user(tab)
    world.draft_pr(tab)
    await world.quit(tab)
    await world.relaunch(tab, "restore")


async def _quit_twice(world: World) -> None:
    """The agent's plan waits when Cowork quits. The next start restores the agent, and Cowork quits again before the
    user clicks anything."""
    tab = await world.launch(turns=2)
    world.prompt(tab)
    world.plan(tab)
    await world.quit(tab)
    await world.relaunch(tab, "restore")
    await world.quit(tab)
    await world.relaunch(tab, "restore")


async def _esc_ask_user(world: World) -> None:
    """The user's Esc cancels the agent's ``ask_user`` call, as Claude Code's MCP client sends it, and Cowork quits
    within the second after."""
    tab = await world.launch(turns=2)
    world.prompt(tab)
    await world.ask_user(tab)
    _, request_id, _ = world.calls["question"]
    await world.notify(tab, "notifications/cancelled", request_id)
    world.results.append(await world.call_result("question"))
    await world.quit(tab)
    await world.relaunch(tab, "restore")


async def _end_agent_plan(world: World) -> None:
    """The user ends the agent with End agent while its plan waits."""
    tab = await world.launch(turns=3)
    world.prompt(tab)
    world.plan(tab)
    await world.end_agent(tab)


async def _exit_then_resume(world: World) -> None:
    """The user types /exit while the agent's question waits, and later resumes the agent."""
    tab = await world.launch(turns=2)
    world.prompt(tab)
    await world.ask_user(tab)
    await world.exit_command(tab)
    await world.relaunch(tab, "resume")


async def _clear(world: World) -> None:
    """The user types /clear while the agent's plan waits, which starts a new conversation in the same process.
    Then Cowork quits, and the next start restores the agent."""
    tab = await world.launch(turns=2)
    world.prompt(tab)
    world.plan(tab)
    world.hook(tab, "SessionEnd", reason="clear")
    del world.holds["plan"]
    tab.conversation = str(uuid4())
    world.hook(tab, "SessionStart", source="clear")
    await world.quit(tab)
    await world.relaunch(tab, "restore")


async def _answered_in_tab(world: World) -> None:
    """The user answers the agent's AskUserQuestion dialog in the tab, and the turn ends. Then Cowork quits, and the
    next start restores the agent."""
    tab = await world.launch(turns=2)
    world.prompt(tab)
    world.ask_user_question(tab)
    world.hook(tab, "PostToolUse", prompt_id=f"p{tab.prompts}", tool_name="AskUserQuestion",
               tool_input={"questions": [PARSER]}, tool_use_id="toolu_dialog", tool_response={"answers": {}})
    world.hook(tab, "Stop", prompt_id=f"p{tab.prompts}")
    world.holds.pop("dialog", None)
    await world.quit(tab)
    await world.relaunch(tab, "restore")


async def _page_question_quit(world: World) -> None:
    """A question on the agent's Library page waits when Cowork quits, and the next start restores the agent."""
    tab = await world.launch(turns=2)
    world.prompt(tab)
    world.page_question(tab)
    await world.quit(tab)
    await world.relaunch(tab, "restore")


async def _secret_crash_restore(world: World) -> None:
    """A secret question of the agent waits when Cowork crashes, and the next start restores the agent."""
    tab = await world.launch(turns=1)
    world.prompt(tab)
    question = AskQuestion(text="Paste the staging token", options=[])
    world.open_ask(tab, "secret", kind="question", source="mcp", summary="Paste the staging token",
                   questions=[question], answerable_in=["inbox"], secret=True, expiry_effect="no_answer",
                   expires_at=datetime.now(UTC) + timedelta(minutes=10))
    await world.crash()
    await world.relaunch(tab, "restore")


async def _subagent_dialog_quit(world: World) -> None:
    """A subagent's plan waits when Cowork quits, and the next start restores the agent."""
    tab = await world.launch(turns=2)
    world.prompt(tab)
    world.plan(tab, "subagent_plan", agent_id="a91c7e2f40b3d6e1", agent_type="Plan")
    await world.quit(tab)
    await world.relaunch(tab, "restore")


async def _engine_deadline(world: World) -> None:
    """Nobody answers a Codex engine agent's ``ask_user`` question within its limit, which the case shortens."""
    world.monkeypatch.setattr(mcp_questions, "ASK_USER_TIMEOUT_SECONDS", 0.5)
    tab = await world.recorded(harness="codex_engine", flow_agent="build")
    await world.ask_user(tab)
    world.results.append(await world.call_result("question"))


async def _sign_off_quit(world: World) -> None:
    """The agent's sign-off waits for the user when Cowork quits, and the next start restores the agent."""
    tab = await world.launch(turns=4)
    world.prompt(tab)
    world.sign_off(tab)
    world.hook(tab, "Stop", prompt_id=f"p{tab.prompts}")
    await world.quit(tab)
    await world.relaunch(tab, "restore")


async def _answered_retry_quit(world: World) -> None:
    """The sidecar alone restarts while the agent's question waits, and its tab lives on. The bridge asks again
    through its restart retry, and the user answers the retry. Then Cowork quits, and the next start restores the
    agent."""
    tab = await world.launch(turns=2)
    world.prompt(tab)
    await world.ask_user(tab)
    _, request_id, _ = world.calls["question"]
    await world.crash()
    await world.ask_user(tab, "retry", request_id=request_id, retry=True)
    await world.answer("retry", PICKED)
    world.results.append(await world.call_result("retry"))
    world.hook(tab, "Stop", prompt_id=f"p{tab.prompts}")
    await world.quit(tab)
    await world.relaunch(tab, "restore")


async def _reopen_after_end_agent(world: World) -> None:
    """The user ends the agent with End agent while its plan waits, and later reopens it."""
    tab = await world.launch(turns=2)
    world.prompt(tab)
    world.plan(tab)
    await world.end_agent(tab)
    await world.relaunch(tab, "reopen")


async def _new_plan_after_restore(world: World) -> None:
    """The agent's plan waits when Cowork crashes. After the restore, the user's next prompt has the agent plan
    again."""
    tab = await world.launch(turns=1)
    world.prompt(tab)
    world.plan(tab)
    await world.crash()
    await world.relaunch(tab, "restore")
    world.prompt(tab, "Plan it again.")
    world.plan(tab, "new_plan")


async def _dismiss_then_restore(world: World) -> None:
    """The agent's plan waits when Cowork crashes. After the restore, the user dismisses every kept card in the
    Inbox. Then Cowork crashes again, and the next start restores the agent again."""
    tab = await world.launch(turns=2)
    world.prompt(tab)
    world.plan(tab)
    await world.crash()
    await world.relaunch(tab, "restore")
    kept = [ask.ask_id for ask in read_factory_state(db_uri=world.db_uri, owner_user_id=OWNER).open_asks
            if ask.kind == "kept_ask"]
    for ask_id in kept:
        await asyncio.to_thread(get_ask_broker(db_uri=world.db_uri).answer, ask_id=ask_id,
                                body={"decision": "dismiss"}, owner_for_mcp=lambda: OWNER)
    world.results.append(f"dismissed {len(kept)} kept cards")
    await world.crash()
    await world.relaunch(tab, "restore")


def _build(world: World) -> Tab:
    """A Claude Code Build that holds the work item's branch in the draft PR world, and its first prompt."""
    assert world.draft is not None
    with write_transaction(db_uri=world.db_uri) as db:
        # The kind Start work picks, whose flow goes from Build to Review.
        db.get(FactoryWorkItemRow, world.store.work_item_id).work_kind = "feature"
    session_id = str(uuid4())
    scope = draft_pr_world.launch(world.draft, session_id, harness="claude_code")
    tab = Tab(session_id=session_id, launch_seq=scope.launch_seq, conversation=RECORDED["session_id"], scope=scope)
    world.hook(tab, "SessionStart", source="startup")
    world.prompt(tab, "Open the draft PR.")
    return tab


async def _esc_draft_pr_call(world: World) -> None:
    """The user's Esc cancels Build's ``pr_create_draft`` call while its request waits, and Cowork quits within the
    second after. The next start restores Build."""
    tab = _build(world)
    await world.draft_pr_call(tab)
    _, request_id, _ = world.calls["draft_pr"]
    await world.notify(tab, "notifications/cancelled", request_id)
    world.results.append(await world.call_result("draft_pr"))
    await world.quit(tab)
    await world.relaunch(tab, "restore")


async def _draft_pr_call_quit(world: World) -> None:
    """Build's ``pr_create_draft`` call waits on its request when Cowork quits: the bridge reports the call
    disconnected after the hang-up. The next start restores Build."""
    tab = _build(world)
    await world.draft_pr_call(tab)
    await world.quit(tab)
    await world.relaunch(tab, "restore")


async def _draft_pr_call_deadline(world: World) -> None:
    """Nobody answers Build's ``pr_create_draft`` request before the call's own limit, which the case shortens."""
    short_deadline(world.monkeypatch)
    tab = _build(world)
    await world.draft_pr_call(tab)
    world.results.append(await world.call_result("draft_pr"))


# The critic pass's cases: the ordinary quits and asks around the cuts that the first set left out.


async def _idle_quit_long_run(world: World) -> None:
    """A long run: the agent asked three questions that the user answered, and it is idle when Cowork quits. The
    next start restores it."""
    tab = await world.launch(turns=5)
    await _earlier_answers(world, tab, turns=3)
    await world.quit(tab)
    await world.relaunch(tab, "restore")


async def _permission_quit(world: World) -> None:
    """Claude Code's permission prompt for a Bash command waits when Cowork quits, and the next start restores the
    agent."""
    tab = await world.launch(turns=3)
    world.prompt(tab)
    world.dialog(tab, "permission", tool="Bash", tool_input={"command": "make test"})
    await world.quit(tab)
    await world.relaunch(tab, "restore")


async def _codex_tab_question_quit(world: World) -> None:
    """A Codex tab agent's ``ask_user`` question waits when Cowork quits."""
    tab = await world.recorded(harness="codex_tab", flow_agent="start_work")
    await world.ask_user(tab)
    await world.quit(tab)


async def _earlier_cut_then_new_turn(world: World) -> None:
    """The bridge reports the agent's question disconnected, as when Claude Code restarts its MCP servers. The user
    goes on with a new prompt, and the agent works when Cowork crashes. The next start restores it."""
    tab = await world.launch(turns=2)
    world.prompt(tab)
    await world.ask_user(tab)
    _, request_id, _ = world.calls["question"]
    await world.notify(tab, QUESTION_DISCONNECTED, request_id)
    world.results.append(await world.call_result("question", confirm=False))
    world.hook(tab, "Stop", prompt_id=f"p{tab.prompts}")
    world.prompt(tab, "Skip that and go on with the parser.")
    await world.crash()
    await world.relaunch(tab, "restore")


async def _stop_then_quit_resume(world: World) -> None:
    """The user's Stop interrupts the agent while its plan waits, which answers the dialog in the tab. Then Cowork
    quits, and the user resumes the agent."""
    tab = await world.launch(turns=2)
    world.prompt(tab)
    world.plan(tab)
    stopped = await world.desk.post(STOP_NOW_PATH, headers=DESKTOP, json={"session_id": tab.session_id})
    world.results.append(f"Stop: {stopped.status_code}")
    world.hook(tab, "Stop", prompt_id=f"p{tab.prompts}")
    world.holds.pop("plan", None)
    await world.quit(tab)
    await world.relaunch(tab, "resume")


async def _answered_before_deadline(world: World) -> None:
    """The user answers the agent's question from the Inbox before its ten minutes pass, and the wall clock passes
    them later."""
    tab = await world.launch(turns=1)
    world.prompt(tab)
    await world.ask_user(tab)
    await world.answer("question", PICKED)
    world.results.append(await world.call_result("question"))
    world.deadline("question")


async def _two_agents_quit(world: World) -> None:
    """Two agents on two work items: one's plan and the other's question wait when Cowork quits. The next start
    restores both."""
    first = await world.launch(turns=3)
    item = create_work_item(db_uri=world.db_uri, owner_user_id=OWNER, project_id=world.store.project_id,
                            item=WorkItemCreate(title="Fix the cookie read"))
    second = await world.launch(turns=1, go="next-cookie", store=replace(world.store, work_item_id=item.id))
    world.prompt(first)
    world.plan(first)
    world.prompt(second)
    await world.ask_user(second)
    await world.quit(first, second)
    await world.relaunch(first, "restore")
    await world.relaunch(second, "restore")


async def _sub_issues_quit(world: World) -> None:
    """The sub-issues' card, which Cowork opens ahead of the agent at the split's approval, waits when Cowork quits.
    The next start restores the agent."""
    tab = await world.launch(turns=4)
    world.prompt(tab)
    parts = LinearPartsCard(team="ENG", priority=2, parent="ENG-12", parts=[
        LinearPart(label="a", title="Retry the sync job", description="Part a of ENG-12."),
    ])
    world.open_ask(tab, "sub_issues", kind="reaches_people", source="sidecar", summary="Create 1 sub-issue of ENG-12?",
                   linear_write=parts, grant=Grant(type="mcp_tool", tool_name="mcp__cowork__linear_issue_create"),
                   answerable_in=["inbox"])
    await world.quit(tab)
    await world.relaunch(tab, "restore")


async def _end_agent_after_restore(world: World) -> None:
    """The agent's plan waits when Cowork crashes. After the restore, the user ends the agent with End agent."""
    tab = await world.launch(turns=2)
    world.prompt(tab)
    world.plan(tab)
    await world.crash()
    await world.relaunch(tab, "restore")
    await world.end_agent(tab)


async def _plan_approved_then_quit(world: World) -> None:
    """The user approves the agent's plan from the Inbox, Claude Code applies the approval, and the agent works on
    when Cowork quits. The next start restores it."""
    tab = await world.launch(turns=2)
    world.prompt(tab)
    world.plan(tab)
    await world.answer("plan", {"decision": "plan_accepted"})
    world.applied(tab, "plan", tool="ExitPlanMode", tool_input={"plan": PLAN, "planFilePath": "/plans/sync.md"})
    await world.quit(tab)
    await world.relaunch(tab, "restore")


async def _drop_with_plan_open(world: World) -> None:
    """The user drops the work item while the agent's plan waits, and the close ends the agent."""
    tab = await world.launch(turns=3)
    world.prompt(tab)
    world.plan(tab)
    await world.close_work_item("drop", tab)


async def _done_after_restore(world: World) -> None:
    """The agent's plan waits when Cowork crashes. After the restore, the user marks the work item Done, and the
    close ends the agent."""
    tab = await world.launch(turns=2)
    world.prompt(tab)
    world.plan(tab)
    await world.crash()
    await world.relaunch(tab, "restore")
    await world.close_work_item("done", tab)


async def _unanswered_retry_quit(world: World) -> None:
    """The sidecar alone restarts while the agent's question waits, and the bridge asks again through its restart
    retry. The retry still waits when Cowork quits, and the next start restores the agent."""
    tab = await world.launch(turns=2)
    world.prompt(tab)
    await world.ask_user(tab)
    _, request_id, _ = world.calls["question"]
    await world.crash()
    await world.ask_user(tab, "retry", request_id=request_id, retry=True)
    await world.quit(tab)
    await world.relaunch(tab, "restore")


async def _crash_twice(world: World) -> None:
    """The agent's plan waits when Cowork crashes. Cowork crashes again after the restore, before the user clicks
    anything, and the next start restores the agent again."""
    tab = await world.launch(turns=2)
    world.prompt(tab)
    world.plan(tab)
    await world.crash()
    await world.relaunch(tab, "restore")
    await world.crash()
    await world.relaunch(tab, "restore")


async def _codex_tab_answered_quit(world: World) -> None:
    """The user answers a Codex tab agent's ``ask_user`` question from the Inbox, and Cowork quits afterward."""
    tab = await world.recorded(harness="codex_tab", flow_agent="start_work")
    await world.ask_user(tab)
    await world.answer("question", PICKED)
    world.results.append(await world.call_result("question"))
    await world.quit(tab)


async def _mcp_reconnect_then_crash(world: World) -> None:
    """The user reconnects Cowork's MCP server in the tab while the agent's question waits, so the bridge reports
    the question disconnected, and the agent's turn ends without it. Before the user's next prompt, Cowork crashes,
    and the next start restores the agent."""
    tab = await world.launch(turns=2)
    world.prompt(tab)
    await world.ask_user(tab)
    _, request_id, _ = world.calls["question"]
    await world.notify(tab, QUESTION_DISCONNECTED, request_id)
    world.results.append(await world.call_result("question", confirm=False))
    world.hook(tab, "Stop", prompt_id=f"p{tab.prompts}")
    await world.crash()
    await world.relaunch(tab, "restore")


async def _mcp_reconnect_then_quit(world: World) -> None:
    """The same reconnect as in ``_mcp_reconnect_then_crash``, but Cowork quits a minute later, and the next start
    restores the agent."""
    tab = await world.launch(turns=2)
    world.prompt(tab)
    await world.ask_user(tab)
    _, request_id, _ = world.calls["question"]
    await world.notify(tab, QUESTION_DISCONNECTED, request_id)
    world.results.append(await world.call_result("question", confirm=False))
    world.hook(tab, "Stop", prompt_id=f"p{tab.prompts}")
    world.age("question", timedelta(minutes=1))
    await world.quit(tab)
    await world.relaunch(tab, "restore")


async def _linear_deadline(world: World) -> None:
    """Nobody answers the agent's Linear ticket request within its ten minutes."""
    tab = await world.launch(turns=3)
    world.prompt(tab)
    world.linear(tab)
    world.deadline("linear")


async def _linear_end_agent(world: World) -> None:
    """The user ends the agent with End agent while its Linear ticket request waits."""
    tab = await world.launch(turns=3)
    world.prompt(tab)
    world.linear(tab)
    await world.end_agent(tab)


#: The cases that run in the draft PR world.
DRAFT_PR_CASES: dict[str, Callable[[World], Awaitable[None]]] = {
    "esc_draft_pr_call": _esc_draft_pr_call,
    "draft_pr_call_quit": _draft_pr_call_quit,
    "draft_pr_call_deadline": _draft_pr_call_deadline,
}
CASES: dict[str, Callable[[World], Awaitable[None]]] = {
    "plan_quit_restore": _plan_quit_restore,
    "question_crash_restore": _question_crash_restore,
    "dialog_quit": _dialog_quit,
    "draft_pr_quit": _draft_pr_quit,
    "linear_crash_restore": _linear_crash_restore,
    "question_deadline": _question_deadline,
    "draft_pr_deadline": _draft_pr_deadline,
    "resume_after_nonzero_exit": _resume_after_nonzero_exit,
    "unconfirmed_answer_quit": _unconfirmed_answer_quit,
    "two_asks_quit": _two_asks_quit,
    "quit_twice": _quit_twice,
    "esc_ask_user": _esc_ask_user,
    "end_agent_plan": _end_agent_plan,
    "exit_then_resume": _exit_then_resume,
    "clear": _clear,
    "answered_in_tab": _answered_in_tab,
    "page_question_quit": _page_question_quit,
    "secret_crash_restore": _secret_crash_restore,
    "subagent_dialog_quit": _subagent_dialog_quit,
    "engine_deadline": _engine_deadline,
    "sign_off_quit": _sign_off_quit,
    "answered_retry_quit": _answered_retry_quit,
    "reopen_after_end_agent": _reopen_after_end_agent,
    "new_plan_after_restore": _new_plan_after_restore,
    "dismiss_then_restore": _dismiss_then_restore,
    "idle_quit_long_run": _idle_quit_long_run,
    "permission_quit": _permission_quit,
    "codex_tab_question_quit": _codex_tab_question_quit,
    "earlier_cut_then_new_turn": _earlier_cut_then_new_turn,
    "stop_then_quit_resume": _stop_then_quit_resume,
    "answered_before_deadline": _answered_before_deadline,
    "two_agents_quit": _two_agents_quit,
    "sub_issues_quit": _sub_issues_quit,
    "end_agent_after_restore": _end_agent_after_restore,
    "plan_approved_then_quit": _plan_approved_then_quit,
    "drop_with_plan_open": _drop_with_plan_open,
    "done_after_restore": _done_after_restore,
    "unanswered_retry_quit": _unanswered_retry_quit,
    "crash_twice": _crash_twice,
    "codex_tab_answered_quit": _codex_tab_answered_quit,
    "mcp_reconnect_then_crash": _mcp_reconnect_then_crash,
    "mcp_reconnect_then_quit": _mcp_reconnect_then_quit,
    "linear_deadline": _linear_deadline,
    "linear_end_agent": _linear_end_agent,
}
#: Every case, in the fixture's order.
ALL_CASES = [*CASES, *DRAFT_PR_CASES]
#: The cases whose cut asks the head must keep, one card for each.
MUST_HOLD = (
    "plan_quit_restore", "question_crash_restore", "dialog_quit", "draft_pr_quit", "linear_crash_restore",
    "question_deadline", "draft_pr_deadline", "resume_after_nonzero_exit", "unconfirmed_answer_quit", "two_asks_quit",
    "quit_twice", "draft_pr_call_quit", "draft_pr_call_deadline", "codex_tab_question_quit", "two_agents_quit",
    "unanswered_retry_quit", "crash_twice", "linear_deadline", "engine_deadline",
)
#: The cases whose Inbox must stay as the base left it.
FREE = tuple(case for case in ALL_CASES if case not in MUST_HOLD)


async def _run(world: World, name: str) -> KeptRun:
    await {**CASES, **DRAFT_PR_CASES}[name](world)
    assert not world.calls, f"{name} left calls in flight: {list(world.calls)}"
    get_ask_broker(db_uri=world.db_uri).release_closed(ask_ids=[row.ask_id for row in world.rows()])
    return KeptRun(case=name, results=world.results, inbox=world.inbox(), asks=world.seen())


async def run_case(store: Store, name: str, monkeypatch: pytest.MonkeyPatch) -> KeptRun:
    """Run case ``name`` of ``CASES`` in a Cowork of its own, and record what it left."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    hook_app = httpx.ASGITransport(app=create_hook_app(db_uri=store.db_uri))
    async with _client() as desk, httpx.AsyncClient(transport=hook_app, base_url="http://cowork") as bridge:
        return await _run(World(store=store, desk=desk, bridge=bridge, permissions=ClaudePermissions(store.db_uri),
                                monkeypatch=monkeypatch), name)


async def run_draft_pr_case(draft: draft_pr_world.World, name: str, monkeypatch: pytest.MonkeyPatch,
                            home: Path) -> KeptRun:
    """Run case ``name`` of ``DRAFT_PR_CASES`` in the draft PR world, with desktop main's routes beside it."""
    monkeypatch.setattr(app_secret, "_handoff", HANDOFF)
    store = Store(db_uri=draft.db_uri, project_id=draft.project_id, work_item_id=draft.item_id, home=home)
    async with _client() as desk:
        permissions = ClaudePermissions(draft.db_uri)
        return await _run(World(store=store, desk=desk, bridge=draft.client, permissions=permissions,
                                monkeypatch=monkeypatch, draft=draft), name)


#: The capture's settings: the fixture's path, and the commit the run is at.
CAPTURE_PATH_VAR = "KEPT_ASKS_BOTH_WAYS_CAPTURE"
CAPTURE_COMMIT_VAR = "KEPT_ASKS_BOTH_WAYS_COMMIT"
_captured: dict[str, KeptRun] = {}


@pytest.fixture(scope="module")
def _capture_file():
    """Write the fixture once every case ran, and nothing when one failed or was left out."""
    yield
    if set(_captured) == set(ALL_CASES):
        fixture = KeptRuns(commit=os.environ[CAPTURE_COMMIT_VAR], runs=[_captured[name] for name in ALL_CASES])
        Path(os.environ[CAPTURE_PATH_VAR]).write_text(fixture.model_dump_json(indent=1) + "\n", encoding="utf-8")


@pytest.mark.skipif(CAPTURE_PATH_VAR not in os.environ, reason=f"captures the fixture only with {CAPTURE_PATH_VAR} set")
@pytest.mark.parametrize("case", list(CASES))
async def test_capture_runs(store, monkeypatch, _capture_file, case):
    # The capture measures the checkout it runs in, never code installed from another one.
    assert Path(cowork.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[2])
    _captured[case] = await run_case(store, case, monkeypatch)


world = draft_pr_world.world


@pytest.mark.skipif(CAPTURE_PATH_VAR not in os.environ, reason=f"captures the fixture only with {CAPTURE_PATH_VAR} set")
@pytest.mark.parametrize("case", list(DRAFT_PR_CASES))
async def test_capture_draft_pr_runs(world, monkeypatch, tmp_path, _capture_file, case):
    assert Path(cowork.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[2])
    _captured[case] = await run_draft_pr_case(world, case, monkeypatch, tmp_path)
