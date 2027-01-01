"""A Claude Code writer's own plan ask: the effort and Ultracode it shows, an approval with other rows whose
call's PostToolUse stops the agent so its process starts again on them, and the start again that carries out that
approval."""

import logging
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from pydantic import JsonValue
from sqlalchemy import event, text
from sqlmodel import select

from cowork import capability_tokens as caps
from cowork.capability_tokens import CapabilityRecord
from cowork.db import session as db_session
from cowork.factory import auto_mode, coordinator_suggestions, snapshot
from cowork.factory import events as ev
from cowork.factory.worktree_edit_rules import NO_EDIT_RULES
from cowork.factory.ask_answers import PlanAnswer
from cowork.factory.ask_broker import finish_in_transaction, get_ask_broker, tab_only_in_transaction
from cowork.factory.ask_records import AutoAnswer, HookMatch, OpenAsk, PlanPicks, PlanRestart
from cowork.factory.claude_hook_decisions import KEEP_PLANNING, GoMode, plan_decision
from cowork.factory.claude_permission_asks import ClaudePermissions, HookReply, SettledHook
from cowork.factory.contract import FACTORY_WORK_SETTINGS_PATH, PLAN_GO_LINE, LaunchMode
from cowork.factory.coordinator_suggestions import window_suggestions
from cowork.factory.credentials import HOOK_TOKEN_HEADER, HOOKS_PATH
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.hooks import create_hook_app
from cowork.factory.library import LibraryError
from cowork.factory.models import AskRow, FactoryEventRow, FactoryHostedTab, FactorySessionRow, FactoryWorkItemRow
from cowork.factory.plan_picks import (
    PLAN_RESTART_UNAVAILABLE, held_approvals_in_transaction, plan_picks, suggested_in_plan, suggests_picks,
)
from cowork.factory.records import launch_pick
from cowork.factory.session_launches import launch_scope
from cowork.factory.session_state import SessionProjection
from cowork.factory.snapshot import read_factory_state
from cowork.factory.suggested_picks import read_anton_on_mindshub
from cowork.factory.work_item_contracts import FLOW_AGENT_LABELS, FlowAgent
from cowork.factory.work_settings import SUGGEST_PICKS_SETTING
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.setting import Setting
from tests.factory.claude_hook_driver import LaunchedAgent
from tests.factory.test_auto_mode import _log, _set_mode
from tests.factory.test_claude_agent_view import CONVERSATION, START, at
from tests.factory.test_claude_dialog_asks import QUESTIONS, VERSION, hook_answer
from tests.factory.test_claude_dialog_takeover import PlanCall, _transcript_path, _write_transcript
from tests.factory.test_claude_hook_decisions import PLAN, _decision
from tests.factory.test_hosted_tab_relaunch import (  # noqa: F401
    Agent, exited, relaunch, seq_headers, signed_in, spawned,
)
from tests.factory.test_launch_go import BEARER, START_HEADERS, WINDOW, Store, _client, store  # noqa: F401

SUGGESTION = "Suggested for the build: effort high, Ultracode on."
BODY = "# Plan\n\n1. Split the parser.\n2. Keep the cookie read."
#: The plan a writer's skill has it write: its last line suggests the build's effort and Ultracode.
SUGGESTING = f"{BODY}\n\n{SUGGESTION}"
#: The level the spawn reports the process runs at (``test_hosted_tab_relaunch.spawn_body``).
RUNNING_EFFORT = "xhigh"
#: Rows that differ from what the process runs at, as the card sends them with the approval.
RESTART = {"effort": "high", "ultracode": True}
HELD = {"decision": "plan_accepted", "restart": RESTART}
#: The same approval with the note the person wrote on it.
NOTE = "Keep the cookie read as it is."
HELD_WITH_NOTE = {**HELD, "note": NOTE}
APPROVE = {"decision": "plan_accepted"}
KEEP = {"decision": "send_back", "note": "Split the parser change out."}
#: How long after the window's answer Claude Code writes the plan's result.
SETTLES_IN = timedelta(milliseconds=1)
#: What the PostToolUse of a held approval's call answers for Build: Claude Code stops, and the window starts the
#: agent again on ``RESTART``.
RESTARTING_BUILD = {"continue": False, "stopReason": "Restarting Build on effort high with Ultracode on."}


# The parser.

def _plan(last: str, *, after: str = "") -> str:
    return f"{BODY}\n\n{last}{after}"


PARSED: list[tuple[str, str | None, PlanRestart | None]] = [
    ("plain", _plan(SUGGESTION), PlanRestart(effort="high", ultracode=True)),
    ("bold line", _plan("**Suggested for the build: effort high, Ultracode off.**"),
     PlanRestart(effort="high", ultracode=False)),
    ("bold values", _plan("Suggested for the build: effort **max**, Ultracode __on__."),
     PlanRestart(effort="max", ultracode=True)),
    ("code marks", _plan("`Suggested for the build: effort low, Ultracode off.`"), PlanRestart(effort="low", ultracode=False)),
    ("list item", _plan("- Suggested for the build: effort medium, Ultracode on."),
     PlanRestart(effort="medium", ultracode=True)),
    ("starred list item", _plan("* Suggested for the build: effort medium, Ultracode off."),
     PlanRestart(effort="medium", ultracode=False)),
    ("block quote", _plan("> Suggested for the build: effort xhigh, Ultracode off."),
     PlanRestart(effort="xhigh", ultracode=False)),
    ("list item in a quote", _plan("> + Suggested for the build: effort xhigh, Ultracode on."),
     PlanRestart(effort="xhigh", ultracode=True)),
    ("mixed case", _plan("SUGGESTED for the Build: Effort HIGH, ultracode ON."), PlanRestart(effort="high", ultracode=True)),
    ("no final period", _plan("Suggested for the build: effort low, Ultracode on"), PlanRestart(effort="low", ultracode=True)),
    *[(f"level {level}", _plan(f"Suggested for the build: effort {level}, Ultracode off."),
       PlanRestart(effort=level, ultracode=False)) for level in ("low", "medium", "high", "xhigh", "max")],
    ("trailing blank lines", _plan(SUGGESTION, after="\n\n   \n\t\n"), PlanRestart(effort="high", ultracode=True)),
    ("a level Claude Code takes no --effort for", _plan("Suggested for the build: effort ultrathink, Ultracode on."), None),
    ("a level of no name", _plan("Suggested for the build: effort extreme, Ultracode off."), None),
    ("Ultracode neither on nor off", _plan("Suggested for the build: effort high, Ultracode yes."), None),
    ("more text after the suggestion on its line", _plan("Suggested for the build: effort high, Ultracode on. Go."), None),
    ("not the last line", _plan(SUGGESTION, after="\n\nThen open the PR."), None),
    ("no suggestion", BODY, None),
    ("None", None, None),
    ("empty", "", None),
    ("blank", "  \n\n ", None),
]


@pytest.mark.parametrize(("plan", "suggested"), [(plan, suggested) for _, plan, suggested in PARSED],
                         ids=[case for case, _, _ in PARSED])
def test_the_plans_last_line_names_the_suggestion(plan, suggested):
    assert suggested_in_plan(plan=plan) == suggested


# ``plan_decision`` itself.

DECIDED: list[tuple[str, dict[str, Any], GoMode, dict[str, Any]]] = [
    ("a click's approval in acceptEdits", APPROVE, "acceptEdits",
     {"behavior": "allow", "updatedInput": PLAN,
      "updatedPermissions": [{"type": "setMode", "mode": "acceptEdits", "destination": "session"}]}),
    ("a click's approval in default", APPROVE, "default",
     {"behavior": "allow", "updatedInput": PLAN,
      "updatedPermissions": [{"type": "setMode", "mode": "default", "destination": "session"}]}),
    ("Auto's approval never sets acceptEdits", {**APPROVE, "by_auto": True}, "acceptEdits",
     {"behavior": "allow", "updatedInput": PLAN,
      "updatedPermissions": [{"type": "setMode", "mode": "default", "destination": "session"}]}),
    ("an approval with rows gets the same allow", HELD, "acceptEdits",
     {"behavior": "allow", "updatedInput": PLAN,
      "updatedPermissions": [{"type": "setMode", "mode": "acceptEdits", "destination": "session"}]}),
    ("Keep planning with a note", KEEP, "acceptEdits", {"behavior": "deny", "message": KEEP["note"]}),
    ("Keep planning with no note", {"decision": "send_back"}, "default", {"behavior": "deny", "message": KEEP_PLANNING}),
]


@pytest.mark.parametrize(("body", "go_mode", "decided"), [(body, mode, decided) for _, body, mode, decided in DECIDED],
                         ids=[case for case, _, _, _ in DECIDED])
def test_the_hook_answers_each_plan_answer(body, go_mode, decided):
    assert _decision(plan_decision(tool_input=PLAN, answer=PlanAnswer.model_validate(body), go_mode=go_mode, edit_rules=NO_EDIT_RULES)) == decided


# A writer through the real routes.

@dataclass
class Writer:
    """One Claude Code agent of the store's project, launched as the launcher records it, whose hooks a test stores
    as the hook route does and whose transcript the test writes as Claude Code does."""

    store: Store
    agent: Agent
    hooks: LaunchedAgent
    transcript: Path
    calls: list[PlanCall]

    def hook(self, received_at: datetime, kind: str, **fields: JsonValue) -> HookReply | None:
        return self.hooks.send(received_at=received_at, fields={
            "session_id": self.agent.conversation, "hook_event_name": kind, "cwd": "/work/wt",
            "transcript_path": str(self.transcript), **fields,
        })

    def plan(self, received_at: datetime, text: str = SUGGESTING, **fields: JsonValue) -> HookReply | None:
        """The agent's ExitPlanMode, whose call the transcript records just before the hook."""
        self.calls.append(PlanCall(tool_use_id=f"toolu_plan_{len(self.calls)}", plan=text,
                                   called=received_at - timedelta(milliseconds=100)))
        _write_transcript(self.transcript, self.calls)
        return self.hook(received_at, "PermissionRequest", prompt_id="p1", tool_name="ExitPlanMode",
                         tool_input={"plan": text}, permission_mode="plan", **fields)

    def settled(self, *, sent: datetime, by: str) -> None:
        """Claude Code applies the hook's answer to the newest plan a moment after it was sent."""
        self.calls[-1] = self.calls[-1].model_copy(update={"settled": sent + SETTLES_IN, "settled_by": by})
        _write_transcript(self.transcript, self.calls)

    def reported(self, *, sent: datetime, tool_use_id: str | None = None) -> HookReply | None:
        """Claude Code runs the newest plan's call on the window's approval and reports it with PostToolUse. It
        writes the call's result only after the hook answered, and answers the hook's reply."""
        reply = self.post_tool_use(sent + SETTLES_IN, tool_use_id=tool_use_id)
        self.settled(sent=sent, by="hook_allow")
        return reply

    def post_tool_use(self, received_at: datetime, *, tool_use_id: str | None = None) -> HookReply | None:
        """The PostToolUse of the newest plan's call, with the transcript as it stands."""
        call = self.calls[-1]
        return self.hook(received_at, "PostToolUse", prompt_id="p1", tool_name="ExitPlanMode",
                         tool_use_id=tool_use_id or call.tool_use_id, tool_input={"plan": call.plan},
                         tool_response={"plan": call.plan}, permission_mode="acceptEdits")

    def next_plan_at(self) -> datetime:
        """When the agent's next plan opens: after the newest one settled, and never ahead of the real clock by
        more than a moment, so the window's answer to it is sent after it opened."""
        newest = self.calls[-1].settled
        assert newest is not None
        return max(datetime.now(UTC), newest + SETTLES_IN)


async def launched_writer(client: httpx.AsyncClient, store: Store, tmp_path: Path, *, flow_agent: FlowAgent = "build",
                          ultracode: bool = False, register: bool = True, launch_mode: LaunchMode = "own_login",
                          conversation: str = CONVERSATION, prompt_id: str = "p1",
                          harness_version: str = VERSION) -> Writer:
    """A writer that started in ``acceptEdits`` and plans in plan mode, as its work item's current agent. With
    ``register`` off, desktop main hasn't registered its process yet. ``conversation``, ``prompt_id`` and
    ``harness_version`` are those of the Claude Code session whose hooks the test sends, such as a recording's."""
    session_id = str(uuid4())
    # A work item with no kind runs Start work alone, and Build's relaunch resolves the skills of a flow that holds it.
    # The item is where the writer runs: in progress, at the writer's own step, with the writer as the newest
    # start of that step. A coordinator runs on no work item, and the item stays at its Build step.
    with write_transaction(db_uri=store.db_uri) as db:
        item = db.get(FactoryWorkItemRow, store.work_item_id)
        # Debug runs on a debug work item, and every other writer on a feature.
        item.work_kind = "debug" if flow_agent == "debug" else "feature"
        item.state, item.flow_step = "in_progress", "build"
        if flow_agent != "coordinator":
            item.flow_step, item.first_session_id = flow_agent, session_id
        db.add(item)
    pick = ev.HarnessPick(harness="claude_code", model="claude-opus-5-5", mode="manual", launch_mode=launch_mode)
    launch = append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        user_id="owner", project_id=store.project_id, session_id=session_id, harness="claude_code", source="launcher",
        work_item_id=None if flow_agent == "coordinator" else store.work_item_id, at=START,
        data=ev.SessionLaunchingData(
            name=f"{flow_agent}-1", flow_agent=flow_agent, mode="manual", model="claude-opus-5-5", effort=RUNNING_EFFORT,
            ultracode=ultracode, launch_mode=launch_mode, harness_version=harness_version, launch=launch_pick(launched=pick),
            started_by="user",
        ),
    )).row
    agent = Agent(session_id=session_id, launch_seq=launch.seq, conversation=conversation)
    if register:
        # No permission flag, so Approve plan goes on in the mode the agent started in.
        await spawned(client=client, agent=agent, seq=launch.seq, permission_pick=None)
    capability = CapabilityRecord(purpose="hooks", session_id=session_id, scope=launch_scope(db_uri=store.db_uri, launch=launch))
    writer = Writer(store=store, agent=agent, transcript=_transcript_path(tmp_path, conversation), calls=[], hooks=LaunchedAgent(
        db_uri=store.db_uri, session_id=session_id, name=f"{flow_agent}-1", flow_agent=flow_agent,
        work_item_id=launch.work_item_id, launched_at=START, launch_seq=launch.seq, capability=capability,
        permissions=ClaudePermissions(store.db_uri),
    ))
    writer.hook(at(1), "SessionStart", source="startup")
    writer.hook(at(2), "UserPromptSubmit", prompt="Plan the ticket", prompt_id=prompt_id, permission_mode="acceptEdits")
    return writer


def in_launch(writer: Writer, launch_seq: int) -> Writer:
    """The writer as the process of its later launch ``launch_seq``, whose hooks carry that launch."""
    agent = replace(writer.agent, launch_seq=launch_seq)
    with read_transaction(db_uri=writer.store.db_uri) as db:
        launch = db.get(FactoryEventRow, launch_seq)
    capability = CapabilityRecord(purpose="hooks", session_id=agent.session_id,
                                  scope=launch_scope(db_uri=writer.store.db_uri, launch=launch))
    return replace(writer, agent=agent, hooks=replace(writer.hooks, launch_seq=launch_seq, capability=capability))


def takes_the_go(writer: Writer) -> None:
    """The writer's process is ready, and the window types the go's line into it."""
    resumed = writer.next_plan_at()
    writer.hook(resumed, "SessionStart", source="resume")
    writer.hook(resumed + SETTLES_IN, "UserPromptSubmit", prompt=PLAN_GO_LINE, prompt_id="p2", permission_mode="plan")


async def started_again(client: httpx.AsyncClient, writer: Writer) -> tuple[Writer, dict[str, Any]]:
    """The window ends the writer's process and starts it again on the same conversation. Answers the writer as
    its new process, whose hooks carry the new launch, and the relaunch's answer."""
    await exited(client=client, agent=writer.agent, quitting=True)
    # The same Claude Code version starts again, one whose dialogs the Inbox answers.
    response = await relaunch(client=client, session_id=writer.agent.session_id, intent="restore",
                              seq=writer.agent.launch_seq, harness_version=VERSION)
    assert response.status_code == 200, response.text
    again = in_launch(writer, response.json()["launch_seq"])
    await spawned(client=client, agent=again.agent, seq=again.agent.launch_seq, permission_pick=None)
    takes_the_go(again)
    return again, response.json()


def ask_rows(writer: Writer) -> list[AskRow]:
    with read_transaction(db_uri=writer.store.db_uri) as db:
        return list(db.exec(select(AskRow).where(AskRow.session_id == writer.agent.session_id)
                            .order_by(AskRow.opened_seq)).all())


def newest_ask(writer: Writer) -> AskRow:
    return ask_rows(writer)[-1]


def card(writer: Writer, ask_id: str) -> OpenAsk:
    return next(ask for ask in read_factory_state(db_uri=writer.store.db_uri).open_asks if ask.ask_id == ask_id)


async def answer(client: httpx.AsyncClient, ask_id: str, body: dict[str, Any]) -> httpx.Response:
    return await client.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=START_HEADERS, json=body)


def row_restart(writer: Writer) -> PlanRestart | None:
    """The restart the snapshot's row of the agent asks the window for."""
    row, = [row for row in read_factory_state(db_uri=writer.store.db_uri).sessions
            if row.session_id == writer.agent.session_id]
    return row.plan_restart


def go_held(writer: Writer) -> bool:
    """Whether the snapshot's row of the agent says a go is held for its start again."""
    return row_restart(writer) is not None


def stop_of(reply: HookReply | None) -> dict[str, JsonValue] | None:
    """The JSON the hook route prints for a hook's reply, or None for its empty answer."""
    if reply is None:
        return None
    assert isinstance(reply, SettledHook)
    return reply.answer.body()


def window_picks(writer: Writer) -> list[dict]:
    """The effort picks the window saved for the agent."""
    return [event.data for event in events_after(db_uri=writer.store.db_uri, after=0)
            if event.session_id == writer.agent.session_id and event.kind == "effort.changed" and event.source == "window"]


def picks(writer: Writer) -> tuple[str | None, bool, str | None, bool]:
    """The agent's pick on its row, and the effort and Ultracode its tab passes the next start."""
    with read_transaction(db_uri=writer.store.db_uri) as db:
        pick = SessionProjection.model_validate(db.get(FactorySessionRow, writer.agent.session_id).projection).pick
        tab = db.get(FactoryHostedTab, writer.agent.session_id)
        return pick.effort, pick.ultracode, tab.resume_effort, tab.ultracode


async def test_a_plan_ask_shows_the_running_picks_and_the_plans_suggestion(store, tmp_path, monkeypatch):
    # The app's settings and the Factory's records share one database, as in the app (``test_branch_prefix.client``).
    monkeypatch.setattr(db_session.settings.database, "uri", store.db_uri)
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path, ultracode=True)
        writer.plan(at(3))
        ask_id = newest_ask(writer).ask_id
        assert card(writer, ask_id).plan_picks == PlanPicks(
            running_effort=RUNNING_EFFORT, running_ultracode=True, suggested_effort="high", suggested_ultracode=True,
        )
        # With "Suggest each agent's picks" off the card opens on what the process runs at.
        off = await client.put(FACTORY_WORK_SETTINGS_PATH, headers=WINDOW,
                               json={"suggest_picks": False, "new_work_item_mode": "manual"})
        assert off.status_code == 200, off.text
        assert card(writer, ask_id).plan_picks == PlanPicks(running_effort=RUNNING_EFFORT, running_ultracode=True)


async def test_a_plan_that_suggests_nothing_shows_the_running_picks_alone(store, tmp_path):
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        writer.plan(at(3), text=BODY)
        assert card(writer, newest_ask(writer).ask_id).plan_picks == PlanPicks(
            running_effort=RUNNING_EFFORT, running_ultracode=False,
        )


#: Asks of the same writer that are not its own plan for the Inbox, so their cards carry no rows.
NOT_A_PLAN_FOR_THE_INBOX: list[tuple[str, str, dict[str, JsonValue], dict[str, JsonValue], list[str]]] = [
    ("a question", "AskUserQuestion", QUESTIONS, {}, ["inbox", "tab"]),
    ("a command", "Bash", {"command": "make test"}, {}, ["inbox", "tab"]),
    ("a subagent's plan, which only its tab answers", "ExitPlanMode", {"plan": SUGGESTING},
     {"agent_id": "subagent-1", "agent_type": "Plan"}, ["tab"]),
    ("a plan the card can't show, which only its tab answers", "ExitPlanMode",
     {"plan": f"Set password=hunter2hunter2 in the config.\n\n{SUGGESTION}"}, {}, ["tab"]),
]


@pytest.mark.parametrize(("tool", "tool_input", "fields", "answerable_in"),
                         [case[1:] for case in NOT_A_PLAN_FOR_THE_INBOX], ids=[case[0] for case in NOT_A_PLAN_FOR_THE_INBOX])
async def test_only_a_plan_the_inbox_answers_shows_the_rows(store, tmp_path, tool, tool_input, fields, answerable_in):
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        writer.hook(at(3), "PermissionRequest", prompt_id="p1", tool_name=tool, tool_input=tool_input, **fields)
        ask = card(writer, newest_ask(writer).ask_id)
        assert ask.answerable_in == answerable_in
        assert ask.plan_picks is None


#: The plain allow an approval gets in a writer that started in acceptEdits, with or without rows.
APPROVED = {
    "behavior": "allow", "updatedInput": {"plan": SUGGESTING},
    "updatedPermissions": [{"type": "setMode", "mode": "acceptEdits", "destination": "session"}],
}


async def test_an_approval_with_other_rows_is_allowed_and_its_report_stops_the_agent_and_saves_them(store, tmp_path):
    """The hook allows the plan as for any approval, so Claude Code prints no deny. The call's PostToolUse answers
    the stop that names the restart, closes the ask as answered on the window's send and saves the rows, and the
    snapshot's row asks the window for that restart."""
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        wait = writer.plan(at(3))
        ask_id = newest_ask(writer).ask_id
        running = (RUNNING_EFFORT, False, RUNNING_EFFORT, False)
        assert picks(writer) == running
        held = await answer(client, ask_id, HELD)
        assert held.status_code == 200, held.text
        assert held.json()["restart"] is True
        assert hook_answer(wait) == APPROVED
        row = newest_ask(writer)
        mark = HookMatch.model_validate(row.hook_match)
        assert (row.state, row.decision, row.sent_at is not None, mark.held, mark.held_restart) == (
            "open", "plan_accepted", True, True, PlanRestart.model_validate(RESTART),
        )
        # The agent does not have the approval yet, so its picks are the ones its process runs at.
        assert (picks(writer), window_picks(writer), row_restart(writer)) == (running, [], None)
        assert stop_of(writer.reported(sent=row.sent_at)) == RESTARTING_BUILD
        closed = newest_ask(writer)
        assert (closed.state, closed.answered_in, closed.decision, closed.answered_at) == (
            "answered", "inbox", "plan_accepted", row.sent_at,
        )
        assert picks(writer) == ("high", True, "high", True)
        assert [(data["to_effort"], data["ultracode"]) for data in window_picks(writer)] == [("high", True)]
        assert row_restart(writer) == PlanRestart.model_validate(RESTART)


async def test_only_the_held_approvals_own_report_gets_the_stop_and_only_once(store, tmp_path):
    """Another tool's report, a report of another ExitPlanMode call and a replay of the plan's own report all get
    the hook's empty answer. The plan's own report gets the stop once, and a replay of it after that gets nothing."""
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        writer.plan(at(3))
        assert (await answer(client, newest_ask(writer).ask_id, HELD)).status_code == 200
        sent_at = newest_ask(writer).sent_at
        other = writer.hook(sent_at + SETTLES_IN, "PostToolUse", prompt_id="p1", tool_name="Read",
                            tool_use_id="toolu_read", tool_input={"file_path": "/work/wt/a.py"}, tool_response="x")
        assert stop_of(other) is None
        assert newest_ask(writer).state == "open"
        own = writer.reported(sent=sent_at)
        assert stop_of(own) == RESTARTING_BUILD
        again = writer.reported(sent=sent_at)
        assert stop_of(again) is None
        later = writer.reported(sent=sent_at, tool_use_id="toolu_plan_later")
        assert stop_of(later) is None
        assert newest_ask(writer).state == "answered"


async def test_the_hook_route_prints_the_stop_for_the_held_approvals_report(store, tmp_path):
    """The relay prints what the route answers, so the route's body for the call's PostToolUse is the stop Claude
    Code reads, and its body for a replay of that report is the empty answer."""
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        writer.plan(at(3))
        assert (await answer(client, newest_ask(writer).ask_id, HELD)).status_code == 200
        call = writer.calls[-1]
        token = caps.mint(purpose="hooks", session_id=writer.agent.session_id, scope=writer.hooks.capability.scope)
        report = {
            "session_id": CONVERSATION, "hook_event_name": "PostToolUse", "cwd": "/work/wt",
            "transcript_path": str(writer.transcript), "prompt_id": "p1", "tool_name": "ExitPlanMode",
            "tool_use_id": call.tool_use_id, "tool_input": {"plan": call.plan}, "tool_response": {"plan": call.plan},
            "permission_mode": "acceptEdits",
        }
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_hook_app(db_uri=store.db_uri)), base_url="http://cowork",
        ) as hooks:
            stopped = await hooks.post(HOOKS_PATH, headers={HOOK_TOKEN_HEADER: token}, json=report)
            replayed = await hooks.post(HOOKS_PATH, headers={HOOK_TOKEN_HEADER: token}, json=report)
        assert (stopped.status_code, stopped.json()) == (200, RESTARTING_BUILD)
        assert (replayed.status_code, replayed.json()) == (200, {})
        assert newest_ask(writer).state == "answered"


async def test_a_plain_approvals_report_gets_the_empty_answer(store, tmp_path):
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        wait = writer.plan(at(3))
        assert (await answer(client, newest_ask(writer).ask_id, APPROVE)).status_code == 200
        assert hook_answer(wait) == APPROVED
        assert stop_of(writer.reported(sent=newest_ask(writer).sent_at)) is None
        assert (window_picks(writer), row_restart(writer)) == ([], None)


@pytest.mark.parametrize("ultracode", [False, True])
async def test_rows_equal_to_what_the_process_runs_at_are_a_plain_approval(store, tmp_path, ultracode):
    """The card sends rows only when they differ, and the server reads rows that match the running effort and
    Ultracode as no restart: the hook gets the plain allow, nothing is held, the receipt names no restart, and the
    call's report gets the empty answer."""
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path, ultracode=ultracode)
        wait = writer.plan(at(3))
        same = await answer(client, newest_ask(writer).ask_id, {
            "decision": "plan_accepted", "restart": {"effort": RUNNING_EFFORT, "ultracode": ultracode},
        })
        assert same.status_code == 200, same.text
        assert "restart" not in same.json()
        assert hook_answer(wait) == APPROVED
        mark = HookMatch.model_validate(newest_ask(writer).hook_match)
        assert (mark.held, mark.held_restart) == (False, None)
        assert stop_of(writer.reported(sent=newest_ask(writer).sent_at)) is None
        assert (window_picks(writer), row_restart(writer)) == ([], None)


async def test_rows_that_change_only_ultracode_restart_the_agent(store, tmp_path):
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        writer.plan(at(3))
        held = await answer(client, newest_ask(writer).ask_id, {
            "decision": "plan_accepted", "restart": {"effort": RUNNING_EFFORT, "ultracode": True},
        })
        assert held.json()["restart"] is True
        assert stop_of(writer.reported(sent=newest_ask(writer).sent_at)) == {
            "continue": False, "stopReason": f"Restarting Build on effort {RUNNING_EFFORT} with Ultracode on.",
        }


#: Each writer, and the line its held go types: the step its plan goes on to.
WRITER_GO_LINES: list[tuple[FlowAgent, str]] = [
    ("build", "Your plan is approved. Go on to Code."),
    ("debug", "Your plan is approved. Go on to Fix."),
    ("review", "Your plan is approved. Go on to Push fixes."),
]


@pytest.mark.parametrize(("flow_agent", "line"), WRITER_GO_LINES, ids=[agent for agent, _ in WRITER_GO_LINES])
async def test_debugs_plan_and_reviews_fix_plan_carry_the_rows_and_restart_as_builds_plan_does(
    store, tmp_path, flow_agent, line,
):
    """Debug's plan and Review's Fix plan are each writer's own Claude Code plan, as Build's is: the card shows the
    effort and Ultracode the process runs at beside the plan's suggestion, and an approval with other rows stops the
    agent at its report, which names the writer, and saves the rows once the agent has the approval. The start
    again's go names the writer's own next step."""
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path, flow_agent=flow_agent)
        wait = writer.plan(at(3))
        ask_id = newest_ask(writer).ask_id
        assert card(writer, ask_id).plan_picks == PlanPicks(
            running_effort=RUNNING_EFFORT, running_ultracode=False, suggested_effort="high", suggested_ultracode=True,
        )
        held = await answer(client, ask_id, HELD)
        assert held.status_code == 200, held.text
        assert held.json()["restart"] is True
        assert hook_answer(wait) == APPROVED
        assert stop_of(writer.reported(sent=newest_ask(writer).sent_at)) == {
            "continue": False, "stopReason": f"Restarting {FLOW_AGENT_LABELS[flow_agent]} on effort high with Ultracode on.",
        }
        assert (newest_ask(writer).state, newest_ask(writer).decision) == ("answered", "plan_accepted")
        assert picks(writer) == ("high", True, "high", True)
        await exited(client=client, agent=writer.agent, quitting=True)
        again = await relaunch(client=client, session_id=writer.agent.session_id, intent="restore",
                               seq=writer.agent.launch_seq)
        assert again.status_code == 200, again.text
        assert again.json()["held_plan_go"]["line"] == line


async def test_a_held_approval_the_agent_never_got_leaves_its_picks_as_they_were(store, tmp_path):
    """The hook's request ended before the answer came, so the dialog is the Terminal's and the hold is gone.
    The agent's saved picks are the ones it had, and nothing says the window changed them."""
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        before = picks(writer)
        wait = writer.plan(at(3))
        ask_id = newest_ask(writer).ask_id
        wait.response.set_result(None)
        lost = await answer(client, ask_id, HELD)
        assert (lost.status_code, lost.json()) == (409, {"reason": "hold_lost"})
        mark = HookMatch.model_validate(newest_ask(writer).hook_match)
        assert (mark.held, mark.held_restart) == (False, None)
        assert (picks(writer), window_picks(writer)) == (before, [])
        # The Terminal then takes the plan, and the ask's close saves nothing either.
        writer.settled(sent=datetime.now(UTC), by="user_reject")
        writer.hook(datetime.now(UTC) + timedelta(seconds=2), "Stop", prompt_id="p1", last_assistant_message="Waiting")
        assert newest_ask(writer).state == "answered_in_tab"
        assert (picks(writer), window_picks(writer)) == (before, [])


async def test_an_approval_with_no_rows_lets_the_agent_go_on_and_saves_nothing(store, tmp_path):
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        wait = writer.plan(at(3))
        approved = await answer(client, newest_ask(writer).ask_id, APPROVE)
        assert approved.status_code == 200, approved.text
        assert "restart" not in approved.json()
        assert hook_answer(wait) == {
            "behavior": "allow", "updatedInput": {"plan": SUGGESTING},
            "updatedPermissions": [{"type": "setMode", "mode": "acceptEdits", "destination": "session"}],
        }
        assert picks(writer) == (RUNNING_EFFORT, False, RUNNING_EFFORT, False)
        assert window_picks(writer) == []
        assert not HookMatch.model_validate(newest_ask(writer).hook_match).held


@pytest.mark.parametrize("body", [{**KEEP, "restart": RESTART}, {"decision": "send_back", "by_auto": True},
                                  {**HELD, "by_auto": True}],
                         ids=["Keep planning with rows", "Keep planning marked as Auto's", "Auto's approval with rows"])
async def test_only_a_clicks_approval_takes_rows_and_only_an_approval_takes_autos_mark(store, tmp_path, body):
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        wait = writer.plan(at(3))
        refused = await answer(client, newest_ask(writer).ask_id, body)
        assert refused.status_code == 422, refused.text
        row = newest_ask(writer)
        assert (row.state, row.sent_at, row.decision) == ("open", None, None)
        assert not wait.response.done()
        assert window_picks(writer) == []


#: Each agent whose plan's card shows no rows, since an approval that changed one would be refused: an agent whose
#: plan goes on to no build, as under the person's own plan default, and a writer whose picks take no save.
ROWS_NOT_TAKEN: list[tuple[str, FlowAgent, bool]] = [
    ("a coordinator whose launch is open", "coordinator", True),
    ("Plan", "start_work", True),
    ("PR review", "pr_review", True),
    ("Answer", "answer", True),
    ("a writer whose process hasn't registered", "build", False),
]


@pytest.mark.parametrize(("flow_agent", "register"), [case[1:] for case in ROWS_NOT_TAKEN],
                         ids=[case[0] for case in ROWS_NOT_TAKEN])
async def test_rows_the_agent_cant_take_refuse_the_approval_and_leave_the_plan_open(
    store, tmp_path, flow_agent, register,
):
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path, flow_agent=flow_agent, register=register)
        wait = writer.plan(at(3))
        ask_id = newest_ask(writer).ask_id
        shown = card(writer, ask_id)
        assert ("inbox" in shown.answerable_in, shown.plan_picks) == (True, None)
        refused = await answer(client, ask_id, HELD)
        assert (refused.status_code, refused.json()) == (409, {"reason": PLAN_RESTART_UNAVAILABLE})
        row = newest_ask(writer)
        assert (row.state, row.sent_at, row.decision, HookMatch.model_validate(row.hook_match).held) == (
            "open", None, None, False,
        )
        assert not wait.response.done()
        assert window_picks(writer) == []
        # An approval that sends no rows still goes through.
        assert (await answer(client, ask_id, APPROVE)).status_code == 200
        assert hook_answer(wait)["behavior"] == "allow"


@pytest.mark.parametrize(("body", "by", "decision"), [(HELD, "hook_allow", "plan_accepted"),
                                                     (KEEP, "hook_deny", "send_back")],
                         ids=["held approval", "Keep planning"])
async def test_the_transcript_confirms_a_held_approval_as_the_approval(store, tmp_path, body, by, decision):
    """A held approval reaches Claude Code as an allow and Keep planning as a deny. With no report of the call, the
    transcript's record of the sent answer closes the ask on the decision the window sent."""
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        writer.plan(at(3))
        sent = await answer(client, newest_ask(writer).ask_id, body)
        assert sent.status_code == 200, sent.text
        sent_at = newest_ask(writer).sent_at
        writer.settled(sent=sent_at, by=by)
        writer.hook(sent_at + timedelta(seconds=2), "Stop", prompt_id="p1", last_assistant_message="Waiting")
        row = newest_ask(writer)
        assert (row.state, row.answered_in, row.decision, row.answered_at) == ("answered", "inbox", decision, sent_at)


async def _plan_answered(client: httpx.AsyncClient, writer: Writer, *, opened: datetime, body: dict[str, Any],
                         by: str) -> datetime:
    """One plan, answered from the Inbox, which Claude Code applies. ``restart`` is a held approval's: the call's
    report gets the stop and closes the ask. Answers when it was sent."""
    writer.plan(opened, text=f"{BODY}\n3. Plan of {opened.isoformat()}.\n\n{SUGGESTION}")
    sent = await answer(client, newest_ask(writer).ask_id, body)
    assert sent.status_code == 200, sent.text
    sent_at = newest_ask(writer).sent_at
    if by == "restart":
        assert stop_of(writer.reported(sent=sent_at)) == RESTARTING_BUILD
    else:
        writer.settled(sent=sent_at, by=by)
    return sent_at


async def test_the_start_again_after_a_held_approval_goes_on_to_code_once(store, tmp_path):
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        assert not go_held(writer)
        writer.plan(at(3))
        assert (await answer(client, newest_ask(writer).ask_id, HELD_WITH_NOTE)).status_code == 200
        sent_at = newest_ask(writer).sent_at
        # The call has not run, so the approval is not the agent's yet and no start carries it.
        assert (newest_ask(writer).state, go_held(writer)) == ("open", False)
        assert HookMatch.model_validate(newest_ask(writer).hook_match).held_note == NOTE
        assert stop_of(writer.reported(sent=sent_at)) == RESTARTING_BUILD
        assert (newest_ask(writer).state, go_held(writer)) == ("answered", True)
        await exited(client=client, agent=writer.agent, quitting=True)
        assert go_held(writer)
        first = await relaunch(client=client, session_id=writer.agent.session_id, intent="restore",
                               seq=writer.agent.launch_seq)
        assert first.status_code == 200, first.text
        answered = first.json()
        # A click's approval goes on in the mode the agent started in, on the rows the approval saved, with the
        # note the person wrote on it.
        assert answered["held_plan_go"] == {"permission_mode": "acceptEdits", "line": PLAN_GO_LINE, "note": NOTE}
        assert (answered["effort"], answered["ultracode"], answered["resume_effort"]) == ("high", True, "high")
        # A later launch is on record, so the row asks the window to end no process for the go.
        assert not go_held(writer)

        # The process of that start takes the go's line and goes on, then quits: its own start again types no
        # second go.
        again = in_launch(writer, answered["launch_seq"])
        await spawned(client=client, agent=again.agent, seq=answered["launch_seq"], pid=4243, permission_pick=None)
        takes_the_go(again)
        await exited(client=client, agent=again.agent, quitting=True, seq=answered["launch_seq"], pid=4243)
        second = await relaunch(client=client, session_id=writer.agent.session_id, intent="restore",
                                seq=answered["launch_seq"])
        assert second.status_code == 200, second.text
        assert "held_plan_go" not in second.json()


async def test_another_sessions_message_in_the_restarted_process_leaves_the_held_go_for_the_next_start(store, tmp_path):
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        writer.plan(at(3))
        assert (await answer(client, newest_ask(writer).ask_id, HELD)).status_code == 200
        writer.reported(sent=newest_ask(writer).sent_at)
        await exited(client=client, agent=writer.agent, quitting=True)
        response = await relaunch(client=client, session_id=writer.agent.session_id, intent="restore",
                                  seq=writer.agent.launch_seq, harness_version=VERSION)
        again = in_launch(writer, response.json()["launch_seq"])
        await spawned(client=client, agent=again.agent, seq=again.agent.launch_seq, permission_pick=None)
        resumed = again.next_plan_at()
        again.hook(resumed, "SessionStart", source="resume")
        again.hook(resumed + SETTLES_IN, "UserPromptSubmit", prompt_id="p2", permission_mode="plan",
                   prompt='<cross-session-message from="uds:/tmp/cc-socks/5426.sock">\nhi\n</cross-session-message>')
        with read_transaction(db_uri=store.db_uri) as db:
            assert writer.agent.session_id in held_approvals_in_transaction(session=db, session_ids=[writer.agent.session_id])
        again.hook(resumed + 2 * SETTLES_IN, "UserPromptSubmit", prompt="Go on", prompt_id="p3", permission_mode="plan")
        with read_transaction(db_uri=store.db_uri) as db:
            assert held_approvals_in_transaction(session=db, session_ids=[writer.agent.session_id]) == {}


async def test_an_approval_held_for_an_agent_with_no_build_step_carries_no_go(store, tmp_path):
    """An approval held before only a writer's plan could take one, as a store kept from then holds it. The Plan
    agent has no build step to go on to, so its start again carries no go."""
    async with _client() as client:
        agent = await launched_writer(client, store, tmp_path, flow_agent="start_work")
        sent_at = await _plan_answered(client, agent, opened=at(3), body=APPROVE, by="hook_allow")
        agent.hook(sent_at + timedelta(seconds=2), "Stop", prompt_id="p1", last_assistant_message="Waiting")
        with write_transaction(db_uri=store.db_uri) as db:
            row = db.get(AskRow, newest_ask(agent).ask_id)
            row.hook_match = HookMatch.model_validate(row.hook_match).model_copy(
                update={"held": True},
            ).model_dump(mode="json")
            db.add(row)
        await exited(client=client, agent=agent.agent, quitting=True)
        again = await relaunch(client=client, session_id=agent.agent.session_id, intent="restore",
                               seq=agent.agent.launch_seq)
        assert again.status_code == 200, again.text
        assert "held_plan_go" not in again.json()


async def test_an_agent_whose_launch_closed_holds_no_process_and_its_resume_still_carries_the_go(store, tmp_path):
    """The held process ends on its own before the window starts it again, so no process is left to end: the row
    says no go is held, and the window asks for no restart. The person's Resume still carries the go."""
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        sent_at = await _plan_answered(client, writer, opened=at(3), body=HELD_WITH_NOTE, by="restart")
        writer.hook(sent_at + timedelta(seconds=2), "Stop", prompt_id="p1", last_assistant_message="Waiting")
        assert go_held(writer)
        await exited(client=client, agent=writer.agent, quitting=False)
        assert not go_held(writer)
        resumed = await relaunch(client=client, session_id=writer.agent.session_id, intent="resume",
                                 seq=writer.agent.launch_seq)
        assert resumed.status_code == 200, resumed.text
        assert resumed.json()["held_plan_go"] == {"permission_mode": "acceptEdits", "line": PLAN_GO_LINE, "note": NOTE}


#: How a start again ended before the window typed the go's line into it: desktop main's failure before the
#: process registered, with no hook of the launch, and a process that reported ready and ended before any prompt.
UNTYPED_STARTS = ["failed_with_no_hooks", "ended_before_a_prompt"]


@pytest.mark.parametrize("ended", UNTYPED_STARTS)
async def test_a_start_again_that_never_typed_the_go_leaves_it_for_the_next_start(store, tmp_path, ended):
    """The go belongs to the plan ask and not to a launch: every start of the agent carries it until one typed
    it. A start again that failed before its process took the line leaves the agent's Resume to carry the same
    go, with its mode, line and note, and the start after the one that typed it carries none."""
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        sent_at = await _plan_answered(client, writer, opened=at(3), body=HELD_WITH_NOTE, by="restart")
        writer.hook(sent_at + timedelta(seconds=2), "Stop", prompt_id="p1", last_assistant_message="Waiting")
        go = {"permission_mode": "acceptEdits", "line": PLAN_GO_LINE, "note": NOTE}

        # The window ends the held process and starts the agent again, as its row asks.
        assert go_held(writer)
        await exited(client=client, agent=writer.agent, quitting=True)
        restart = await relaunch(client=client, session_id=writer.agent.session_id, intent="resume",
                                 seq=writer.agent.launch_seq)
        assert restart.status_code == 200, restart.text
        assert restart.json()["held_plan_go"] == go
        failed = in_launch(writer, restart.json()["launch_seq"])
        if ended == "failed_with_no_hooks":
            await exited(client=client, agent=failed.agent, quitting=False, exit_code=None, pid=None)
        else:
            await spawned(client=client, agent=failed.agent, pid=4243, permission_pick=None)
            failed.hook(failed.next_plan_at(), "SessionStart", source="resume")
            await exited(client=client, agent=failed.agent, quitting=False, exit_code=1, pid=4243)
        # No process waits on the go now, so the row asks the window to end none.
        assert not go_held(failed)

        # The user's Resume carries the go the failed start never typed.
        resume = await relaunch(client=client, session_id=writer.agent.session_id, intent="resume",
                                seq=failed.agent.launch_seq)
        assert resume.status_code == 200, resume.text
        assert resume.json()["held_plan_go"] == go
        assert (resume.json()["effort"], resume.json()["ultracode"]) == ("high", True)

        # That start types the line, so the start after it carries no second go.
        resumed = in_launch(writer, resume.json()["launch_seq"])
        await spawned(client=client, agent=resumed.agent, pid=4244, permission_pick=None)
        takes_the_go(resumed)
        await exited(client=client, agent=resumed.agent, quitting=True, pid=4244)
        later = await relaunch(client=client, session_id=writer.agent.session_id, intent="restore",
                               seq=resumed.agent.launch_seq)
        assert later.status_code == 200, later.text
        assert "held_plan_go" not in later.json()


@pytest.mark.parametrize(("cleared", "carries"), [(False, True), (True, False)])
async def test_only_a_start_on_the_plans_conversation_carries_its_go(store, tmp_path, cleared, carries):
    """The go's line names a plan, so it goes only into the conversation that holds the plan. A start that
    resumes the conversation the agent's process moved to after the approval carries no go."""
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        sent_at = await _plan_answered(client, writer, opened=at(3), body=HELD, by="restart")
        writer.hook(sent_at + timedelta(seconds=2), "Stop", prompt_id="p1", last_assistant_message="Waiting")
        resumes = CONVERSATION
        if cleared:
            # The user's /clear in the held process, before the window ended it.
            resumes = str(uuid4())
            writer.hook(sent_at + timedelta(seconds=3), "SessionEnd", reason="clear")
            writer.hook(sent_at + timedelta(seconds=4), "SessionStart", source="clear", session_id=resumes)
        await exited(client=client, agent=writer.agent, quitting=True)
        response = await relaunch(client=client, session_id=writer.agent.session_id, intent="resume",
                                  seq=writer.agent.launch_seq)
        assert response.status_code == 200, response.text
        assert response.json()["harness_session_id"] == resumes
        assert ("held_plan_go" in response.json()) is carries


#: Each row is the agent's plans in order, each with the answer the Inbox sent and the verdict Claude Code applied,
#: whether Auto sent the answers, and the go the start again carries. Auto answers only an agent on MindsHub, on a
#: work item in Auto, and approves as shown, so its approval holds no go (``auto_mode``).
HISTORIES: list[tuple[str, list[tuple[dict[str, Any], str]], bool, dict[str, str | None] | None]] = [
    ("a held approval", [(HELD, "restart")], False,
     {"permission_mode": "acceptEdits", "line": PLAN_GO_LINE, "note": None}),
    ("Auto's approval", [({**APPROVE, "by_auto": True}, "hook_allow")], True, None),
    ("Keep planning, then a held approval", [(KEEP, "hook_deny"), (HELD_WITH_NOTE, "restart")], False,
     {"permission_mode": "acceptEdits", "line": PLAN_GO_LINE, "note": NOTE}),
    ("an approval as the process runs", [(APPROVE, "hook_allow")], False, None),
    ("a held approval, then Keep planning", [(HELD, "restart"), (KEEP, "hook_deny")], False, None),
]


@pytest.mark.parametrize(("plans", "by_auto", "go"), [case[1:] for case in HISTORIES], ids=[case[0] for case in HISTORIES])
async def test_only_a_start_again_whose_newest_plan_was_held_goes_on_to_code(store, tmp_path, plans, by_auto, go):
    async with _client() as client:
        if by_auto:
            await _set_mode(client, store.work_item_id, "auto")
        writer = await launched_writer(client, store, tmp_path, launch_mode="mindshub" if by_auto else "own_login")
        sent_at = START
        for index, (body, by) in enumerate(plans):
            sent_at = await _plan_answered(client, writer, opened=at(3) if index == 0 else writer.next_plan_at(),
                                           body=body, by=by)
        writer.hook(sent_at + timedelta(seconds=2), "Stop", prompt_id="p1", last_assistant_message="Waiting")
        assert [(row.state, row.decision) for row in ask_rows(writer)] == [
            ("answered", body["decision"]) for body, _ in plans
        ]
        assert {row.answered_in for row in ask_rows(writer)} == {"auto" if by_auto else "inbox"}
        await exited(client=client, agent=writer.agent, quitting=True)
        # The row says a go is held exactly when the start again answers one, and never after it.
        assert go_held(writer) is (go is not None)
        response = await relaunch(client=client, session_id=writer.agent.session_id, intent="restore",
                                  seq=writer.agent.launch_seq)
        assert response.status_code == 200, response.text
        assert response.json().get("held_plan_go") == go
        assert not go_held(writer)


async def test_a_clicks_held_go_goes_into_a_start_on_the_persons_own_sign_in(store, tmp_path):
    """Build runs on Claude · MindsHub on a work item in Auto, and the person's click held it for a start again.
    The person then starts it again on their own sign-in, as after its relaunch on MindsHub was refused. The
    person's own approval goes on with them, so that start carries the go."""
    async with _client() as client:
        await _set_mode(client, store.work_item_id, "auto")
        writer = await launched_writer(client, store, tmp_path, launch_mode="mindshub")
        sent_at = await _plan_answered(client, writer, opened=at(3), body=HELD, by="restart")
        writer.hook(sent_at + timedelta(seconds=2), "Stop", prompt_id="p1", last_assistant_message="Waiting")
        assert (newest_ask(writer).answered_in, go_held(writer)) == ("inbox", True)
        await exited(client=client, agent=writer.agent, quitting=True)
        own = await relaunch(client=client, session_id=writer.agent.session_id, intent="resume",
                             seq=writer.agent.launch_seq,
                             headers={**seq_headers(seq=writer.agent.launch_seq), **WINDOW}, launch_mode="own_login")
        assert own.status_code == 200, own.text
        assert (own.json()["launch_mode"], own.json().get("held_plan_go")) == ("own_login", {
            "permission_mode": "acceptEdits", "line": PLAN_GO_LINE, "note": None,
        })
        assert "untyped_plan_go" not in own.json()


async def test_a_plan_the_agent_opens_after_its_held_approval_takes_the_go_away(store, tmp_path):
    """The agent called ExitPlanMode again before the window ended its process, as on the person's prompt in its
    Terminal: the start again carries no go, since the newest plan, still open, was never approved."""
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        await _plan_answered(client, writer, opened=at(3), body=HELD, by="restart")
        writer.plan(writer.next_plan_at(), text=BODY)
        held, newer = ask_rows(writer)
        assert (held.state, held.decision, newer.state) == ("answered", "plan_accepted", "open")
        assert not go_held(writer)
        await exited(client=client, agent=writer.agent, quitting=True)
        response = await relaunch(client=client, session_id=writer.agent.session_id, intent="restore",
                                  seq=writer.agent.launch_seq)
        assert response.status_code == 200, response.text
        assert "held_plan_go" not in response.json()


# Auto's own answer to a writer's plan, on a work item in Auto whose writer runs on Claude · MindsHub.

#: Auto's approval, as the window sends it, and the answer the snapshot offers: the plan as shown, whatever it
#: suggests, for the process as it runs.
AUTO_APPROVE = {**APPROVE, "by_auto": True}
AUTO_AS_SHOWN = AutoAnswer(decision="plan_accepted")
#: Auto's log line for that approval, naming what the process runs at.
APPROVED_LINE = f"Approved Build's plan, for a build at {RUNNING_EFFORT} effort with Ultracode off."
#: What the hook gives the agent for Auto's approval: it goes on in default mode, never acceptEdits.
AUTO_ALLOW = {
    "behavior": "allow", "updatedInput": {"plan": SUGGESTING},
    "updatedPermissions": [{"type": "setMode", "mode": "default", "destination": "session"}],
}
ANOTHER_SUGGESTION = f"{BODY}\n3. Then the cache.\n\nSuggested for the build: effort max, Ultracode off."


async def _auto_writer(client: httpx.AsyncClient, store: Store, tmp_path: Path, *, flow_agent: FlowAgent = "build") -> Writer:
    await _set_mode(client, store.work_item_id, "auto")
    return await launched_writer(client, store, tmp_path, flow_agent=flow_agent, launch_mode="mindshub")


@pytest.mark.parametrize(("flow_agent", "approves"), [
    ("build", True), ("debug", True), ("review", True), ("start_work", False), ("pr_review", False), ("answer", False),
])
async def test_auto_approves_the_plan_of_build_debug_and_review_only(store, tmp_path, flow_agent, approves):
    async with _client() as client:
        writer = await _auto_writer(client, store, tmp_path, flow_agent=flow_agent)
        writer.plan(at(3))
        assert card(writer, newest_ask(writer).ask_id).auto == (AUTO_AS_SHOWN if approves else None)


async def test_switching_to_manual_while_the_writer_runs_makes_its_next_plan_wait(store, tmp_path):
    """Build runs on Claude · MindsHub on a work item in Auto, and the person switches the work item to Manual. The
    plan Build opens next waits on the person: the snapshot offers no answer, the route refuses Auto's, and the
    person's click approves it."""
    async with _client() as client:
        writer = await _auto_writer(client, store, tmp_path)
        await _set_mode(client, store.work_item_id, "manual")
        wait = writer.plan(at(3))
        ask_id = newest_ask(writer).ask_id
        assert card(writer, ask_id).auto is None
        declined = await answer(client, ask_id, AUTO_APPROVE)
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
        approved = await answer(client, ask_id, APPROVE)
        assert approved.status_code == 200, approved.text
        assert hook_answer(wait)["behavior"] == "allow"
        assert _log(store, store.work_item_id) == []


async def test_auto_leaves_a_subagents_plan_to_the_person(store, tmp_path):
    async with _client() as client:
        writer = await _auto_writer(client, store, tmp_path)
        writer.plan(at(3))
        ask_id = newest_ask(writer).ask_id
        assert card(writer, ask_id).auto == AUTO_AS_SHOWN
        # The same dialog, as the hook of Build's subagent reports it.
        with write_transaction(db_uri=store.db_uri) as db:
            row = db.get(AskRow, ask_id)
            row.hook_match = {**row.hook_match, "agent": True}
            db.add(row)
        assert card(writer, ask_id).auto is None


async def test_auto_approves_each_plan_as_shown_and_never_restarts_the_agent(store, tmp_path):
    """Build's plan suggests high effort with Ultracode on, and its process runs at xhigh with Ultracode off. Auto
    offers a plain approval, and the route refuses Auto's approval with the suggestion's rows before it reads
    anything. The plain approval lets the agent go on in default mode, holds nothing and saves no picks, and the log
    names what the process runs at. The agent's next plan, which suggests other picks again, gets the same offer."""
    async with _client() as client:
        writer = await _auto_writer(client, store, tmp_path)
        before = picks(writer)
        wait = writer.plan(at(3))
        ask_id = newest_ask(writer).ask_id
        assert card(writer, ask_id).plan_picks == PlanPicks(
            running_effort=RUNNING_EFFORT, running_ultracode=False, suggested_effort="high", suggested_ultracode=True,
        )
        assert card(writer, ask_id).auto == AUTO_AS_SHOWN
        with_rows = await answer(client, ask_id, {**AUTO_APPROVE, "restart": RESTART})
        assert with_rows.status_code == 422, with_rows.text
        row = newest_ask(writer)
        assert (row.state, row.sent_at, row.decision, HookMatch.model_validate(row.hook_match).held) == (
            "open", None, None, False,
        )
        assert not wait.response.done()
        assert _log(store, store.work_item_id) == []
        approved = await answer(client, ask_id, AUTO_APPROVE)
        assert approved.status_code == 200, approved.text
        assert "restart" not in approved.json()
        assert hook_answer(wait) == AUTO_ALLOW
        assert not HookMatch.model_validate(newest_ask(writer).hook_match).held
        assert (picks(writer), window_picks(writer)) == (before, [])
        assert _log(store, store.work_item_id) == [APPROVED_LINE]
        writer.settled(sent=newest_ask(writer).sent_at, by="hook_allow")
        writer.plan(writer.next_plan_at(), text=ANOTHER_SUGGESTION)
        later = newest_ask(writer)
        assert later.state == "open"
        assert card(writer, later.ask_id).auto == AUTO_AS_SHOWN


async def test_auto_leaves_a_plan_to_the_person_while_a_held_approval_waits_for_its_start_again(store, tmp_path):
    """The person's click approved Build's plan with other rows, which holds the agent for a start again. The
    agent calls ExitPlanMode again before the window starts it again: an approval of that plan would send it on
    to Code in the process the restart replaces, so the plan waits on the person. Once the start again happened,
    Auto approves the agent's plans again."""
    async with _client() as client:
        writer = await _auto_writer(client, store, tmp_path)
        sent_at = await _plan_answered(client, writer, opened=at(3), body=HELD, by="restart")
        writer.hook(sent_at + timedelta(seconds=2), "Stop", prompt_id="p1", last_assistant_message="Waiting")
        held = newest_ask(writer)
        assert (held.state, held.answered_in, go_held(writer)) == ("answered", "inbox", True)
        wait = writer.plan(writer.next_plan_at(), text=ANOTHER_SUGGESTION)
        early = newest_ask(writer)
        assert (early.state, card(writer, early.ask_id).auto) == ("open", None)
        declined = await answer(client, early.ask_id, AUTO_APPROVE)
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
        assert not wait.response.done()
        # The person's own click still answers it.
        assert (await answer(client, early.ask_id, KEEP)).status_code == 200
        writer.settled(sent=newest_ask(writer).sent_at, by="hook_deny")
        writer.hook(newest_ask(writer).sent_at + timedelta(seconds=2), "Stop", prompt_id="p1", last_assistant_message="Planning")
        assert newest_ask(writer).state == "answered"
        writer, _ = await started_again(client, writer)
        writer.plan(writer.next_plan_at(), text=ANOTHER_SUGGESTION)
        assert card(writer, newest_ask(writer).ask_id).auto == AUTO_AS_SHOWN


async def test_auto_approves_only_the_plan_of_the_work_items_current_agent(store, tmp_path):
    """Two Builds of one work item with a plan open each: Auto approves the plan of the one that started last,
    and the plan the earlier one left open waits on the person."""
    async with _client() as client:
        earlier = await _auto_writer(client, store, tmp_path / "earlier")
        wait = earlier.plan(at(3))
        left_open = newest_ask(earlier).ask_id
        assert card(earlier, left_open).auto == AUTO_AS_SHOWN
        current = await launched_writer(client, store, tmp_path / "current", launch_mode="mindshub")
        current.plan(at(3))
        assert card(current, newest_ask(current).ask_id).auto == AUTO_AS_SHOWN
        assert card(earlier, left_open).auto is None
        declined = await answer(client, left_open, AUTO_APPROVE)
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
        assert not wait.response.done()
        assert _log(store, store.work_item_id) == []
        # The person's own click still answers the earlier agent's plan.
        assert (await answer(client, left_open, HELD)).status_code == 200


def _refused_value(store: Store) -> None:
    """Store a "Suggest each agent's picks" that the settings' own model refuses, as a hand edit of the database
    could, so every read of the person's two Factory settings fails."""
    with write_transaction(db_uri=store.db_uri) as db:
        db.add(Setting(key=SUGGEST_PICKS_SETTING, value="sometimes"))


def _settings_table_gone(store: Store) -> None:
    """Move the app's settings table away, so its read fails as the read of a table that can't be opened does."""
    with write_transaction(db_uri=store.db_uri) as db:
        db.exec(text("ALTER TABLE settings RENAME TO settings_moved"))


#: Each way the read of the person's Factory settings fails.
UNREADABLE_WORK_SETTINGS = [
    ("a stored value the settings refuse", _refused_value),
    ("the settings table can't be read", _settings_table_gone),
]


@pytest.mark.parametrize("unreadable", [case for _, case in UNREADABLE_WORK_SETTINGS],
                         ids=[name for name, _ in UNREADABLE_WORK_SETTINGS])
async def test_a_plan_whose_settings_cant_be_read_shows_no_suggestion_and_auto_still_approves_it(
    store, tmp_path, caplog, unreadable,
):
    """The same open plan of Build on a work item in Auto. With a working read of the person's "Suggest each
    agent's picks", its card shows the plan's suggestion. When that read fails, the snapshot still serves the
    Inbox: the plan's card opens on what the process runs at, with no suggestion, and the read logs the failure
    once. Auto approves a plan as shown and reads no suggestion, so its answer stands either way."""
    async with _client() as client:
        writer = await _auto_writer(client, store, tmp_path)
        wait = writer.plan(at(3))
        ask_id = newest_ask(writer).ask_id
        running = PlanPicks(running_effort=RUNNING_EFFORT, running_ultracode=False)
        working = card(writer, ask_id)
        assert (working.plan_picks, working.auto) == (
            running.model_copy(update={"suggested_effort": "high", "suggested_ultracode": True}), AUTO_AS_SHOWN,
        )
        unreadable(store)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="cowork.factory.plan_picks"):
            served = await client.get("/api/v1/factory/state", headers=BEARER)
            # The card's rows need the setting, and the snapshot reads it once.
            warned = [record.levelno for record in caplog.records if record.name == "cowork.factory.plan_picks"]
        assert warned == [logging.WARNING]
        assert served.status_code == 200, served.text
        plan, = [ask for ask in served.json()["open_asks"] if ask["ask_id"] == ask_id]
        assert (PlanPicks.model_validate(plan["plan_picks"]), AutoAnswer.model_validate(plan["auto"])) == (
            running, AUTO_AS_SHOWN,
        )
        approved = await answer(client, ask_id, AUTO_APPROVE)
        assert approved.status_code == 200, approved.text
        assert hook_answer(wait) == AUTO_ALLOW
        assert _log(store, store.work_item_id) == [APPROVED_LINE]


@pytest.mark.parametrize("read", [
    pytest.param(suggests_picks, id="the plan's suggestion"),
    pytest.param(partial(window_suggestions, owner="owner", items=[]), id="the coordinator's suggestion"),
    pytest.param(read_anton_on_mindshub, id="Anton's payer"),
])
def test_a_failed_read_of_the_settings_leaves_its_transaction_working(store, monkeypatch, read):
    """PostgreSQL refuses every later statement of a transaction in which one failed, unless a savepoint held it."""
    monkeypatch.setattr(coordinator_suggestions, "suggestions_in_transaction", lambda **_: {"wi_1": object()})
    _settings_table_gone(store)
    with read_transaction(db_uri=store.db_uri) as session:
        assert not read(session=session)
        assert session.exec(select(FactoryWorkItemRow.id)).all() is not None


async def test_one_snapshot_reads_an_open_plans_rows_once_for_its_card_and_none_for_auto(store, tmp_path, monkeypatch):
    async with _client() as client:
        writer = await _auto_writer(client, store, tmp_path)
        writer.plan(at(3))
        ask_id = newest_ask(writer).ask_id
        reads: list[str] = []

        def counted(*, session, row: AskRow, suggest: bool) -> PlanPicks | None:
            reads.append(row.ask_id)
            return plan_picks(session=session, row=row, suggest=suggest)

        monkeypatch.setattr(snapshot, "plan_picks", counted)
        monkeypatch.setattr(auto_mode, "plan_picks", counted)
        shown = card(writer, ask_id)
        assert (shown.plan_picks is not None, shown.auto) == (True, AUTO_AS_SHOWN)
        assert reads == [ask_id]


async def test_autos_approval_is_in_the_decision_log_before_the_agent_gets_it(store, tmp_path, monkeypatch):
    async with _client() as client:
        writer = await _auto_writer(client, store, tmp_path)
        wait = writer.plan(at(3))
        ask_id = newest_ask(writer).ask_id

        def takes_no_line(**_: Any) -> str:
            raise LibraryError("unsupported_file")

        with monkeypatch.context() as patched:
            patched.setattr(auto_mode, "append_auto_decision", takes_no_line)
            refused = await answer(client, ask_id, AUTO_APPROVE)
        assert (refused.status_code, refused.json()) == (409, {"reason": "auto_declined"})
        row = newest_ask(writer)
        assert (row.state, row.sent_at, row.decision, HookMatch.model_validate(row.hook_match).held) == (
            "open", None, None, False,
        )
        assert not wait.response.done()
        assert window_picks(writer) == []
        assert _log(store, store.work_item_id) == []

        sent = await answer(client, ask_id, AUTO_APPROVE)
        assert sent.status_code == 200, sent.text
        assert hook_answer(wait) == AUTO_ALLOW
        assert _log(store, store.work_item_id) == [APPROVED_LINE]


async def test_autos_approval_the_agent_never_got_says_so_and_holds_nothing(store, tmp_path):
    async with _client() as client:
        writer = await _auto_writer(client, store, tmp_path)
        before = picks(writer)
        wait = writer.plan(at(3))
        ask_id = newest_ask(writer).ask_id
        # The hook's request ended with no answer, so the dialog is the Terminal's.
        wait.response.set_result(None)
        lost = await answer(client, ask_id, AUTO_APPROVE)
        assert (lost.status_code, lost.json()) == (409, {"reason": "hold_lost"})
        row = newest_ask(writer)
        assert (row.state, row.answerable_in, row.sent_at, row.decision, HookMatch.model_validate(row.hook_match).held) == (
            "open", ["tab"], None, None, False,
        )
        assert _log(store, store.work_item_id) == ["Build did not receive that answer.", APPROVED_LINE]
        assert (picks(writer), window_picks(writer)) == (before, [])


def _terminal_won(writer: Writer) -> str:
    """The person rejected the plan in the Terminal before the hook's answer applied."""
    sent_at = newest_ask(writer).sent_at
    writer.settled(sent=sent_at, by="user_reject")
    writer.hook(sent_at + timedelta(seconds=2), "Stop", prompt_id="p1", last_assistant_message="Waiting")
    return "answered_in_tab"


def _withdrawn(writer: Writer) -> str:
    """The ask closed with no answer, as when its agent ends."""
    get_ask_broker(db_uri=writer.store.db_uri).withdraw(ask_id=newest_ask(writer).ask_id, reason="session_ended")
    return "withdrawn"


def _agent_took_it(writer: Writer) -> str:
    sent_at = newest_ask(writer).sent_at
    writer.settled(sent=sent_at, by="hook_allow")
    writer.hook(sent_at + timedelta(seconds=2), "Stop", prompt_id="p1", last_assistant_message="Waiting")
    return "answered"


#: Each row is one way the ask closes once Auto's approval was sent, and whether the agent received the approval.
CLOSES_AFTER_AUTOS_ANSWER = [
    ("the Terminal's answer won", _terminal_won, False),
    ("the ask was withdrawn", _withdrawn, False),
    ("the agent took the approval", _agent_took_it, True),
]


@pytest.mark.parametrize(("close", "received"), [case[1:] for case in CLOSES_AFTER_AUTOS_ANSWER],
                         ids=[case[0] for case in CLOSES_AFTER_AUTOS_ANSWER])
async def test_the_log_says_when_autos_answer_did_not_reach_the_agent(store, tmp_path, close, received):
    """The log has "Approved Build's plan" from the answer's own write. Every close but the agent's own
    confirmation adds the line that says the agent did not receive it."""
    async with _client() as client:
        writer = await _auto_writer(client, store, tmp_path)
        writer.plan(at(3))
        sent = await answer(client, newest_ask(writer).ask_id, AUTO_APPROVE)
        assert sent.status_code == 200, sent.text
        assert _log(store, store.work_item_id) == [APPROVED_LINE]
        assert newest_ask(writer).state == "open"
        state = close(writer)
        row = newest_ask(writer)
        assert (row.state, row.answered_in) == (state, "auto" if received else ("tab" if state == "answered_in_tab" else None))
        assert _log(store, store.work_item_id) == (
            [APPROVED_LINE] if received else ["Build did not receive that answer.", APPROVED_LINE]
        )


@pytest.mark.parametrize("flow_agent", ["build", "debug"])
async def test_the_log_names_the_agent_that_asked_after_the_work_item_moved_on(store, tmp_path, flow_agent):
    """Auto approved the agent's plan, the work item went on to Review, and the approval never reached the
    agent: the line names the agent that asked, by its own launch, not the work item's step by then."""
    async with _client() as client:
        writer = await _auto_writer(client, store, tmp_path, flow_agent=flow_agent)
        writer.plan(at(3))
        assert (await answer(client, newest_ask(writer).ask_id, AUTO_APPROVE)).status_code == 200
        approved = (f"Approved {FLOW_AGENT_LABELS[flow_agent]}'s plan, "
                    f"for a build at {RUNNING_EFFORT} effort with Ultracode off.")
        assert _log(store, store.work_item_id) == [approved]
        with write_transaction(db_uri=store.db_uri) as db:
            item = db.get(FactoryWorkItemRow, store.work_item_id)
            item.flow_step = "review"
            db.add(item)
        assert _withdrawn(writer) == newest_ask(writer).state
        assert _log(store, store.work_item_id) == [f"{FLOW_AGENT_LABELS[flow_agent]} did not receive that answer.", approved]


async def test_a_held_approval_whose_picks_take_no_save_by_then_still_finishes_as_answered(store, tmp_path):
    """The agent's tab is gone between the approval and its confirmation, so its picks take no save. The ask
    still finishes as answered, and no pick is recorded."""
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        writer.plan(at(3))
        ask_id = newest_ask(writer).ask_id
        assert (await answer(client, ask_id, HELD)).status_code == 200
        with write_transaction(db_uri=store.db_uri) as db:
            db.delete(db.get(FactoryHostedTab, writer.agent.session_id))
        with write_transaction(db_uri=store.db_uri) as db:
            row = db.get(AskRow, ask_id)
            finish_in_transaction(session=db, row=row, state="answered", source="hook", at=row.sent_at)
        row = newest_ask(writer)
        assert (row.state, row.decision, HookMatch.model_validate(row.hook_match).held) == ("answered", "plan_accepted", True)
        assert window_picks(writer) == []


async def test_an_ask_left_to_its_tab_forgets_the_hold_of_the_answer_it_drops(store, tmp_path):
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        writer.plan(at(3))
        ask_id = newest_ask(writer).ask_id
        assert (await answer(client, ask_id, HELD_WITH_NOTE)).status_code == 200
        mark = HookMatch.model_validate(newest_ask(writer).hook_match)
        assert (mark.held, mark.held_note) == (True, NOTE)
        with write_transaction(db_uri=store.db_uri) as db:
            tab_only_in_transaction(session=db, row=db.get(AskRow, ask_id))
        row = newest_ask(writer)
        mark = HookMatch.model_validate(row.hook_match)
        assert (row.sent_at, row.decision, mark.held, mark.held_note) == (None, None, False, None)
        assert not go_held(writer)


async def test_a_held_approval_the_terminal_answered_first_holds_no_go(store, tmp_path):
    """The person rejected the plan in the Terminal while the window's held approval was on its way: the ask
    closes as the Terminal's, the hold and its note are gone, and no start carries a go."""
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        sent_at = await _plan_answered(client, writer, opened=at(3), body=HELD_WITH_NOTE, by="user_reject")
        writer.hook(sent_at + timedelta(seconds=2), "Stop", prompt_id="p1", last_assistant_message="Waiting")
        row = newest_ask(writer)
        mark = HookMatch.model_validate(row.hook_match)
        assert (row.state, row.decision, mark.held, mark.held_note) == ("answered_in_tab", None, False, None)
        assert not go_held(writer)
        await exited(client=client, agent=writer.agent, quitting=True)
        response = await relaunch(client=client, session_id=writer.agent.session_id, intent="restore",
                                  seq=writer.agent.launch_seq)
        assert response.status_code == 200, response.text
        assert "held_plan_go" not in response.json()


async def test_a_terminal_yes_before_a_held_approvals_report_gets_no_stop_and_saves_no_picks(store, tmp_path):
    """The person picked Yes in the Terminal while the window's held approval was on its way, so the transcript
    already holds the Terminal's result of the plan's call when the call's PostToolUse arrives. The ask closes as the
    Terminal's, the report gets the hook's empty answer, so the agent goes on in the process it runs in, the held
    rows are not saved as its picks, and the snapshot asks the window for no restart."""
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        writer.plan(at(3))
        running = picks(writer)
        held = await answer(client, newest_ask(writer).ask_id, HELD)
        assert held.status_code == 200, held.text
        assert held.json()["restart"] is True
        sent_at = newest_ask(writer).sent_at
        writer.settled(sent=sent_at, by="user_accept")
        assert stop_of(writer.post_tool_use(sent_at + timedelta(milliseconds=2))) is None
        row = newest_ask(writer)
        mark = HookMatch.model_validate(row.hook_match)
        assert (row.state, row.answered_in, row.decision, mark.held, mark.held_restart) == (
            "answered_in_tab", "tab", None, False, None,
        )
        assert (picks(writer), window_picks(writer), row_restart(writer)) == (running, [], None)


async def test_one_query_reads_the_held_go_of_every_row(store, tmp_path):
    """Two agents in one snapshot: the one whose held approval its plan's report confirmed says so, and the one
    whose plan was approved for the process as it runs does not. One statement reads both."""
    async with _client() as client:
        held = await launched_writer(client, store, tmp_path / "held")
        going = await launched_writer(client, store, tmp_path / "going")
        for writer, body, by in ((held, HELD, "restart"), (going, APPROVE, "hook_allow")):
            sent_at = await _plan_answered(client, writer, opened=at(3), body=body, by=by)
            writer.hook(sent_at + timedelta(seconds=2), "Stop", prompt_id="p1", last_assistant_message="Waiting")
            assert (newest_ask(writer).state, newest_ask(writer).decision) == ("answered", "plan_accepted")
        assert (go_held(held), go_held(going)) == (True, False)

        statements: list[str] = []

        def record(_conn, _cursor, statement, _parameters, _context, _executemany) -> None:
            # The transaction's own BEGIN is no read, nor is naming its organization on PostgreSQL.
            if statement.lstrip().upper().startswith("SELECT") and "set_config" not in statement:
                statements.append(statement)

        with read_transaction(db_uri=store.db_uri) as db:
            engine = db.get_bind()
            event.listen(engine, "before_cursor_execute", record)
            try:
                found = held_approvals_in_transaction(
                    session=db, session_ids=[held.agent.session_id, going.agent.session_id],
                )
            finally:
                event.remove(engine, "before_cursor_execute", record)
        assert set(found) == {held.agent.session_id}
        assert len(statements) == 1, statements
