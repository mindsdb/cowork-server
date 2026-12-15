"""A Claude Code writer's own plan ask: the effort and Ultracode it shows, an approval that holds the agent so its
process starts again on other picks, and the start again that carries out that approval."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from pydantic import JsonValue
from sqlmodel import select

from cowork.capability_tokens import CapabilityRecord
from cowork.db import session as db_session
from cowork.factory import auto_mode
from cowork.factory import events as ev
from cowork.factory.ask_answers import PlanAnswer
from cowork.factory.ask_broker import tab_only_in_transaction
from cowork.factory.ask_records import AutoAnswer, HookMatch, OpenAsk, PlanPicks, PlanRestart
from cowork.factory.claude_hook_decisions import HOLD_PLAN, KEEP_PLANNING, GoMode, plan_decision
from cowork.factory.claude_permission_asks import ClaudePermissions, HookWait
from cowork.factory.contract import FACTORY_WORK_SETTINGS_PATH, PLAN_GO_LINE, LaunchMode
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.library import LibraryError
from cowork.factory.models import AskRow, FactoryHostedTab, FactorySessionRow, FactoryWorkItemRow
from cowork.factory.plan_picks import PLAN_RESTART_UNAVAILABLE, suggested_in_plan
from cowork.factory.records import launch_pick
from cowork.factory.session_launches import launch_scope
from cowork.factory.session_state import SessionProjection
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import FlowAgent
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.claude_hook_driver import LaunchedAgent
from tests.factory.test_auto_mode import _log, _set_mode
from tests.factory.test_claude_agent_view import CONVERSATION, START, at
from tests.factory.test_claude_dialog_asks import QUESTIONS, VERSION, hook_answer
from tests.factory.test_claude_dialog_takeover import PlanCall, _transcript_path, _write_transcript
from tests.factory.test_claude_hook_decisions import PLAN, _decision
from tests.factory.test_hosted_tab_relaunch import Agent, exited, relaunch, signed_in, spawned  # noqa: F401
from tests.factory.test_launch_go import START_HEADERS, WINDOW, Store, _client, store  # noqa: F401

SUGGESTION = "Suggested for the build: effort high, Ultracode on."
BODY = "# Plan\n\n1. Split the parser.\n2. Keep the cookie read."
#: The plan a writer's skill has it write: its last line suggests the build's effort and Ultracode.
SUGGESTING = f"{BODY}\n\n{SUGGESTION}"
#: The level the spawn reports the process runs at (``test_hosted_tab_relaunch.spawn_body``).
RUNNING_EFFORT = "xhigh"
#: Rows that differ from what the process runs at, as the card sends them with the approval.
RESTART = {"effort": "high", "ultracode": True}
HELD = {"decision": "plan_accepted", "restart": RESTART}
APPROVE = {"decision": "plan_accepted"}
KEEP = {"decision": "send_back", "note": "Split the parser change out."}
#: How long after the window's answer Claude Code writes the plan's result.
SETTLES_IN = timedelta(milliseconds=1)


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
    ("an approval with restart holds the agent", HELD, "acceptEdits", {"behavior": "deny", "message": HOLD_PLAN}),
    ("Auto's approval with restart holds the agent", {**HELD, "by_auto": True}, "acceptEdits",
     {"behavior": "deny", "message": HOLD_PLAN}),
    ("Keep planning with a note", KEEP, "acceptEdits", {"behavior": "deny", "message": KEEP["note"]}),
    ("Keep planning with no note", {"decision": "send_back"}, "default", {"behavior": "deny", "message": KEEP_PLANNING}),
]


@pytest.mark.parametrize(("body", "go_mode", "decided"), [(body, mode, decided) for _, body, mode, decided in DECIDED],
                         ids=[case for case, _, _, _ in DECIDED])
def test_the_hook_answers_each_plan_answer(body, go_mode, decided):
    assert _decision(plan_decision(tool_input=PLAN, answer=PlanAnswer.model_validate(body), go_mode=go_mode)) == decided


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

    def hook(self, received_at: datetime, kind: str, **fields: JsonValue) -> HookWait | None:
        return self.hooks.send(received_at=received_at, fields={
            "session_id": CONVERSATION, "hook_event_name": kind, "cwd": "/work/wt",
            "transcript_path": str(self.transcript), **fields,
        })

    def plan(self, received_at: datetime, text: str = SUGGESTING, **fields: JsonValue) -> HookWait | None:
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

    def next_plan_at(self) -> datetime:
        """When the agent's next plan opens: after the newest one settled, and never ahead of the real clock by
        more than a moment, so the window's answer to it is sent after it opened."""
        newest = self.calls[-1].settled
        assert newest is not None
        return max(datetime.now(UTC), newest + SETTLES_IN)


async def launched_writer(client: httpx.AsyncClient, store: Store, tmp_path: Path, *, flow_agent: FlowAgent = "build",
                          ultracode: bool = False, register: bool = True, launch_mode: LaunchMode = "own_login") -> Writer:
    """A writer that started in ``acceptEdits`` and plans in plan mode. With ``register`` off, desktop main hasn't
    registered its process yet."""
    # A work item with no kind runs Start work alone, and Build's relaunch resolves the skills of a flow that holds it.
    # The item is where a Build runs: at its Build step, in progress.
    with write_transaction(db_uri=store.db_uri) as db:
        item = db.get(FactoryWorkItemRow, store.work_item_id)
        item.work_kind, item.state, item.flow_step = "feature", "in_progress", "build"
        db.add(item)
    session_id = str(uuid4())
    pick = ev.HarnessPick(harness="claude_code", model="claude-opus-5-5", mode="manual", launch_mode=launch_mode)
    launch = append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        user_id="owner", project_id=store.project_id, session_id=session_id, harness="claude_code", source="launcher",
        work_item_id=None if flow_agent == "coordinator" else store.work_item_id, at=START,
        data=ev.SessionLaunchingData(
            name=f"{flow_agent}-1", flow_agent=flow_agent, mode="manual", model="claude-opus-5-5", effort=RUNNING_EFFORT,
            ultracode=ultracode, launch_mode=launch_mode, harness_version=VERSION, launch=launch_pick(launched=pick),
            started_by="user",
        ),
    )).row
    agent = Agent(session_id=session_id, launch_seq=launch.seq, conversation=CONVERSATION)
    if register:
        # No permission flag, so Approve plan goes on in the mode the agent started in.
        await spawned(client=client, agent=agent, seq=launch.seq, permission_pick=None)
    capability = CapabilityRecord(purpose="hooks", session_id=session_id, scope=launch_scope(db_uri=store.db_uri, launch=launch))
    writer = Writer(store=store, agent=agent, transcript=_transcript_path(tmp_path), calls=[], hooks=LaunchedAgent(
        db_uri=store.db_uri, session_id=session_id, name=f"{flow_agent}-1", flow_agent=flow_agent,
        work_item_id=launch.work_item_id, launched_at=START, launch_seq=launch.seq, capability=capability,
        permissions=ClaudePermissions(store.db_uri),
    ))
    writer.hook(at(1), "SessionStart", source="startup")
    writer.hook(at(2), "UserPromptSubmit", prompt="Plan the ticket", prompt_id="p1", permission_mode="acceptEdits")
    return writer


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


async def test_an_approval_with_other_rows_holds_the_agent_and_saves_them_for_its_next_start(store, tmp_path):
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        wait = writer.plan(at(3))
        ask_id = newest_ask(writer).ask_id
        assert picks(writer) == (RUNNING_EFFORT, False, RUNNING_EFFORT, False)
        held = await answer(client, ask_id, HELD)
        assert held.status_code == 200, held.text
        assert held.json()["restart"] is True
        assert hook_answer(wait) == {"behavior": "deny", "message": HOLD_PLAN}
        assert picks(writer) == ("high", True, "high", True)
        assert [(data["to_effort"], data["ultracode"]) for data in window_picks(writer)] == [("high", True)]
        row = newest_ask(writer)
        assert (row.state, row.decision, row.sent_at is not None, HookMatch.model_validate(row.hook_match).held) == (
            "open", "plan_accepted", True, True,
        )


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


@pytest.mark.parametrize("body", [{**KEEP, "restart": RESTART}, {"decision": "send_back", "by_auto": True}],
                         ids=["Keep planning with rows", "Keep planning marked as Auto's"])
async def test_only_an_approval_takes_rows_or_autos_mark(store, tmp_path, body):
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        wait = writer.plan(at(3))
        refused = await answer(client, newest_ask(writer).ask_id, body)
        assert refused.status_code == 422, refused.text
        row = newest_ask(writer)
        assert (row.state, row.sent_at, row.decision) == ("open", None, None)
        assert not wait.response.done()
        assert window_picks(writer) == []


@pytest.mark.parametrize(("flow_agent", "register"), [("coordinator", True), ("build", False)],
                         ids=["a coordinator whose launch is open", "a writer whose process hasn't registered"])
async def test_rows_the_agent_cant_take_refuse_the_approval_and_leave_the_plan_open(
    store, tmp_path, flow_agent, register,
):
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path, flow_agent=flow_agent, register=register)
        wait = writer.plan(at(3))
        ask_id = newest_ask(writer).ask_id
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


@pytest.mark.parametrize(("body", "decision"), [(HELD, "plan_accepted"), (KEEP, "send_back")],
                         ids=["held approval", "Keep planning"])
async def test_the_transcripts_deny_confirms_a_held_approval_as_the_approval(store, tmp_path, body, decision):
    """Both answers reach Claude Code as a deny. The ask closes on the decision the window sent: a held approval
    reads as approved, not as a deny Claude Code didn't apply."""
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        writer.plan(at(3))
        sent = await answer(client, newest_ask(writer).ask_id, body)
        assert sent.status_code == 200, sent.text
        sent_at = newest_ask(writer).sent_at
        writer.settled(sent=sent_at, by="hook_deny")
        writer.hook(sent_at + timedelta(seconds=2), "Stop", prompt_id="p1", last_assistant_message="Waiting")
        row = newest_ask(writer)
        assert (row.state, row.answered_in, row.decision, row.answered_at) == ("answered", "inbox", decision, sent_at)


async def _plan_answered(client: httpx.AsyncClient, writer: Writer, *, opened: datetime, body: dict[str, Any],
                         by: str) -> datetime:
    """One plan, answered from the Inbox, which Claude Code applies. Answers when it was sent."""
    writer.plan(opened, text=f"{BODY}\n3. Plan of {opened.isoformat()}.\n\n{SUGGESTION}")
    sent = await answer(client, newest_ask(writer).ask_id, body)
    assert sent.status_code == 200, sent.text
    sent_at = newest_ask(writer).sent_at
    writer.settled(sent=sent_at, by=by)
    return sent_at


async def test_the_start_again_after_a_held_approval_goes_on_to_code_once(store, tmp_path):
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        sent_at = await _plan_answered(client, writer, opened=at(3), body=HELD, by="hook_deny")
        writer.hook(sent_at + timedelta(seconds=2), "Stop", prompt_id="p1", last_assistant_message="Waiting")
        assert newest_ask(writer).state == "answered"
        await exited(client=client, agent=writer.agent, quitting=True)
        first = await relaunch(client=client, session_id=writer.agent.session_id, intent="restore",
                               seq=writer.agent.launch_seq)
        assert first.status_code == 200, first.text
        answered = first.json()
        # A click's approval goes on in the mode the agent started in, on the rows the approval saved.
        assert answered["held_plan_go"] == {"permission_mode": "acceptEdits", "line": PLAN_GO_LINE}
        assert (answered["effort"], answered["ultracode"], answered["resume_effort"]) == ("high", True, "high")

        # The process of that start goes on, then quits: its own start again types no second go.
        await spawned(client=client, agent=writer.agent, seq=answered["launch_seq"], pid=4243, permission_pick=None)
        await exited(client=client, agent=writer.agent, quitting=True, seq=answered["launch_seq"], pid=4243)
        second = await relaunch(client=client, session_id=writer.agent.session_id, intent="restore",
                                seq=answered["launch_seq"])
        assert second.status_code == 200, second.text
        assert "held_plan_go" not in second.json()


#: Each row is the agent's plans in order, each with the answer the Inbox sent and the verdict Claude Code applied,
#: whether Auto sent the answers, and the go the start again carries. Auto answers only an agent on MindsHub, on a
#: work item in Auto, with the plan's suggestion (``auto_mode``).
HISTORIES: list[tuple[str, list[tuple[dict[str, Any], str]], bool, dict[str, str] | None]] = [
    ("a held approval", [(HELD, "hook_deny")], False, {"permission_mode": "acceptEdits", "line": PLAN_GO_LINE}),
    ("Auto's held approval", [({**HELD, "by_auto": True}, "hook_deny")], True,
     {"permission_mode": "default", "line": PLAN_GO_LINE}),
    ("Keep planning, then a held approval", [(KEEP, "hook_deny"), (HELD, "hook_deny")], False,
     {"permission_mode": "acceptEdits", "line": PLAN_GO_LINE}),
    ("an approval as the process runs", [(APPROVE, "hook_allow")], False, None),
    ("a held approval, then Keep planning", [(HELD, "hook_deny"), (KEEP, "hook_deny")], False, None),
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
        response = await relaunch(client=client, session_id=writer.agent.session_id, intent="restore",
                                  seq=writer.agent.launch_seq)
        assert response.status_code == 200, response.text
        assert response.json().get("held_plan_go") == go


async def test_a_plan_the_agent_opens_after_its_held_approval_takes_the_go_away(store, tmp_path):
    """The agent ignored the hold and called ExitPlanMode again: the start again carries no go, since the newest
    plan, still open, was never approved."""
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        await _plan_answered(client, writer, opened=at(3), body=HELD, by="hook_deny")
        writer.plan(writer.next_plan_at(), text=BODY)
        held, newer = ask_rows(writer)
        assert (held.state, held.decision, newer.state) == ("answered", "plan_accepted", "open")
        await exited(client=client, agent=writer.agent, quitting=True)
        response = await relaunch(client=client, session_id=writer.agent.session_id, intent="restore",
                                  seq=writer.agent.launch_seq)
        assert response.status_code == 200, response.text
        assert "held_plan_go" not in response.json()


# Auto's own answer to a writer's plan, on a work item in Auto whose writer runs on Claude · MindsHub.

AUTO_HELD = {**HELD, "by_auto": True}
AUTO_RESTART = AutoAnswer(decision="plan_accepted", restart=PlanRestart(effort="high", ultracode=True))
HELD_LINE = "Approved Build's plan, for a build at high effort with Ultracode on."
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
        assert card(writer, newest_ask(writer).ask_id).auto == (AUTO_RESTART if approves else None)


async def test_auto_leaves_a_subagents_plan_to_the_person(store, tmp_path):
    async with _client() as client:
        writer = await _auto_writer(client, store, tmp_path)
        writer.plan(at(3))
        ask_id = newest_ask(writer).ask_id
        assert card(writer, ask_id).auto == AUTO_RESTART
        # The same dialog, as the hook of Build's subagent reports it.
        with write_transaction(db_uri=store.db_uri) as db:
            row = db.get(AskRow, ask_id)
            row.hook_match = {**row.hook_match, "agent": True}
            db.add(row)
        assert card(writer, ask_id).auto is None


@pytest.mark.parametrize(("first_plan", "first_answer", "applied", "second_restart"), [
    (SUGGESTING, AUTO_HELD, "hook_deny", None),
    (BODY, {**APPROVE, "by_auto": True}, "hook_allow", PlanRestart(effort="max", ultracode=False)),
], ids=["a plan after Auto's restart is approved for the process as it runs", "a plan before any restart restarts it"])
async def test_auto_restarts_an_agent_for_its_plans_suggestion_once(
    store, tmp_path, first_plan, first_answer, applied, second_restart,
):
    async with _client() as client:
        writer = await _auto_writer(client, store, tmp_path)
        writer.plan(at(3), text=first_plan)
        sent = await answer(client, newest_ask(writer).ask_id, first_answer)
        assert sent.status_code == 200, sent.text
        writer.settled(sent=newest_ask(writer).sent_at, by=applied)
        writer.plan(writer.next_plan_at(), text=ANOTHER_SUGGESTION)
        later = newest_ask(writer)
        assert later.state == "open"
        assert card(writer, later.ask_id).auto == AutoAnswer(decision="plan_accepted", restart=second_restart)


async def test_autos_approval_is_in_the_decision_log_before_the_agent_gets_it(store, tmp_path, monkeypatch):
    async with _client() as client:
        writer = await _auto_writer(client, store, tmp_path)
        wait = writer.plan(at(3))
        ask_id = newest_ask(writer).ask_id

        def takes_no_line(**_: Any) -> str:
            raise LibraryError("unsupported_file")

        with monkeypatch.context() as patched:
            patched.setattr(auto_mode, "append_auto_decision", takes_no_line)
            refused = await answer(client, ask_id, AUTO_HELD)
        assert (refused.status_code, refused.json()) == (409, {"reason": "auto_declined"})
        row = newest_ask(writer)
        assert (row.state, row.sent_at, row.decision, HookMatch.model_validate(row.hook_match).held) == (
            "open", None, None, False,
        )
        assert not wait.response.done()
        assert window_picks(writer) == []
        assert _log(store, store.work_item_id) == []

        sent = await answer(client, ask_id, AUTO_HELD)
        assert sent.status_code == 200, sent.text
        assert hook_answer(wait) == {"behavior": "deny", "message": HOLD_PLAN}
        assert _log(store, store.work_item_id) == [HELD_LINE]


async def test_autos_approval_the_agent_never_got_says_so_and_holds_nothing(store, tmp_path):
    async with _client() as client:
        writer = await _auto_writer(client, store, tmp_path)
        wait = writer.plan(at(3))
        ask_id = newest_ask(writer).ask_id
        # The hook's request ended with no answer, so the dialog is the Terminal's.
        wait.response.set_result(None)
        lost = await answer(client, ask_id, AUTO_HELD)
        assert (lost.status_code, lost.json()) == (409, {"reason": "hold_lost"})
        row = newest_ask(writer)
        assert (row.state, row.answerable_in, row.sent_at, row.decision, HookMatch.model_validate(row.hook_match).held) == (
            "open", ["tab"], None, None, False,
        )
        assert _log(store, store.work_item_id) == ["Build did not receive that answer.", HELD_LINE]


async def test_an_ask_left_to_its_tab_forgets_the_hold_of_the_answer_it_drops(store, tmp_path):
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path)
        writer.plan(at(3))
        ask_id = newest_ask(writer).ask_id
        assert (await answer(client, ask_id, HELD)).status_code == 200
        assert HookMatch.model_validate(newest_ask(writer).hook_match).held
        with write_transaction(db_uri=store.db_uri) as db:
            tab_only_in_transaction(session=db, row=db.get(AskRow, ask_id))
        row = newest_ask(writer)
        assert (row.sent_at, row.decision, HookMatch.model_validate(row.hook_match).held) == (None, None, False)
