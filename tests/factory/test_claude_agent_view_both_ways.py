"""Both ways for the agent list's rules: each case drives one tab through the
agent-list route and the hook adapter, then compares exactly what the store
holds and the tab's row.

Must hold: the rule fires. Must stay free: no rule fires where the hooks
already speak for the tab, or fires only as far as the case's own stop. The
cases' times are seconds after the launch's go, and desktop main polls every
5 seconds.
"""

from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta
from typing import Literal, NamedTuple

import httpx
import pytest
from sqlmodel import select

from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.factory import agent_view_routes
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import ask_from_row
from cowork.factory.claude_agent_view import record_sidecar_restart
from cowork.factory.claude_hook_adapter import store_hook_with_permissions
from cowork.factory.claude_permission_asks import ClaudePermissions
from cowork.factory.contract import AGENT_VIEW_PATH, HostedTabExit
from cowork.factory.event_stream import events_after
from cowork.factory.hook_inputs import HOOK_INPUT
from cowork.factory.hooks import ReceivedHook
from cowork.factory.hosted_tabs import record_exit
from cowork.factory.models import FactoryEventRow, MeasurementAskWindow
from cowork.factory.write_path import read_transaction
from cowork.server import create_app

from tests.factory import test_claude_agent_view
from tests.factory.test_claude_agent_view import (
    BEARER, CONVERSATION, PID, SESSION, START, asks, at, launch, projection,
)

#: A fresh store whose sidecar started an hour before the launches.
home = test_claude_agent_view.home
#: The conversation a /clear starts.
CLEARED = "4c1d3a52-0b8e-4f3f-9d7e-5a1f2b3c4d5e"


class Tab:
    """One hosted Claude Code tab, polled through the route and hooked through the adapter."""

    def __init__(self, *, home, client: httpx.AsyncClient) -> None:
        self.home = home
        self.client = client
        self.permissions = ClaudePermissions(home.db_uri)
        self.seq = launch(home)
        self.spawned_at = START
        #: How far the route's clock runs ahead of the wall clock, for a poll that comes after the window's allow.
        self.ahead = timedelta(0)

    async def poll(self, seconds: float, status: str | None = None, waiting_for: str | None = None, *,
                   polled_at: datetime | None = None) -> dict:
        row = {"status": status, "waiting_for": waiting_for} if status else None
        session = {
            "session_id": SESSION, "launch_seq": self.seq, "pid": PID,
            "spawned_at": self.spawned_at.isoformat(),
            "row": row,
        }
        answer = await self.client.post(AGENT_VIEW_PATH, headers=BEARER, json={
            "polled_at": (polled_at or at(seconds)).isoformat(), "sessions": [session],
        })
        assert answer.status_code == 200, answer.text
        return answer.json()

    def hook(self, seconds: float, kind: str, *, conversation: str = CONVERSATION, **fields) -> None:
        capability = CapabilityRecord(purpose="hooks", session_id=SESSION, scope=SessionScope(
            db_uri=self.home.db_uri, user_id="owner", project_id="project", work_item_id="item", harness="claude_code",
            flow_agent="build", launch_mode="own_login", launch_seq=self.seq,
        ))
        store_hook_with_permissions(ReceivedHook(capability=capability, received_at=at(seconds), payload=HOOK_INPUT.validate_python(
            {"session_id": conversation, "hook_event_name": kind, "cwd": "/test/project", **fields},
        )), permissions=self.permissions)

    def prompt(self, seconds: float, prompt_id: str) -> None:
        self.hook(seconds, "UserPromptSubmit", prompt=f"Prompt {prompt_id}", prompt_id=prompt_id)

    def stop(self, seconds: float, prompt_id: str) -> None:
        self.hook(seconds, "Stop", prompt_id=prompt_id, last_assistant_message=f"Done {prompt_id}")

    def ask(self, seconds: float, *, tool: str = "Bash", prompt_id: str = "p1") -> None:
        self.hook(seconds, "PermissionRequest", prompt_id=prompt_id, tool_name=tool,
                  tool_input={"command": "make test"} if tool == "Bash" else {"file_path": "notes.md", "content": "x"})

    def allow(self, *, index: int = 0) -> datetime:
        """The window's allow of the tab's ask, sent at the wall clock's now."""
        row = asks(self.home)[index]
        return get_ask_broker(db_uri=self.home.db_uri).answer(ask_id=row.ask_id, body={"decision": "allow_once"}).sent_at

    async def poll_after_allow(self, sent: datetime, seconds: float, status: str, waiting_for: str | None = None) -> None:
        """A poll ``seconds`` after the allow. The route counts a poll from the future as now, so its clock moves too."""
        self.ahead = timedelta(seconds=seconds)
        await self.poll(0, status, waiting_for, polled_at=sent + self.ahead)

    def relaunch(self, seconds: float) -> None:
        record_exit(db_uri=self.home.db_uri, session_id=SESSION, expected_seq=self.seq,
                    exited=HostedTabExit(quitting=True, pid=PID))
        self.seq = launch(self.home, launched_at=at(seconds))


Drive = Callable[[Tab], Awaitable[None]]


class Case(NamedTuple):
    name: str
    side: Literal["must_hold", "must_stay_free"]
    drive: Drive
    #: Each stored event of the tab after its launch, as ``fact`` reads it.
    facts: list[tuple]
    #: The row's state, watch level, watch cause, turn index and Claude session id.
    row: tuple
    #: Each ask's source, kind, state, windows and terminal reason.
    asks: list[tuple]


def fact(event: FactoryEventRow) -> tuple:
    seconds = round((event.at - START).total_seconds(), 1)
    data = event.data
    if event.kind == "turn.started":
        return event.kind, event.source, data["turn_index"], seconds
    if event.kind == "turn.ended":
        return event.kind, event.source, data["turn_index"], data["reason"], seconds
    if event.kind == "session.trust_pending":
        return event.kind, event.source, seconds
    if event.kind == "adapter.degraded":
        return event.kind, event.source, data["reason"]
    if event.kind == "ask.opened":
        return event.kind, event.source, data["kind"], data["summary"]
    return event.kind, event.source


async def trust_prompt(tab: Tab) -> None:
    for seconds in (5, 10, 15):
        await tab.poll(seconds)


async def hookless(tab: Tab) -> None:
    for seconds, status in ((5, "idle"), (10, "idle"), (15, "busy"), (20, "idle")):
        await tab.poll(seconds, status)


async def escape(tab: Tab) -> None:
    tab.hook(1, "SessionStart", source="startup")
    tab.prompt(2, "p1")
    await tab.poll(3, "busy")
    # Esc at 3.1 sends no Stop. The second idle poll ends the turn 9.9 seconds later.
    await tab.poll(8, "idle")
    await tab.poll(13, "idle")


async def ignored_allow(tab: Tab) -> None:
    tab.hook(1, "SessionStart", source="startup")
    tab.prompt(2, "p1")
    tab.ask(3)
    sent = tab.allow()
    await tab.poll_after_allow(sent, 5, "waiting", "permission prompt")


async def another_hook_holds_the_allow(tab: Tab) -> None:
    # Another PermissionRequest hook of the user's holds the prompt for about 65 s, and Claude Code 2.1.348 applies the
    # allow once it lets go. The command then runs.
    tab.hook(1, "SessionStart", source="startup")
    tab.prompt(2, "p1")
    tab.ask(3)
    sent = tab.allow()
    for seconds in (5, 10, 15, 60):
        await tab.poll_after_allow(sent, seconds, "waiting", "permission prompt")
    await tab.poll_after_allow(sent, 65, "busy")


async def wait_with_no_ask(tab: Tab) -> None:
    tab.hook(1, "SessionStart", source="startup")
    tab.prompt(2, "p1")
    await tab.poll(5, "waiting", "permission prompt")
    await tab.poll(10, "waiting", "permission prompt")


async def restart_mid_turn(tab: Tab) -> None:
    tab.hook(1, "SessionStart", source="startup")
    tab.prompt(2, "p1")
    tab.stop(3, "p1")
    # No sidecar listened from 10 to 70, when the user's next prompt sent its hook.
    record_sidecar_restart(db_uri=tab.home.db_uri, now=at(70))
    await tab.poll(72, "busy")
    await tab.poll(77, "busy")


async def late_spawn(tab: Tab) -> None:
    # The worktree's setup ran from the go to the spawn at 30.
    tab.spawned_at = at(30)
    await tab.poll(32)
    await tab.poll(37)
    tab.hook(39, "SessionStart", source="startup")
    await tab.poll(42, "busy")


async def parallel_prompt(tab: Tab) -> None:
    tab.hook(1, "SessionStart", source="startup")
    tab.prompt(2, "p1")
    tab.ask(3)
    sent = tab.allow()
    # The allowed command runs on while another tool shows its own prompt.
    tab.ask(4, tool="Write")
    await tab.poll_after_allow(sent, 6, "waiting", "permission prompt")


async def newer_prompt_allowed_first(tab: Tab) -> None:
    tab.hook(1, "SessionStart", source="startup")
    tab.prompt(2, "p1")
    # Two parallel calls ask at once. Claude Code shows the older one's dialog and keeps the newer one behind it.
    tab.ask(3)
    tab.ask(3.4, tool="Write")
    sent = tab.allow(index=1)
    await tab.poll_after_allow(sent, 6, "waiting", "permission prompt")


async def oldest_prompt_allowed_last(tab: Tab) -> None:
    tab.hook(1, "SessionStart", source="startup")
    tab.prompt(2, "p1")
    tab.ask(3)
    tab.ask(3.4, tool="Write")
    tab.allow(index=1)
    # Another hook of the user's holds the older call's prompt on screen after its allow.
    sent = tab.allow(index=0)
    await tab.poll_after_allow(sent, 5, "waiting", "permission prompt")


async def stop_beside_idle(tab: Tab) -> None:
    tab.hook(1, "SessionStart", source="startup")
    tab.prompt(2, "p1")
    tab.hook(3, "PostToolUse", prompt_id="p1", tool_name="Bash", tool_use_id="t1",
             tool_input={"command": "ls"}, tool_response={"stdout": ""})
    # The list reads idle just before the Stop lands.
    await tab.poll(23, "idle")
    tab.stop(23.3, "p1")
    await tab.poll(28, "idle")


async def escape_then_prompt(tab: Tab) -> None:
    tab.hook(1, "SessionStart", source="startup")
    tab.prompt(2, "p1")
    # Esc at 3, then the next prompt before any poll.
    tab.prompt(4, "p2")
    await tab.poll(5, "busy")
    await tab.poll(10, "busy")
    tab.stop(12, "p2")
    await tab.poll(15, "idle")
    await tab.poll(20, "idle")


async def relaunches(tab: Tab) -> None:
    tab.hook(1, "SessionStart", source="startup")
    tab.prompt(2, "p1")
    tab.stop(3, "p1")
    tab.relaunch(100)
    for seconds, status in ((105, "busy"), (110, "busy"), (115, "idle"), (120, "busy"), (125, "idle")):
        await tab.poll(seconds, status)
    tab.relaunch(200)
    tab.hook(201, "SessionStart", source="resume")
    tab.prompt(202, "p3")
    await tab.poll(205, "busy")
    tab.stop(210, "p3")
    await tab.poll(215, "idle")
    await tab.poll(220, "idle")


async def held_ask(tab: Tab) -> None:
    tab.hook(1, "SessionStart", source="startup")
    tab.prompt(2, "p1")
    tab.ask(3)
    await tab.poll(5, "waiting", "permission prompt")
    await tab.poll(10, "waiting", "permission prompt")


async def terminal_yes_on_held_ask(tab: Tab) -> None:
    # The list shows the tab waiting for as long as the hook holds the dialog, so busy means the Terminal answered.
    await held_ask(tab)
    await tab.poll(15, "busy")


async def clear_and_rename(tab: Tab) -> None:
    tab.hook(1, "SessionStart", source="startup")
    tab.prompt(2, "p1")
    tab.stop(3, "p1")
    await tab.poll(5, "idle")
    tab.hook(6, "SessionEnd", reason="clear")
    tab.hook(6.1, "SessionStart", conversation=CLEARED, source="clear")
    await tab.poll(10, "idle")
    # /rename sends no hook, and the process keeps its pid.
    await tab.poll(15, "idle")
    answer = await tab.poll(20, "idle")
    # The new conversation has no turn yet, and Stop binds to its id.
    assert answer["sessions"] == [{"session_id": SESSION, "turn_index": None, "harness_session_id": CLEARED}]


STARTED = ("session.started", "hook")
FIRST_TURN = ("turn.started", "hook", 1, 2.0)
BASH = ("ask.opened", "hook", "permission", "Bash")

CASES = [
    Case("trust prompt", "must_hold", trust_prompt,
         facts=[("session.trust_pending", "agent_view", 10.0)],
         row=("waiting_on_trust", "agent_list", None, None, None), asks=[]),
    Case("hookless tab", "must_hold", hookless,
         facts=[("adapter.degraded", "agent_view", "no_hooks"), ("turn.started", "agent_view", 1, 15.0),
                ("turn.ended", "agent_view", 1, "unknown", 20.0)],
         row=("idle", "agent_list", "no_hooks", 1, None), asks=[]),
    Case("Esc", "must_hold", escape,
         facts=[STARTED, FIRST_TURN, ("turn.ended", "agent_view", 1, "unknown", 13.0)],
         row=("idle", "full", None, 1, CONVERSATION), asks=[]),
    Case("ignored allow", "must_hold", ignored_allow,
         facts=[STARTED, FIRST_TURN, BASH, ("ask.sent", "window"), ("ask.returned", "agent_view")],
         row=("needs_you", "full", None, 1, CONVERSATION), asks=[("hook", "permission", "open", ["tab"], "still_asks")]),
    Case("another hook holds the allow", "must_hold", another_hook_holds_the_allow,
         facts=[STARTED, FIRST_TURN, BASH, ("ask.sent", "window"), ("ask.returned", "agent_view"),
                ("ask.sent", "agent_view")],
         row=("working", "full", None, 1, CONVERSATION), asks=[("hook", "permission", "open", ["inbox", "tab"], None)]),
    Case("a wait with no ask", "must_hold", wait_with_no_ask,
         facts=[STARTED, FIRST_TURN, ("ask.opened", "agent_view", "permission", "Permission")],
         row=("needs_you", "full", None, 1, CONVERSATION), asks=[("agent_view", "permission", "open", ["tab"], None)]),
    Case("restart mid-turn", "must_hold", restart_mid_turn,
         facts=[STARTED, FIRST_TURN, ("turn.ended", "hook", 1, "stop", 3.0), ("adapter.degraded", "sidecar", "sidecar_restarted"),
                ("turn.started", "agent_view", 2, 77.0)],
         row=("working", "agent_list", "sidecar_restarted", 2, CONVERSATION), asks=[]),
    Case("trusted folder, spawn 30 s after the go", "must_stay_free", late_spawn,
         facts=[STARTED],
         row=("working", "full", None, None, CONVERSATION), asks=[]),
    Case("a parallel prompt after an allow", "must_stay_free", parallel_prompt,
         facts=[STARTED, FIRST_TURN, BASH, ("ask.sent", "window"), ("ask.opened", "hook", "permission", "Write")],
         row=("needs_you", "full", None, 1, CONVERSATION),
         asks=[("hook", "permission", "open", ["inbox", "tab"], None), ("hook", "permission", "open", ["inbox", "tab"], None)]),
    Case("an allow of the newer of two prompts while the older shows", "must_stay_free", newer_prompt_allowed_first,
         facts=[STARTED, FIRST_TURN, BASH, ("ask.opened", "hook", "permission", "Write"), ("ask.sent", "window")],
         row=("needs_you", "full", None, 1, CONVERSATION),
         asks=[("hook", "permission", "open", ["inbox", "tab"], None), ("hook", "permission", "open", ["inbox", "tab"], None)]),
    Case("the oldest of two allowed prompts still shows", "must_hold", oldest_prompt_allowed_last,
         facts=[STARTED, FIRST_TURN, BASH, ("ask.opened", "hook", "permission", "Write"), ("ask.sent", "window"),
                ("ask.sent", "window"), ("ask.returned", "agent_view")],
         row=("needs_you", "full", None, 1, CONVERSATION),
         asks=[("hook", "permission", "open", ["tab"], "still_asks"), ("hook", "permission", "open", ["inbox", "tab"], None)]),
    Case("a normal Stop next to an idle poll", "must_stay_free", stop_beside_idle,
         facts=[STARTED, FIRST_TURN, ("tool.used", "hook"), ("turn.ended", "hook", 1, "stop", 23.3)],
         row=("idle", "full", None, 1, CONVERSATION), asks=[]),
    Case("Esc then a quick prompt", "must_stay_free", escape_then_prompt,
         facts=[STARTED, FIRST_TURN, ("turn.started", "hook", 2, 4.0), ("turn.ended", "agent_view", 1, "unknown", 5.0),
                ("turn.ended", "hook", 2, "stop", 12.0)],
         row=("idle", "full", None, 2, CONVERSATION), asks=[]),
    Case("a relaunch hooked, hookless, hooked", "must_stay_free", relaunches,
         facts=[STARTED, FIRST_TURN, ("turn.ended", "hook", 1, "stop", 3.0),
                ("adapter.degraded", "agent_view", "no_hooks"), ("turn.started", "agent_view", 2, 110.0),
                ("turn.ended", "agent_view", 2, "unknown", 115.0), ("turn.started", "agent_view", 3, 120.0),
                ("turn.ended", "agent_view", 3, "unknown", 125.0),
                STARTED, ("turn.started", "hook", 4, 202.0), ("turn.ended", "hook", 4, "stop", 210.0)],
         row=("idle", "full", None, 4, CONVERSATION), asks=[]),
    Case("a held Inbox ask while waiting", "must_stay_free", held_ask,
         facts=[STARTED, FIRST_TURN, BASH],
         row=("needs_you", "full", None, 1, CONVERSATION), asks=[("hook", "permission", "open", ["inbox", "tab"], None)]),
    Case("a Yes in the Terminal on a held Inbox ask", "must_hold", terminal_yes_on_held_ask,
         facts=[STARTED, FIRST_TURN, BASH, ("ask.answered", "agent_view")],
         row=("working", "full", None, 1, CONVERSATION), asks=[("hook", "permission", "answered_in_tab", ["inbox", "tab"], None)]),
    Case("/clear and /rename keep the same pid", "must_stay_free", clear_and_rename,
         facts=[STARTED, FIRST_TURN, ("turn.ended", "hook", 1, "stop", 3.0), ("conversation.ended", "hook"),
                ("conversation.started", "hook")],
         row=("idle", "full", None, None, CLEARED), asks=[]),
]


async def _run(home, monkeypatch, drive: Callable[[Tab], Awaitable[None]]) -> None:
    # Every ask a hook reports takes the window's answer, as on a verified Claude Code.
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8769") as client:
        tab = Tab(home=home, client=client)

        class RouteClock(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime.now(tz) + tab.ahead

        monkeypatch.setattr(agent_view_routes, "datetime", RouteClock)
        await drive(tab)


@pytest.mark.parametrize("case", CASES, ids=[f"{case.side}: {case.name}" for case in CASES])
async def test_both_ways(home, monkeypatch, case: Case):
    await _run(home, monkeypatch, case.drive)
    facts = [fact(event) for event in events_after(db_uri=home.db_uri, after=0)
             if event.session_id == SESSION and event.kind not in ("session.launching", "session.ended", "interrupted")]
    assert facts == case.facts
    row = projection(home)
    assert (row.state, row.watch_level, row.watch_cause, row.turn_index, row.harness_session_id) == case.row
    assert [(ask.source, ask.kind, ask.state, ask.answerable_in, ask_from_row(row=ask).terminal_reason)
            for ask in asks(home)] == case.asks


async def test_an_allow_claude_code_never_applied_counts_the_wait_again(home, monkeypatch):
    """The send ended the turn's ask window, and the Terminal's prompt that still shows reopens it."""
    await _run(home, monkeypatch, ignored_allow)
    with read_transaction(db_uri=home.db_uri) as db:
        assert db.exec(select(MeasurementAskWindow.resolved_at)).all() == [None]
