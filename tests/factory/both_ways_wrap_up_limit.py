"""The cells of the wrap-up limit's both-ways table (test_wrap_up_limit_both_ways.py), and the run that records them.

Each cell drives one Stop through the routes desktop main uses (the stop, the stop-ready poll and the receipt) and
the events a harness reports, on a clock the cell moves, and records what the agent's row then says: its state, its
line, the line's cause and its action. A stop whose text can't go is refused every 15 seconds, as desktop main's
5 second poll and the sidecar's 10 second retry wait make it. The cells are the stops that must change, whose text
never goes or opens no turn, beside the healthy stops that must read as they did: a slow restore dialog, the user's
unsent text, an ask, a usage limit, a long turn, a Codex tab's long wrap-up turn and an engine's text queued behind a turn.

Desktop main's own half, which types the text into a restored Claude Code tab, has its table in cowork's
src/main/factory/agent-stop.test.ts: a reducer run shows nothing of it.

This module runs unchanged at the base, so it imports nothing the change adds. To capture a base, export the commit
with ``git archive``, copy this file and waiting_pause.py into its tests/factory, and run it there as a test file with
WRAP_UP_LIMIT_BOTH_WAYS_CAPTURE naming the fixture's path and WRAP_UP_LIMIT_BOTH_WAYS_COMMIT the full commit.
"""

import os
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import BaseModel
from sqlmodel import Session, create_engine, select

from cowork.factory import events, stop_commands
from cowork.factory.contract import STOP_NOW_PATH, STOP_OBSERVATION_PATH, STOP_READY_PATH, WRAP_UP_TEXT
from cowork.factory.event_stream import append_event
from cowork.factory.models import FactoryEventRow, FactorySessionRow
from tests.factory.test_engine_wrap_up import code  # noqa: F401 - fixture
from tests.factory.test_stop_commands import HEADERS, agent, desktop  # noqa: F401 - desktop is a fixture
from tests.factory.waiting_pause import waiting_pause

CAPTURE_VAR = "WRAP_UP_LIMIT_BOTH_WAYS_CAPTURE"
COMMIT_VAR = "WRAP_UP_LIMIT_BOTH_WAYS_COMMIT"
#: How often a refused text is claimed again: the sidecar's 10 second retry wait, then desktop main's 5 second poll.
RETRY_SECONDS = 15


class CellOutcome(BaseModel):
    cell: str
    state: str
    line: str | None
    #: The line's cause, which only "Wrap-up not finished" carries.
    cause: str | None
    action: str | None


class CellOutcomes(BaseModel):
    commit: str
    outcomes: list[CellOutcome]


class World:
    """One sidecar with desktop main's routes, and the clock every stop, receipt and harness event of a cell takes."""

    def __init__(self, *, client, uri: str, monkeypatch) -> None:
        self.client = client
        self.uri = uri
        # Ahead of the launch events, which take the real time.
        self.at = datetime.now(UTC) + timedelta(seconds=5)
        world = self

        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return world.at

        monkeypatch.setattr(stop_commands, "datetime", Clock)

    def advance(self, seconds: float) -> None:
        self.at += timedelta(seconds=seconds)

    def agent(self, name: str, *, state: str = "working", harness: str = "claude_code") -> dict:
        return agent(self.uri, name, state=state, harness=harness)

    def stop(self, name: str, how: str = "wrap_up") -> list[dict]:
        """A Stop, or a Pause that lets the running turn end, which is the one whose text this table times."""
        if how == "wrap_up":
            batch = waiting_pause(uri=self.uri, session_id=name, at=self.at)
            return batch.model_dump(mode="json")["commands"]
        response = self.client.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": name, "how": how})
        assert response.status_code == 200, response.text
        return response.json()["commands"]

    def claim(self, name: str) -> dict | None:
        """The stop-ready poll's command for ``name``, if the poll gives one."""
        commands = self.client.post(STOP_READY_PATH, headers=HEADERS).json()["commands"]
        return next((command for command in commands if command["session_id"] == name), None)

    def receipt(self, command: dict, outcome: str, *, reason: str | None = None) -> None:
        # A command names its step since a Pause has two.
        reasons = {key: value for key, value in (("reason", reason), ("step", command.get("step"))) if value is not None}
        response = self.client.post(STOP_OBSERVATION_PATH, headers=HEADERS, json={
            "session_id": command["session_id"], "attempt_id": command["attempt_id"], "outcome": outcome,
            "at": self.at.isoformat(), **reasons,
        })
        assert response.status_code == 204, response.text

    def refuse(self, name: str, outcome: str, *, seconds: int, reason: str | None = None) -> None:
        """Desktop main types nothing from now until ``seconds`` later: a receipt at each claim the poll gives."""
        for step in range(seconds // RETRY_SECONDS + 1):
            if step:
                self.advance(RETRY_SECONDS)
            command = self.claim(name)
            if command is not None:
                self.receipt(command, outcome, reason=reason)

    def type_text(self, name: str) -> None:
        """Desktop main claims the text, takes the grant and types it."""
        command = self.claim(name)
        assert command is not None and command["how"] == "wrap_up", command
        self.receipt(command, "authorized")
        self.receipt(command, "dispatched")

    def turn(self, scope: dict, index: int, *, opened_by: str = "user", prompt: str = "work") -> None:
        append_event(db_uri=self.uri, event=events.TurnStarted(
            **scope, source=events.STREAM_SOURCES.get(scope["harness"], "hook"), harness_session_id="conversation",
            at=self.at, data=events.TurnStartedData(turn_index=index, prompt=prompt, opened_by=opened_by),
        ))

    def end(self, scope: dict, index: int) -> None:
        append_event(db_uri=self.uri, event=events.TurnEnded(
            **scope, source=events.STREAM_SOURCES.get(scope["harness"], "hook"), harness_session_id="conversation",
            at=self.at, data=events.TurnEndedData(turn_index=index, reason="stop"),
        ))

    def wrap_up_turn(self, scope: dict, index: int) -> None:
        self.turn(scope, index, opened_by="wrap_up", prompt=WRAP_UP_TEXT)
        self.advance(20)
        self.end(scope, index)

    def ask(self, scope: dict, ask_id: str) -> None:
        append_event(db_uri=self.uri, event=events.AskOpened(**scope, source="hook", at=self.at, data=events.AskOpenedData(
            ask_id=ask_id, kind="permission", summary="Write probe.txt", tool_name="Write", tool_use_id=f"tool-{ask_id}",
            answerable_in=["inbox", "tab"],
        )))

    def answer(self, scope: dict, ask_id: str) -> None:
        with Session(create_engine(self.uri)) as db:
            opened = db.exec(select(FactoryEventRow.seq).where(
                FactoryEventRow.kind == "ask.opened", FactoryEventRow.session_id == scope["session_id"],
            )).one()
        append_event(db_uri=self.uri, event=events.AskAnswered(**scope, source="hook", at=self.at, data=events.AskAnsweredData(
            ask_id=ask_id, opened_seq=opened, decision="allow", answered_in="tab",
        )))

    def limit(self, scope: dict) -> None:
        append_event(db_uri=self.uri, event=events.LimitReached(
            **scope, source="hook", at=self.at, data=events.LimitReachedData(),
        ))

    def stop_now(self, name: str) -> None:
        """Stop now, and desktop main's answer to a key it can't use: it finds no turn of the agent's to interrupt."""
        for command in self.stop(name, "now"):
            if command["session_id"] == name:
                self.receipt(command, "unconfirmed")

    def outcome(self, cell: str, name: str) -> CellOutcome:
        with Session(create_engine(self.uri)) as db:
            row = db.get(FactorySessionRow, name).projection
        return CellOutcome(cell=cell, state=row["state"], line=row["line_code"],
                           cause=(row.get("line_args") or {}).get("cause"), action=row.get("action_code"))

    def ready_text(self, name: str) -> dict:
        """A working agent whose Stop waited for its turn, which just ended: its text is ready to type."""
        scope = self.agent(name)
        self.stop(name)
        self.end(scope, 1)
        return scope


def refused_bare(world: World) -> list[CellOutcome]:
    world.ready_text("bare")
    world.refuse("bare", "unconfirmed", seconds=60)
    return [world.outcome("Claude Code tab: every typing refused for 60 s", "bare")]


def refused_no_terminal(world: World) -> list[CellOutcome]:
    world.ready_text("gone")
    world.refuse("gone", "no_row", seconds=60)
    return [world.outcome("Claude Code tab: no terminal for 60 s", "gone")]


def refused_dialog(world: World) -> list[CellOutcome]:
    world.ready_text("dialog")
    world.refuse("dialog", "dialog", seconds=60)
    return [world.outcome("Claude Code tab: a dialog stays open for 60 s", "dialog")]


def refused_then_stop_now(world: World) -> list[CellOutcome]:
    world.ready_text("out")
    world.refuse("out", "unconfirmed", seconds=60)
    world.advance(2)
    world.stop_now("out")
    return [world.outcome("Claude Code tab: every typing refused for 60 s, then Stop now", "out")]


def slow_restore_dialog(world: World) -> list[CellOutcome]:
    scope = world.ready_text("restore")
    world.refuse("restore", "dialog", seconds=30)
    world.advance(10)
    during = world.outcome("Claude Code tab: a restore dialog open for 40 s", "restore")
    world.advance(5)
    world.type_text("restore")
    world.wrap_up_turn(scope, 2)
    return [during, world.outcome("Claude Code tab: the restore dialog closed, the text typed and its turn ended", "restore")]


def draft(world: World) -> list[CellOutcome]:
    world.ready_text("draft")
    world.refuse("draft", "unconfirmed", seconds=300, reason="draft")
    held = world.outcome("Claude Code tab: the user's unsent text sits in the box for 5 min", "draft")
    world.advance(RETRY_SECONDS)
    world.refuse("draft", "unconfirmed", seconds=0)
    return [held, world.outcome("Claude Code tab: the user's text is gone, and the next typing is refused once", "draft")]


def ask(world: World) -> list[CellOutcome]:
    scope = world.ready_text("ask")
    world.ask(scope, "ask-1")
    world.refuse("ask", "dialog", seconds=300)
    return [world.outcome("Claude Code tab: a permission ask waits for 5 min", "ask")]


def usage_limit(world: World) -> list[CellOutcome]:
    scope = world.ready_text("limit")
    world.limit(scope)
    world.refuse("limit", "unconfirmed", seconds=300)
    return [world.outcome("Claude Code tab: a usage limit holds it for 5 min", "limit")]


def long_turn(world: World) -> list[CellOutcome]:
    scope = world.agent("long")
    world.stop("long")
    world.advance(240)
    assert world.claim("long") is None
    running = world.outcome("Claude Code tab: its turn still runs 4 min after Stop", "long")
    world.advance(60)
    world.end(scope, 1)
    world.type_text("long")
    world.wrap_up_turn(scope, 2)
    return [running, world.outcome("Claude Code tab: its turn ended after 5 min, the text typed and its turn ended", "long")]


def user_turn_past_the_limit(world: World) -> list[CellOutcome]:
    scope = world.ready_text("prompt")
    world.refuse("prompt", "unconfirmed", seconds=60)
    world.advance(2)
    world.turn(scope, 2)
    return [world.outcome("Claude Code tab: refused for 60 s, then the user's own prompt opens a turn", "prompt")]


def typed_no_turn_early(world: World) -> list[CellOutcome]:
    world.ready_text("early")
    world.type_text("early")
    world.advance(10)
    world.stop_now("early")
    return [world.outcome("Claude Code tab: the text went in, no turn 10 s later, then Stop now", "early")]


def typed_no_turn(world: World) -> list[CellOutcome]:
    world.ready_text("silent")
    world.type_text("silent")
    world.advance(60)
    waiting = world.outcome("Claude Code tab: the text went in and no turn opened for 60 s", "silent")
    world.stop_now("silent")
    return [waiting, world.outcome("Claude Code tab: the text went in, no turn for 60 s, then Stop now", "silent")]


def codex_long_wrap_up(world: World) -> list[CellOutcome]:
    scope = world.agent("codex", harness="codex_tab")
    world.stop("codex")
    world.end(scope, 1)
    world.type_text("codex")
    # Codex's hook reports the wrap-up's prompt as the user's.
    world.turn(scope, 2, prompt=WRAP_UP_TEXT)
    world.advance(120)
    running = world.outcome("Codex tab: its wrap-up turn runs for 2 min", "codex")
    keyed = bool(world.stop("codex", "now"))
    assert keyed, "Stop now on a running wrap-up turn gives desktop main its key"
    return [running, world.outcome("Codex tab: Stop now 2 min into its wrap-up turn, before the key's receipt", "codex")]


def engine_behind_a_turn(world: World) -> list[CellOutcome]:
    scope = world.agent("engine", harness="codex_engine")
    world.stop("engine")
    world.advance(300)
    queued = world.outcome("Engine: its text queued behind a turn that runs 5 min", "engine")
    world.end(scope, 1)
    world.advance(1)
    world.stop("engine", "now")
    return [queued, world.outcome("Engine: Stop now 1 s after that turn ended, before the key's receipt", "engine")]


def lost_claim(world: World) -> list[CellOutcome]:
    scope = world.ready_text("lost")
    assert world.claim("lost") is not None
    # The command never reached desktop main, so no receipt comes and the claim expires after a minute.
    world.advance(61)
    assert world.claim("lost") is None
    expired = world.outcome("Claude Code tab: one claim lost, at the poll after it expired", "lost")
    world.advance(RETRY_SECONDS)
    world.type_text("lost")
    typed = world.outcome("Claude Code tab: one claim lost, the next one typed", "lost")
    world.wrap_up_turn(scope, 2)
    return [expired, typed, world.outcome("Claude Code tab: one claim lost, typed and its turn ended", "lost")]


def idle_stop(world: World) -> list[CellOutcome]:
    world.agent("idle", state="idle")
    world.stop("idle")
    return [world.outcome("Claude Code tab: Stop on an idle agent", "idle")]


CELLS: tuple[Callable[[World], list[CellOutcome]], ...] = (
    refused_bare, refused_no_terminal, refused_dialog, refused_then_stop_now, slow_restore_dialog, draft, ask,
    usage_limit, long_turn, user_turn_past_the_limit, typed_no_turn_early, typed_no_turn, codex_long_wrap_up,
    engine_behind_a_turn, lost_claim, idle_stop,
)


@pytest.fixture
def world(desktop, factory_home, monkeypatch, code) -> World:  # noqa: F811 - the imported fixtures
    return World(client=desktop, uri=factory_home.db_uri, monkeypatch=monkeypatch)


def run_cells(world: World) -> list[CellOutcome]:
    return [outcome for cell in CELLS for outcome in cell(world)]


def test_capture(world):
    """Write the outcomes to WRAP_UP_LIMIT_BOTH_WAYS_CAPTURE; a no-op without it."""
    path = os.environ.get(CAPTURE_VAR)
    if not path:
        return
    outcomes = CellOutcomes(commit=os.environ[COMMIT_VAR], outcomes=run_cells(world))
    Path(path).write_text(outcomes.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
