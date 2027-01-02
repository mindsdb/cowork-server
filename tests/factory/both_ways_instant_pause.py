"""The cells of the Pause's both-ways table (test_instant_pause_both_ways.py), and the run that records them.

Each cell clicks one Pause through the route desktop main uses, then plays desktop main and the agent on a clock the cell
moves: desktop main polls every 5 seconds and sends the key or types the text it is handed, a key ends the turn at once,
the task's own turn would end by itself after ``TASK_SECONDS``, and the note's turn takes ``NOTE_SECONDS``. The cell then
records how long the agent worked on after the click, how many keys it got, each line its row showed, and the last one.

The cells that must change are the pauses in the middle of a turn. Beside them stand the ones that must read as they
did: a Pause that holds on an ask, a limit or the user's own text or prompt, an idle agent, a work item's close, and Stop.

This module runs unchanged at the base, so it imports nothing the change adds. To capture a base, export the commit with
``git archive``, copy this file, both_ways_wrap_up_limit.py and waiting_pause.py into its tests/factory, and run it there
as a test file with INSTANT_PAUSE_BOTH_WAYS_CAPTURE naming the fixture's path and INSTANT_PAUSE_BOTH_WAYS_COMMIT the full
commit.
"""

import os
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import BaseModel
from sqlmodel import Session, create_engine

from cowork.factory import events
from cowork.factory.contract import STOP_NOW_PATH, WRAP_UP_TEXT
from cowork.factory.event_stream import append_event
from cowork.factory.models import FactorySessionRow
from tests.factory.both_ways_wrap_up_limit import World
from tests.factory.test_engine_wrap_up import code  # noqa: F401 - fixture
from tests.factory.test_stop_commands import HEADERS, desktop  # noqa: F401 - fixture

CAPTURE_VAR = "INSTANT_PAUSE_BOTH_WAYS_CAPTURE"
COMMIT_VAR = "INSTANT_PAUSE_BOTH_WAYS_COMMIT"
#: When the task's turn would end by itself, how long the note's turn takes, and desktop main's poll.
TASK_SECONDS = 240
NOTE_SECONDS = 15
POLL_SECONDS = 5
HARNESSES = {"claude_code": "Claude Code tab", "codex_tab": "Codex tab", "codex_engine": "Code mode", "anton": "Anton"}
STREAMS = ("codex_engine", "anton")


class PauseOutcome(BaseModel):
    cell: str
    #: How long the agent worked on its task after the click, in seconds.
    worked_on: int
    keys: int
    #: Each state and line the row showed, in order, with a repeat left out.
    shown: list[str]


class PauseOutcomes(BaseModel):
    commit: str
    outcomes: list[PauseOutcome]


class Play:
    """One agent, its desktop main and its harness, from the click on."""

    def __init__(self, world: World, name: str, harness: str, *, state: str = "working") -> None:
        self.world, self.name, self.harness = world, name, harness
        self.scope = world.agent(name, state=state, harness=harness)
        self.turn_index = 1
        #: What the running turn is for, when it began, and how long it takes: the task, the note, or the user's prompt.
        self.turn: str | None = "task" if state == "working" else None
        self.ends_at = world.at + timedelta(seconds=TASK_SECONDS)
        self.worked_on = 0
        self.keys = 0
        self.shown: list[str] = []
        #: Whether a key ends the turn, and whether desktop main hears that it did.
        self.key_works = True
        self.key_heard = True
        self.note_seconds = NOTE_SECONDS
        self.source = events.STREAM_SOURCES.get(harness, "hook")

    def row(self) -> dict:
        with Session(create_engine(self.world.uri)) as db:
            return db.get(FactorySessionRow, self.name).projection

    def look(self) -> None:
        row = self.row()
        cause = (row.get("line_args") or {}).get("cause")
        text = f"{row['state']}: {row['line_code']}" + (f" ({cause})" if cause else "")
        if not self.shown or self.shown[-1] != text:
            self.shown.append(text)

    def event(self, kind: type, data, **fields) -> None:
        append_event(db_uri=self.world.uri, event=kind(**{
            **self.scope, "source": self.source, "harness_session_id": "conversation", "at": self.world.at, "data": data, **fields}))

    def starts(self, purpose: str, *, opened_by: str = "user", seconds: int = TASK_SECONDS) -> None:
        self.turn_index += 1
        self.turn, self.ends_at = purpose, self.world.at + timedelta(seconds=seconds)
        self.world.turn(self.scope, self.turn_index, opened_by=opened_by,
                        prompt=WRAP_UP_TEXT if purpose == "note" else "work")
        self.look()

    def ends(self, reason: str = "stop", *, background: int = 0) -> None:
        if self.turn == "note":
            append_event(db_uri=self.world.uri, event=events.ResumeCardWritten(
                **self.scope, at=self.world.at, data=events.ResumeCardWrittenData(page_id="page-1", version=1)))
        self.turn = None
        self.event(events.TurnEnded, events.TurnEndedData(
            turn_index=self.turn_index, reason=reason, background_tasks=events.BackgroundTasks(count=background)))
        self.look()

    def click(self, how: str = "wrap_up", *, lost: bool = False) -> None:
        response = self.world.client.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": self.name, "how": how})
        assert response.status_code == 200, response.text
        self.look()
        for command in [] if lost else response.json()["commands"]:
            self.obey(command)

    def obey(self, command: dict) -> None:
        """Desktop main's part of one command: a Stop's or a Pause's key, or the note's text."""
        key = command["how"] == "now" or command.get("step") == "interrupt"
        if key:
            self.keys += 1
        self.world.receipt(command, "authorized")
        # A receipt at the key's own time reads as the key's, sent again.
        self.world.at += timedelta(milliseconds=100)
        if not key:
            self.world.receipt(command, "dispatched")
            self.starts("note", opened_by="wrap_up", seconds=self.note_seconds)
            return
        self.world.receipt(command, "awaiting_confirmation" if self.harness in STREAMS else "dispatched")
        if self.turn and self.key_works and not self.key_heard:
            # The turn is over, and the hook that says so never ran.
            self.turn = None
        elif self.turn and self.key_works:
            self.ends("interrupt")
            if command["how"] == "now" and self.harness == "claude_code":
                # The agent list reads idle, which ends a Stop's watch.
                self.world.client.post("/api/v1/factory/agents/stop-observation", headers=HEADERS, json={
                    "session_id": self.name, "attempt_id": command["attempt_id"], "outcome": "stopped", "at": self.world.at.isoformat()})
                self.look()

    def note_due(self) -> bool:
        """Whether the sidecar gives a stream's agent the note's text now, which opens its turn with no typing."""
        attempt = self.row()["stop_attempt"]
        return (self.harness in STREAMS and self.turn is None and attempt is not None and attempt["how"] == "wrap_up"
                and attempt.get("step", "note") == "note" and attempt["phase"] in {"ready", "claimed", "authorized", "dispatched"})

    def run(self, seconds: int) -> None:
        for _ in range(0, seconds, POLL_SECONDS):
            self.world.advance(POLL_SECONDS)
            if self.turn == "task":
                self.worked_on += POLL_SECONDS
            if self.turn and self.world.at >= self.ends_at:
                self.ends()
            command = self.world.claim(self.name)
            self.look()
            if command is not None:
                self.obey(command)
            elif self.note_due():
                self.starts("note", opened_by="wrap_up", seconds=self.note_seconds)

    def outcome(self, cell: str) -> PauseOutcome:
        return PauseOutcome(cell=f"{HARNESSES[self.harness]}: {cell}", worked_on=self.worked_on, keys=self.keys, shown=self.shown)


Cell = Callable[[World], list[PauseOutcome]]


def in_a_turn(world: World) -> list[PauseOutcome]:
    out = []
    for harness in HARNESSES:
        play = Play(world, f"turn-{harness}", harness)
        play.click()
        play.run(300)
        out.append(play.outcome("Pause in the middle of a turn"))
    return out


def sign_off_open(world: World) -> list[PauseOutcome]:
    out = []
    for harness in ("claude_code", "codex_engine"):
        play = Play(world, f"signs-{harness}", harness)
        play.event(events.AskOpened, events.AskOpenedData(
            ask_id=f"sign-{harness}", kind="sign_off", summary="Start Build?", answerable_in=["inbox"]), source="mcp")
        play.click()
        play.run(300)
        out.append(play.outcome("Pause in a turn with its sign-off open"))
    return out


def turn_opens_by_itself(world: World) -> list[PauseOutcome]:
    out = []
    for opener, words in (("peer_message", "another session's message"), ("task_notification", "a background task's notice")):
        play = Play(world, f"itself-{opener}", "claude_code")
        play.click()
        if play.turn:
            play.ends()
        play.starts("task", opened_by=opener)
        play.run(300)
        out.append(play.outcome(f"{words} opens a turn before the note"))
    return out


def queued_in_code(world: World) -> list[PauseOutcome]:
    play = Play(world, "queue", "codex_engine")
    play.key_works = False
    play.click()
    # The turn completed as the cancel arrived, so Code runs the message that waited in its queue.
    play.ends()
    play.key_works = True
    play.starts("task")
    play.run(300)
    return [play.outcome("a message that waited in Code's queue runs as the turn ends")]


def background_command(world: World) -> list[PauseOutcome]:
    play = Play(world, "background", "claude_code")
    play.click()
    if play.turn:
        play.run(300)
    play.run(60)
    play.worked_on = 0
    play.starts("task", opened_by="task_notification")
    play.run(300)
    return [play.outcome("a command it left in the background finishes once it is Paused")]


def waits_outside(world: World) -> list[PauseOutcome]:
    play = Play(world, "outside", "claude_code")
    play.ends(background=1)
    play.click()
    play.run(30)
    play.starts("task", opened_by="task_notification")
    play.run(300)
    return [play.outcome("Pause while it waits for a background task, which then finishes")]


def key_ends_nothing(world: World) -> list[PauseOutcome]:
    play = Play(world, "stuck", "claude_code")
    play.key_works = False
    play.click()
    play.run(300)
    return [play.outcome("its turn outlives the key")]


def slow_to_end(world: World) -> list[PauseOutcome]:
    play = Play(world, "tool", "claude_code")
    play.key_works = False
    play.ends_at = world.at + timedelta(seconds=15)
    play.click()
    play.run(120)
    return [play.outcome("its turn ends 15 s after the click, once its tool lets go")]


def unheard_end(world: World) -> list[PauseOutcome]:
    play = Play(world, "unheard", "codex_tab")
    play.key_heard = False
    play.ends_at = world.at + timedelta(seconds=10)
    play.click()
    play.run(300)
    return [play.outcome("the hook that reports its turn's end never runs")]


def restart(world: World) -> list[PauseOutcome]:
    play = Play(world, "restart", "claude_code")
    play.click(lost=True)
    play.run(300)
    return [play.outcome("Cowork restarts as the Pause is clicked")]


def slow_note(world: World) -> list[PauseOutcome]:
    out = []
    for seconds, words in ((100, "100 s"), (180, "3 min")):
        play = Play(world, f"slow-{seconds}", "claude_code")
        play.ends_at = world.at + timedelta(seconds=10)
        play.note_seconds = seconds
        play.click()
        play.run(300)
        out.append(play.outcome(f"its note takes {words}"))
    return out


def the_users_prompt(world: World) -> list[PauseOutcome]:
    out = []
    for harness in ("claude_code", "codex_tab", "codex_engine"):
        play = Play(world, f"prompt-{harness}", harness)
        play.ends_at = world.at + timedelta(seconds=10)
        play.click()
        if play.turn:
            play.ends("interrupt")
        play.starts("prompt", seconds=60)
        play.run(120)
        out.append(play.outcome("the user sends a prompt of their own before the note"))
    return out


def permission_open(world: World) -> list[PauseOutcome]:
    out = []
    for harness in ("claude_code", "codex_tab"):
        play = Play(world, f"ask-{harness}", harness)
        world.ask(play.scope, f"ask-{harness}")
        play.click()
        play.run(120)
        out.append(play.outcome("a permission ask stays open"))
    return out


def usage_limit(world: World) -> list[PauseOutcome]:
    play = Play(world, "limit", "claude_code")
    world.limit(play.scope)
    play.click()
    play.run(120)
    return [play.outcome("a usage limit holds its turn")]


def unsent_text(world: World) -> list[PauseOutcome]:
    play = Play(world, "draft", "claude_code")
    play.ends_at = world.at
    play.click()
    if play.turn:
        play.ends()
    for _ in range(4):
        world.advance(15)
        command = world.claim("draft")
        if command is not None:
            world.receipt(command, "unconfirmed", reason="draft")
        play.look()
    return [play.outcome("the user's unsent text sits in the box")]


def idle(world: World) -> list[PauseOutcome]:
    play = Play(world, "idle", "claude_code", state="idle")
    play.click()
    play.run(30)
    return [play.outcome("Pause on an idle agent")]


def close_waits(world: World) -> list[PauseOutcome]:
    play = Play(world, "close", "claude_code")
    play.ends_at = world.at + timedelta(seconds=60)
    for command in world.stop("close"):
        play.obey(command)
    play.look()
    play.run(120)
    return [play.outcome("its work item closes, which waits for the turn's end")]


def message_after(world: World) -> list[PauseOutcome]:
    play = Play(world, "message", "claude_code")
    play.ends_at = world.at + timedelta(seconds=5)
    play.click()
    play.run(60)
    play.starts("prompt", opened_by="peer_message", seconds=10)
    play.run(30)
    return [play.outcome("another session's message reaches the Paused agent")]


def stop(world: World) -> list[PauseOutcome]:
    out = []
    for harness in HARNESSES:
        play = Play(world, f"stop-{harness}", harness)
        play.click("now")
        play.run(30)
        out.append(play.outcome("Stop in the middle of a turn"))
    return out


CELLS: tuple[Cell, ...] = (
    in_a_turn, sign_off_open, turn_opens_by_itself, queued_in_code, background_command, waits_outside, key_ends_nothing,
    slow_to_end, unheard_end, restart, slow_note, the_users_prompt, permission_open, usage_limit, unsent_text, idle, close_waits, message_after, stop,
)


@pytest.fixture
def world(desktop, factory_home, monkeypatch, code) -> World:  # noqa: F811 - the imported fixtures
    return World(client=desktop, uri=factory_home.db_uri, monkeypatch=monkeypatch)


def run_cells(world: World) -> list[PauseOutcome]:
    return [outcome for cell in CELLS for outcome in cell(world)]


def test_capture(world):
    """Write the outcomes to INSTANT_PAUSE_BOTH_WAYS_CAPTURE; a no-op without it."""
    path = os.environ.get(CAPTURE_VAR)
    if not path:
        return
    outcomes = PauseOutcomes(commit=os.environ[COMMIT_VAR], outcomes=run_cells(world))
    Path(path).write_text(outcomes.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
