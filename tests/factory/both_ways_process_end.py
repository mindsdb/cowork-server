"""The cells of the both-ways table for a stopped coordinator's process (test_process_end_both_ways.py), and the run
that records them.

Each cell drives one Stop through the routes desktop main uses and the events a harness reports, and records what the
window reads right after the stop took effect, whether the sidecar hands the agent's process to desktop main to end,
and what the window reads once desktop main answered. The cells that must change are a Claude Code coordinator's
stops, also before its process is reported. The cells that must stay are every other agent's stops, and a coordinator
that isn't stopped yet, is already back or whose process quit with the app.

Desktop main's own half, which keeps a process for the user's unsent text or a running turn, has its table in cowork's
src/main/factory/stopped-process-both-ways.test.ts.

This module runs unchanged at the base, so it imports nothing the change adds. To capture a base, export the commit
with ``git archive``, copy this file into its tests/factory, and run it there as a test file with
PROCESS_END_BOTH_WAYS_CAPTURE naming the fixture's path and PROCESS_END_BOTH_WAYS_COMMIT the full commit.
"""

import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import BaseModel

from cowork.factory import events
from cowork.factory.contract import (
    STOP_ALL_NOW_PATH, STOP_NOW_PATH, STOP_OBSERVATION_PATH, STOP_READY_PATH, WRAP_UP_TEXT, HostedTabExit, HostedTabSpawned,
)
from cowork.factory.event_stream import append_event
from cowork.factory.hosted_tabs import record_exit, record_spawned
from cowork.factory.snapshot import read_factory_state
from tests.factory.test_stop_commands import HEADERS, desktop  # noqa: F401 - desktop is a fixture

CAPTURE_VAR = "PROCESS_END_BOTH_WAYS_CAPTURE"
COMMIT_VAR = "PROCESS_END_BOTH_WAYS_COMMIT"


class Shown(BaseModel):
    """What the window reads of the agent."""

    state: str
    line: str | None
    action: str | None


class CellOutcome(BaseModel):
    cell: str
    stopped: Shown
    #: The sidecar hands the agent's process to desktop main to end.
    process_ends: bool
    settled: Shown


class CellOutcomes(BaseModel):
    commit: str
    outcomes: list[CellOutcome]


class World:
    """One sidecar with desktop main's routes."""

    def __init__(self, *, client, uri: str) -> None:
        self.client = client
        self.uri = uri

    def launch(self, name: str, *, flow_agent: str = "coordinator", harness: str = "claude_code") -> dict:
        scope = dict(user_id="owner", project_id="project", session_id=name, harness=harness)
        append_event(db_uri=self.uri, event=events.SessionLaunching(
            **scope, source="launcher", data=events.SessionLaunchingData(
                name=name, mode="manual", flow_agent=flow_agent,
                launch_mode="own_login" if harness == "claude_code" else None,
            ),
        ))
        return scope

    def agent(self, name: str, *, flow_agent: str = "coordinator", harness: str = "claude_code", process: bool = True) -> dict:
        """An agent in its first turn, its process running in the desktop app, reported unless ``process`` is false."""
        scope = self.launch(name, flow_agent=flow_agent, harness=harness)
        if process:
            record_spawned(db_uri=self.uri, session_id=name, spawned=HostedTabSpawned(
                harness_session_id=str(uuid4()), pid=4242, cwd="/work", worktree=None, extra_dirs=[], resume_effort=None,
                permission_pick=None, cowork_tools="flags",
            ))
        self.turn(scope, 1)
        return scope

    def turn(self, scope: dict, index: int, *, opened_by: str = "user", prompt: str = "work") -> None:
        append_event(db_uri=self.uri, event=events.TurnStarted(
            **scope, source=events.STREAM_SOURCES.get(scope["harness"], "hook"), harness_session_id="conversation",
            data=events.TurnStartedData(turn_index=index, prompt=prompt, opened_by=opened_by),
        ))

    def end(self, scope: dict, index: int, *, background: int = 0) -> None:
        append_event(db_uri=self.uri, event=events.TurnEnded(
            **scope, source=events.STREAM_SOURCES.get(scope["harness"], "hook"), harness_session_id="conversation",
            data=events.TurnEndedData(turn_index=index, reason="stop",
                                      background_tasks=events.BackgroundTasks(count=background) if background else None),
        ))

    def post(self, path: str, body: dict) -> dict:
        response = self.client.post(path, headers=HEADERS, json=body)
        assert response.status_code == 200, response.text
        return response.json()

    def stop(self, name: str, how: str) -> list[dict]:
        return self.post(STOP_NOW_PATH, {"session_id": name, "how": how})["commands"]

    def receipt(self, listed: dict, outcome: str) -> None:
        response = self.client.post(STOP_OBSERVATION_PATH, headers=HEADERS, json={
            "session_id": listed["session_id"], "attempt_id": listed["attempt_id"], "outcome": outcome,
            "at": datetime.now(UTC).isoformat(),
        })
        assert response.status_code == 204, response.text

    def shown(self, name: str) -> Shown:
        row, = [row for row in read_factory_state(db_uri=self.uri).sessions if row.session_id == name]
        return Shown(state=row.state, line=row.line_code, action=row.action_code)

    def outcome(self, cell: str, name: str) -> CellOutcome:
        stopped = self.shown(name)
        listed = [each for each in self.post(STOP_READY_PATH, {}).get("stopped_coordinators", []) if each["session_id"] == name]
        for each in listed:
            self.receipt(each, "process_settled")
        return CellOutcome(cell=cell, stopped=stopped, process_ends=bool(listed), settled=self.shown(name))


def idle_stop(world: World) -> CellOutcome:
    world.end(world.agent("idle-stop"), 1)
    world.stop("idle-stop", "now")
    return world.outcome("Coordinator: Stop while idle", "idle-stop")


def idle_pause_all(world: World) -> CellOutcome:
    world.end(world.agent("idle-pause"), 1)
    world.post(STOP_ALL_NOW_PATH, {"how": "wrap_up"})
    return world.outcome("Coordinator: Pause all while idle", "idle-pause")


def waits_outside(world: World) -> CellOutcome:
    world.end(world.agent("outside"), 1, background=1)
    world.stop("outside", "now")
    return world.outcome("Coordinator: Stop while background work runs", "outside")


def pause_mid_turn(world: World) -> CellOutcome:
    scope = world.agent("pause")
    world.stop("pause", "wrap_up")
    world.end(scope, 1)
    command, = world.post(STOP_READY_PATH, {})["commands"]
    world.receipt(command, "authorized")
    world.receipt(command, "dispatched")
    world.turn(scope, 2, opened_by="wrap_up", prompt=WRAP_UP_TEXT)
    append_event(db_uri=world.uri, event=events.ResumeCardWritten(
        **scope, data=events.ResumeCardWrittenData(page_id="page-1", version=1),
    ))
    world.end(scope, 2)
    return world.outcome("Coordinator: Pause in a turn, its note written", "pause")


def _stop_in_a_turn(world: World, name: str) -> None:
    command, = [each for each in world.stop(name, "now") if each["session_id"] == name]
    for outcome in ("authorized", "dispatched", "stopped"):
        world.receipt(command, outcome)


def stop_mid_turn(world: World) -> CellOutcome:
    world.agent("stop")
    _stop_in_a_turn(world, "stop")
    return world.outcome("Coordinator: Stop in a turn", "stop")


def pause_waits_for_the_turn(world: World) -> CellOutcome:
    world.agent("waits")
    world.stop("waits", "wrap_up")
    return world.outcome("Coordinator: Pause while its turn still runs", "waits")


def no_stop(world: World) -> CellOutcome:
    world.end(world.agent("rests"), 1)
    return world.outcome("Coordinator: idle, with no Stop", "rests")


def prompted_again(world: World) -> CellOutcome:
    scope = world.agent("prompted")
    world.end(scope, 1)
    world.stop("prompted", "now")
    world.turn(scope, 2)
    return world.outcome("Coordinator: Stop while idle, then the user's own prompt", "prompted")


def before_the_receipt(world: World) -> CellOutcome:
    world.end(world.agent("early", process=False), 1)
    world.stop("early", "now")
    return world.outcome("Coordinator: Stop before its process is reported", "early")


def process_quit(world: World) -> CellOutcome:
    world.end(world.agent("quit"), 1)
    record_exit(db_uri=world.uri, session_id="quit", exited=HostedTabExit(quitting=True, exit_code=0, pid=4242))
    world.stop("quit", "now")
    return world.outcome("Coordinator: Stop after its process quit with the app", "quit")


def codex_coordinator(world: World) -> CellOutcome:
    world.end(world.agent("codex", harness="codex_tab"), 1)
    world.stop("codex", "now")
    return world.outcome("Codex coordinator: Stop while idle", "codex")


def build_idle(world: World) -> CellOutcome:
    world.end(world.agent("build", flow_agent="build"), 1)
    world.stop("build", "now")
    return world.outcome("Build agent: Stop while idle", "build")


def build_mid_turn(world: World) -> CellOutcome:
    world.agent("build-turn", flow_agent="build")
    _stop_in_a_turn(world, "build-turn")
    return world.outcome("Build agent: Stop in a turn", "build-turn")


def review_waits_outside(world: World) -> CellOutcome:
    world.end(world.agent("review", flow_agent="review"), 1, background=1)
    world.stop("review", "now")
    return world.outcome("Review agent: Stop while background work runs", "review")


CELLS: tuple[Callable[[World], CellOutcome], ...] = (
    idle_stop, idle_pause_all, waits_outside, pause_mid_turn, stop_mid_turn, pause_waits_for_the_turn, no_stop,
    prompted_again, before_the_receipt, process_quit, codex_coordinator, build_idle, build_mid_turn, review_waits_outside,
)


@pytest.fixture
def world(desktop, factory_home) -> World:  # noqa: F811 - the imported fixture
    return World(client=desktop, uri=factory_home.db_uri)


def run_cells(world: World) -> list[CellOutcome]:
    return [cell(world) for cell in CELLS]


def test_capture(world):
    """Write the outcomes to PROCESS_END_BOTH_WAYS_CAPTURE; a no-op without it."""
    path = os.environ.get(CAPTURE_VAR)
    if not path:
        return
    outcomes = CellOutcomes(commit=os.environ[COMMIT_VAR], outcomes=run_cells(world))
    Path(path).write_text(outcomes.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
