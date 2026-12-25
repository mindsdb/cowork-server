"""The release gate both ways: what a new tray send to the page's writer did before the send queue, beside what
the head does with it, with Send now off and on.

The base column comes from ``FIXTURE``: a generator imported ``cowork.factory.tray`` at that commit and ran its
own ``writer_answer`` on each row and its ``send_notes`` on a new tray send, end to end through a store. The head
column runs this checkout's ``writer_answer`` (``launch_writer_answer`` for an event row, which also reads the
writer's launch and tab) and ``queue_outcome``.

A row is one writer's Agents row. The grid crosses every Agents state with the base's watch levels, a blocking
ask, watch cause, the screen's read and the terminal. The ``telemetry`` level came after the base, so its rows have
no base column, and each answers as the same row at ``none``. Event rows come from real events through the store's reducers: a trust
or approval prompt, a permission ask from the hooks or from the agent list, a sidecar restart, and exits. A cell is
a row with Send now off or on. Every cell whose outcome changed names its reason in ``EXPLAINED``, every reason
there still names a changed cell, and no cell the base held for a dialog types at the head, with or without Send
now. RELEASE_GATE_TABLE=<file> writes every cell for the pull request's table.
"""

import json
import os
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from itertools import product
from pathlib import Path
from typing import Literal, NamedTuple, get_args

import pytest
from pydantic import BaseModel, ConfigDict

from cowork.factory import claude_agent_view, events, tray
from cowork.factory.claude_agent_view import observe_agent_view, record_sidecar_restart
from cowork.factory.contract import AgentViewPoll, AgentViewRow, AgentViewSession, HostedTabExit, SessionState
from cowork.factory.event_stream import append_event
from cowork.factory.hosted_tabs import record_exit
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactoryHostedTab, FactorySessionRow
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.session_state import BlockingAsk, SessionProjection, WatchCause, WatchLevel
from cowork.factory.tray_contracts import TrayScreenRead, TrayScreenTurn
from cowork.factory.write_path import write_transaction
from tests.factory.tray_setup import OWNER, PROJECT, WRITER, WRITER_NAME, hook, hook_capability, launch, spawn

FIXTURE = Path(__file__).parent / "fixtures" / "release_gate_base_b4dc839d8.json"


class BaseOutcome(BaseModel):
    """What the base's ``send_notes`` did with a new tray send: typed it, returned it to the tray, or refused it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The writer's answer the send acted on; None for a refused send.
    writer_answer: tray.WriterAnswer | None
    outcome: Literal["type", "return", "refused"]
    reason: str | None
    writer_state: Literal["idle", "working"] | None
    refusal: str | None


class GateRow(BaseModel):
    """One writer's row, and what a new tray send to it did at the base."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    kind: Literal["grid", "events"]
    #: The event row's events, a key of ``SCENARIOS``; None for a grid row.
    scenario: str | None
    state: SessionState
    watch_level: WatchLevel
    blocking_asks: int
    watch_cause: WatchCause | None
    screen: TrayScreenTurn | None
    terminal_running: bool
    launch_active: bool
    #: The base's ``writer_answer`` of the row alone. A closed launch overrules it with ``tab_gone``.
    row_answer: tray.WriterAnswer
    base: BaseOutcome


class BaseRun(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    commit: str
    generated_by: str
    rows: list[GateRow]


BASE = BaseRun.model_validate_json(FIXTURE.read_text(encoding="utf-8"))
#: The launch's time for every event row, a day back, so the agent list's polls fall seconds after it.
START = datetime.now(UTC).replace(microsecond=0) - timedelta(days=1)
NOW = START + timedelta(days=1)
PID = 4242
DIALOG_STATES = frozenset({"waiting_on_trust", "waiting_on_setup", "waiting_on_approval", "needs_you"})
#: The Agents states that came after the base. ``waiting_on_setup``, Claude Code's first-run setup before its
#: folder-trust prompt, has no base column, so the grid leaves it out and
#: ``test_a_setup_row_answers_as_the_same_row_on_the_trust_prompt`` covers it.
HEAD_ONLY_STATES: tuple[SessionState, ...] = ("waiting_on_setup",)
#: The watch levels at the base's commit. ``telemetry``, a hosted Codex tab's level when only its telemetry reaches
#: Cowork, came after it, so the grid crosses these and ``test_a_telemetry_row_answers_as_the_same_row_at_none``
#: covers the new one.
BASE_LEVELS: tuple[WatchLevel, ...] = ("full", "agent_list", "none")
CELLS: list[dict[str, object]] = []


class Change(NamedTuple):
    """A changed cell's kind of row (``row_class``), its outcome at the base and at the head, and its Send now."""

    row: str
    base: str
    head: str
    send_now: bool


class Cell(NamedTuple):
    row: GateRow
    send_now: bool
    head: str

    @property
    def base(self) -> str:
        outcome = self.row.base
        if outcome.outcome == "type":
            return f"type ({outcome.writer_state})"
        if outcome.outcome == "return":
            return f"return ({outcome.reason})"
        return f"refused ({outcome.refusal})"

    @property
    def change(self) -> Change:
        return Change(row=row_class(self.row), base=self.base, head=self.head, send_now=self.send_now)


def row_class(row: GateRow) -> str:
    """The kind of row a change's reason speaks for, read from the row's inputs alone: an event row's events, or
    a grid row's state and ask."""
    if row.scenario is not None:
        return row.scenario
    if row.state in DIALOG_STATES:
        return "dialog state"
    if row.blocking_asks:
        return "open ask"
    if row.state in ("interrupted", "failed"):
        return "exit Resume can continue"
    if row.state == "stopped":
        return "user's Stop"
    if row.state == "done":
        return "ended"
    return "other"


GRID_CLASSES = frozenset({"dialog state", "open ask", "exit Resume can continue", "user's Stop", "ended", "other"})


def head_outcome(*, answer: tray.WriterAnswer, send_now: bool) -> str:
    """What the head does with a send the writer's ``answer`` meets: type it, hold it in desktop main's queue
    with a reason, or return it with its terminal gone."""
    found = tray.queue_outcome(answer=answer, send_now=send_now)
    if found.delivered == "to_type":
        return f"type ({found.writer_state})"
    if found.delivered == "queued":
        return f"queue ({found.reason})"
    return f"return ({answer})"


DIALOG_QUEUED = (
    "The base returned a send for an open dialog to the tray. The head keeps it in desktop main's queue as "
    "needs_you until the dialog closes, and Send now never types into a dialog."
)
DIALOG_BELOW_FULL = (
    "Below full watch the base read only the watch level, so a dialog the agent list found, or one the hooks found "
    "before a sidecar restart, returned the send as no_input_state. The head reads a dialog state or an open ask "
    "before the watch level, so the send waits as needs_you and Send now stays off."
)
ASK_ANY_STATE = (
    "An open ask holds the send at the head whatever the row's state and watch level, so it waits as needs_you. "
    "The base read an ask only on a Working row at full watch, and returned this one as no_input_state."
)
IDLE_WITH_ASK = (
    "The base typed into an Idle row with an open ask, since it read asks only on a Working row. The head holds "
    "the send as needs_you until the ask closes."
)
ASK_BEFORE_RESUME = (
    "An open ask holds the send at the head, so it waits as needs_you. The base answered the row's state first, "
    "a Stopped, Interrupted or Failed row as a wait for Resume, and returned the send as stopped."
)
ASK_BEFORE_ENDED = (
    "An open ask outranks the ended row at the head, so the send waits as needs_you. The base answered the ended "
    "row with its terminal gone first and returned the send as tab_gone. The reducer clears a row's asks when it "
    "ends, so only a row the grid builds directly reaches this cell."
)
RESUME_QUEUED = (
    "An Interrupted or Failed row, an exit Resume can continue, returned the send at the base. The head keeps it "
    "queued as stopped until the Resume, Send now or not."
)
RESUME_BELOW_FULL = (
    "Below full watch the base returned an Interrupted or Failed row's send as no_input_state. The head reads the "
    "wait for Resume before the watch level, so the send waits queued as stopped, Send now or not."
)
STOP_WAITS_FOR_RESUME = (
    "The user stopped the writer. The send stays queued until a confirmed resume starts its next turn. "
    "Send now and an idle-looking screen both keep that hold, including after a sidecar restart."
)
UNKNOWN_QUEUED = (
    "The writer's row can't vouch that it takes input. The base returned the send to the tray, and the head keeps "
    "it queued as no_input_state: a later check types it once the row reads idle or working."
)
UNKNOWN_SEND_NOW = (
    "With Send now the head types a no_input_state send as a working writer's: the user asked for it, and desktop "
    "main's own read of the tab's screen still gates the keys. The base had no Send now and returned the send."
)
RESUMABLE_EXIT = (
    "The writer's process exited on its own with Resume offered, so its tab closed and its launch ended. The base "
    "answered the ended launch tab_gone and returned the send. The head reads the Failed row of a non-quitting "
    "exit that End agent didn't end, and keeps the send queued as stopped until the Resume. End agent, or an exit "
    "with code 0, still returns it."
)
QUIT_IN_A_TURN = (
    "Cowork quit while the writer was in a turn, so its row reads Interrupted and its launch stays open for the "
    "restore. The base returned the send as stopped, and the head keeps it queued as stopped for the Resume."
)


def _either_way(row: str, base: str, head: str, reason: str) -> dict[Change, str]:
    """The same change, and its reason, with Send now off and on."""
    return {Change(row=row, base=base, head=head, send_now=send_now): reason for send_now in (False, True)}


def _unknown(row: str) -> dict[Change, str]:
    """A row that can't vouch for its input: queued without Send now, typed as working with it."""
    return {
        Change(row=row, base="return (no_input_state)", head="queue (no_input_state)", send_now=False): UNKNOWN_QUEUED,
        Change(row=row, base="return (no_input_state)", head="type (working)", send_now=True): UNKNOWN_SEND_NOW,
    }


#: Every change between the base and the head, by kind of row, and why.
EXPLAINED: dict[Change, str] = {
    **_either_way("dialog state", "return (needs_you)", "queue (needs_you)", DIALOG_QUEUED),
    **_either_way("dialog state", "return (no_input_state)", "queue (needs_you)", DIALOG_BELOW_FULL),
    **_either_way("open ask", "return (needs_you)", "queue (needs_you)", DIALOG_QUEUED),
    **_either_way("open ask", "return (no_input_state)", "queue (needs_you)", ASK_ANY_STATE),
    **_either_way("open ask", "type (idle)", "queue (needs_you)", IDLE_WITH_ASK),
    **_either_way("open ask", "return (stopped)", "queue (needs_you)", ASK_BEFORE_RESUME),
    **_either_way("open ask", "return (tab_gone)", "queue (needs_you)", ASK_BEFORE_ENDED),
    **_either_way("exit Resume can continue", "return (stopped)", "queue (stopped)", RESUME_QUEUED),
    **_either_way("exit Resume can continue", "return (no_input_state)", "queue (stopped)", RESUME_BELOW_FULL),
    **_either_way("user's Stop", "return (stopped)", "queue (stopped)", STOP_WAITS_FOR_RESUME),
    **_either_way("user's Stop", "return (no_input_state)", "queue (stopped)", STOP_WAITS_FOR_RESUME),
    **_unknown("ended"),
    **_unknown("other"),
    **_either_way("trust_prompt", "return (no_input_state)", "queue (needs_you)", DIALOG_BELOW_FULL),
    **_either_way("approval_prompt", "return (no_input_state)", "queue (needs_you)", DIALOG_BELOW_FULL),
    **_either_way("agent_list_wait", "return (no_input_state)", "queue (needs_you)", DIALOG_BELOW_FULL),
    **_either_way("permission_hook", "return (needs_you)", "queue (needs_you)", DIALOG_QUEUED),
    **_either_way("permission_hook_restart", "return (no_input_state)", "queue (needs_you)", DIALOG_BELOW_FULL),
    **_unknown("working_hook_restart"),
    **_unknown("idle_hook_restart"),
    **_either_way("exit_code_1", "return (tab_gone)", "queue (stopped)", RESUMABLE_EXIT),
    **_either_way("exit_no_code", "return (tab_gone)", "queue (stopped)", RESUMABLE_EXIT),
    **_either_way("quit_in_a_turn", "return (stopped)", "queue (stopped)", QUIT_IN_A_TURN),
}


def _held_for_a_dialog(row: GateRow) -> bool:
    """The base returned the send for a dialog: as needs_you, or from a dialog state or a row with an open ask."""
    return row.base.outcome == "return" and (
        row.base.reason == "needs_you" or row.state in DIALOG_STATES or row.blocking_asks > 0
    )


def _check(*, cells: list[Cell], classes: frozenset[str]) -> None:
    """Every changed cell is explained, every explanation for ``classes`` names a changed cell, and no cell the
    base held for a dialog types: a lost catch without Send now, and a dialog typed into with it."""
    changed = [cell for cell in cells if cell.head != cell.base]
    assert [(cell.row.id, cell.change) for cell in changed if cell.change not in EXPLAINED] == []
    seen = {cell.change for cell in changed}
    assert [change for change in EXPLAINED if change.row in classes and change not in seen] == []
    assert [cell.row.id for cell in cells if _held_for_a_dialog(cell.row) and cell.head.startswith("type")] == []
    CELLS.extend({
        "id": cell.row.id, "send_now": cell.send_now, "row": cell.change.row, "base": cell.base, "head": cell.head,
        "reason": EXPLAINED.get(cell.change) if cell.head != cell.base else None,
    } for cell in cells)


@pytest.fixture(scope="module", autouse=True)
def _write_table():
    yield
    if path := os.environ.get("RELEASE_GATE_TABLE"):
        with open(path, "w", encoding="utf-8") as table:
            json.dump(CELLS, table, indent=1)


def _grid_id(*, state: str, level: str, asks: int, cause: str | None, screen: str | None, terminal: bool) -> str:
    return (f"grid|{state}|{level}|asks={asks}|cause={cause or '-'}|screen={screen or '-'}|"
            f"terminal={'running' if terminal else 'gone'}")


def _grid_projection(row: GateRow) -> SessionProjection:
    projection = SessionProjection.model_validate({
        "session_id": WRITER, "project_id": PROJECT, "work_item_id": "wi_12", "name": WRITER_NAME,
        "harness": "claude_code", "flow_agent": "build", "pick": {"harness": "claude_code", "mode": "manual"},
        "state": row.state, "state_since": "2026-12-05T12:00:00Z", "last_signal_at": "2026-12-05T12:00:00Z",
        "launched_at": "2026-12-05T12:00:00Z", "watch_level": row.watch_level, "watch_cause": row.watch_cause,
        "line_code": "idle",
    })
    asks = {1: BlockingAsk(ask_id="ask-1", from_agent_list=False)} if row.blocking_asks else {}
    return projection.model_copy(update={"blocking_asks": asks})


def test_the_base_ran_the_whole_grid_and_every_event_row():
    assert BASE.commit.startswith(FIXTURE.stem.rsplit("_", 1)[-1])
    # A level this list doesn't name needs its own check, as ``telemetry`` has.
    assert set(get_args(WatchLevel)) - set(BASE_LEVELS) == {"telemetry"}
    # A state the base never had needs its own check, as ``waiting_on_setup`` has.
    base_states = tuple(state for state in get_args(SessionState) if state not in HEAD_ONLY_STATES)
    assert set(get_args(SessionState)) - {row.state for row in BASE.rows} == set(HEAD_ONLY_STATES)
    grid = {
        _grid_id(state=state, level=level, asks=asks, cause=cause, screen=screen, terminal=terminal)
        for state, level, asks, cause, screen, terminal in product(
            base_states, BASE_LEVELS, (0, 1), (None, "sidecar_restarted"), (None, "idle"), (True, False),
        )
    }
    ids = [row.id for row in BASE.rows]
    assert len(ids) == len(set(ids))
    assert {row.id for row in BASE.rows if row.kind == "grid"} == grid
    assert {(row.scenario, row.screen) for row in BASE.rows if row.kind == "events"} == set(
        product(SCENARIOS, (None, "idle")),
    )
    # The grid row says what its id says, and the base's send acted on the row's own answer.
    for row in BASE.rows:
        if row.kind == "grid":
            assert row.id == _grid_id(state=row.state, level=row.watch_level, asks=row.blocking_asks,
                                      cause=row.watch_cause, screen=row.screen, terminal=row.terminal_running)
            assert row.base.writer_answer == row.row_answer


def test_every_changed_grid_cell_has_its_reason_and_no_dialog_types():
    cells = []
    for row in (row for row in BASE.rows if row.kind == "grid"):
        answer = tray.writer_answer(
            projection=_grid_projection(row), terminal_running=row.terminal_running, screen=row.screen, now=NOW,
        )
        cells += [Cell(row=row, send_now=send_now, head=head_outcome(answer=answer, send_now=send_now))
                  for send_now in (False, True)]
    _check(cells=cells, classes=GRID_CLASSES)


def test_a_telemetry_row_answers_as_the_same_row_at_none():
    """The gate reads every level below full watch alike, so each ``telemetry`` row answers a send as the same row
    at ``none``, whose changes the grid's reasons explain. A dialog or an open ask still never types."""
    rows = [row for row in BASE.rows if row.kind == "grid" and row.watch_level == "none"]
    assert rows
    for row in rows:
        telemetry = row.model_copy(update={"watch_level": "telemetry"})
        answers = [
            tray.writer_answer(projection=_grid_projection(each), terminal_running=each.terminal_running,
                               screen=each.screen, now=NOW)
            for each in (row, telemetry)
        ]
        assert answers[1] == answers[0], row.id
        for send_now in (False, True):
            head = head_outcome(answer=answers[1], send_now=send_now)
            dialog = row.state in DIALOG_STATES or row.blocking_asks > 0
            assert not (dialog and head.startswith("type")), (row.id, send_now)


def test_a_setup_row_answers_as_the_same_row_on_the_trust_prompt():
    """Claude Code's first-run setup ends in its folder-trust prompt, so each ``waiting_on_setup`` row answers a
    send as the same ``waiting_on_trust`` row, whose changes the grid's reasons explain, and never types."""
    rows = [row for row in BASE.rows if row.kind == "grid" and row.state == "waiting_on_trust"]
    assert rows
    for row in rows:
        setup = row.model_copy(update={"state": "waiting_on_setup"})
        answers = [
            tray.writer_answer(projection=_grid_projection(each), terminal_running=each.terminal_running,
                               screen=each.screen, now=NOW)
            for each in (row, setup)
        ]
        assert answers[1] == answers[0], row.id
        for send_now in (False, True):
            assert not head_outcome(answer=answers[1], send_now=send_now).startswith("type"), (row.id, send_now)


def _hooks(db_uri: str, seq: int, *kinds: str) -> None:
    capability = hook_capability(db_uri=db_uri, seq=seq)
    fields: dict[str, dict[str, object]] = {
        "SessionStart": {"source": "startup"},
        "UserPromptSubmit": {"prompt": "Run the tests.", "prompt_id": "p-1"},
        "PermissionRequest": {"prompt_id": "p-1", "tool_name": "Bash", "tool_input": {"command": "make test"}},
    }
    for kind in kinds:
        hook(capability=capability, kind=kind, **fields.get(kind, {}))


def _trust(db_uri: str, prompt: str) -> None:
    append_event(db_uri=db_uri, event=events.SessionTrustPending(
        user_id=OWNER, project_id=PROJECT, work_item_id="wi_12", session_id=WRITER, harness="claude_code",
        source="agent_view", data=events.SessionTrustPendingData(prompt=prompt),
    ))


def _poll(db_uri: str, seq: int, seconds: float, status: str, waiting_for: str | None = None) -> None:
    when = START + timedelta(seconds=seconds)
    observe_agent_view(db_uri=db_uri, now=when, poll=AgentViewPoll(polled_at=when, sessions=[AgentViewSession(
        session_id=WRITER, launch_seq=seq, pid=PID, spawned_at=START,
        row=AgentViewRow(status=status, waiting_for=waiting_for),
    )]))


def _restart(db_uri: str) -> None:
    record_sidecar_restart(db_uri=db_uri, now=datetime.now(UTC))


def _exit(db_uri: str, *, quitting: bool, exit_code: int | None) -> None:
    record_exit(db_uri=db_uri, session_id=WRITER, exited=HostedTabExit(quitting=quitting, pid=PID, exit_code=exit_code))


def _end_agent(db_uri: str) -> None:
    append_event(db_uri=db_uri, event=events.SessionEnded(
        user_id=OWNER, project_id=PROJECT, session_id=WRITER, work_item_id="wi_12", harness="claude_code",
        source="launcher", data=events.ReasonData(reason=events.END_AGENT_REASON),
    ))


#: Each event row's events after the writer's launch and spawn, as the base's generator ran them.
SCENARIOS: dict[str, Callable[[str, int], object]] = {
    "trust_prompt": lambda db, seq: _trust(db, "workspace_trust"),
    "approval_prompt": lambda db, seq: _trust(db, "server_managed_settings"),
    "agent_list_wait": lambda db, seq: (_poll(db, seq, 10, "idle"), _poll(db, seq, 15, "waiting", "permission prompt")),
    "permission_hook": lambda db, seq: _hooks(db, seq, "SessionStart", "UserPromptSubmit", "PermissionRequest"),
    "permission_hook_restart": lambda db, seq: (
        _hooks(db, seq, "SessionStart", "UserPromptSubmit", "PermissionRequest"), _restart(db),
    ),
    "working_hook": lambda db, seq: _hooks(db, seq, "SessionStart", "UserPromptSubmit"),
    "working_hook_restart": lambda db, seq: (_hooks(db, seq, "SessionStart", "UserPromptSubmit"), _restart(db)),
    "idle_hook_restart": lambda db, seq: (_hooks(db, seq, "SessionStart", "UserPromptSubmit", "Stop"), _restart(db)),
    "exit_code_1": lambda db, seq: (_hooks(db, seq, "SessionStart"), _exit(db, quitting=False, exit_code=1)),
    "exit_no_code": lambda db, seq: (_hooks(db, seq, "SessionStart"), _exit(db, quitting=False, exit_code=None)),
    "exit_code_1_then_end_agent": lambda db, seq: (
        _hooks(db, seq, "SessionStart"), _exit(db, quitting=False, exit_code=1), _end_agent(db),
    ),
    "exit_code_0": lambda db, seq: (_hooks(db, seq, "SessionStart"), _exit(db, quitting=False, exit_code=0)),
    "quit_in_a_turn": lambda db, seq: (
        _hooks(db, seq, "SessionStart", "UserPromptSubmit"), _exit(db, quitting=True, exit_code=None),
    ),
}


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_every_changed_event_cell_has_its_reason_and_no_dialog_types(*, factory_home, monkeypatch, scenario):
    """The same events leave the row they left at the base; the head's answer then reads the store as a send's
    does, its launch and tab included."""
    monkeypatch.setattr(claude_agent_view, "_trackers", {})
    run_factory_migrations(db_uri=factory_home.db_uri)
    # The sidecar started well before the launch, as the base's generator had it.
    record_sidecar_restart(db_uri=factory_home.db_uri, now=START - timedelta(hours=1))
    seq = launch(db_uri=factory_home.db_uri, at=START)
    spawn(db_uri=factory_home.db_uri, expected_seq=seq)
    SCENARIOS[scenario](factory_home.db_uri, seq)
    cells = []
    for screen in (None, "idle"):
        row, = (row for row in BASE.rows if (row.scenario, row.screen) == (scenario, screen))
        with write_transaction(db_uri=factory_home.db_uri) as session:
            projection = SessionProjection.model_validate(session.get(FactorySessionRow, WRITER).projection)
            found = last_launch_state_in_transaction(session=session, session_id=WRITER)
            assert found is not None
            newest, active = found
            tab = session.get(FactoryHostedTab, WRITER)
            assert (
                projection.state, projection.watch_level, projection.watch_cause, len(projection.blocking_asks),
                bool(active), tab.pid is not None and tab.closed_at is None,
            ) == (
                row.state, row.watch_level, row.watch_cause, row.blocking_asks, row.launch_active,
                row.terminal_running,
            )
            answer = tray.launch_writer_answer(
                session=session, launch=newest, active=active,
                screen=TrayScreenRead(session_id=WRITER, turn=screen) if screen is not None else None,
            )
        cells += [Cell(row=row, send_now=send_now, head=head_outcome(answer=answer, send_now=send_now))
                  for send_now in (False, True)]
    _check(cells=cells, classes=frozenset({scenario}))


def test_every_reason_names_a_kind_of_row_the_table_has():
    assert {change.row for change in EXPLAINED} <= GRID_CLASSES | set(SCENARIOS)
