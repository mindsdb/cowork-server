"""The writer's answer to a send, read from one table that both repositories hold.

``fixtures/writer-answers.json`` names an Agents row, what desktop main's screen read of the writer's tab posted,
and the answer. cowork keeps the same bytes in ``src/main/factory/__fixtures__/writer-answers.json``, where the send
queue's tests use the table as the sidecar's rule, so a rule that changes here fails there too. The writer's terminal
runs in every row, as it does in a tab desktop main reads.
"""

from collections import Counter
from datetime import UTC, datetime, timedelta
from itertools import product
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, NonNegativeInt, TypeAdapter

from cowork.factory import tray
from cowork.factory.contract import SessionState
from cowork.factory.session_state import BlockingAsk, LineArguments, SessionProjection, WatchCause, WatchLevel
from cowork.factory.tray_contracts import TrayScreenBox, TrayScreenTurn
from tests.factory.tray_setup import WRITER, WRITER_NAME

TABLE = Path(__file__).parent / "fixtures" / "writer-answers.json"
NOW = datetime(2026, 12, 5, 13, tzinfo=UTC)
#: The reset time each ``limit`` stands for. A row with none names no reset time.
RESETS = {"open": NOW + timedelta(minutes=1), "passed": NOW - timedelta(minutes=1)}
Harness = Literal["claude_code", "codex_tab"]


class AnswerRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    harness: Harness
    state: SessionState
    idle_under_ask: bool
    #: How many asks the writer waits on.
    blocking_asks: NonNegativeInt
    watch_level: WatchLevel
    watch_cause: WatchCause | None
    limit: Literal["open", "passed"] | None
    turn: TrayScreenTurn | None
    box: TrayScreenBox | None
    answer: tray.WriterAnswer

    @property
    def agent(self) -> tuple[object, ...]:
        """The Agents row alone, without the screen read and the answer."""
        return (self.harness, self.state, self.idle_under_ask, self.blocking_asks, self.watch_level, self.watch_cause,
                self.limit)

    def projection(self) -> SessionProjection:
        return SessionProjection(
            session_id=WRITER, project_id="alpha", work_item_id=None, name=WRITER_NAME, harness=self.harness,
            flow_agent="build", pick={"harness": self.harness, "mode": "manual"}, state=self.state, state_since=NOW,
            last_signal_at=NOW, launched_at=NOW, watch_level=self.watch_level, watch_cause=self.watch_cause,
            line_code="idle", line_args=LineArguments(until=RESETS[self.limit] if self.limit is not None else None),
            idle_under_ask=self.idle_under_ask, hook_before_restart=self.watch_cause == "sidecar_restarted",
            blocking_asks={
                seq: BlockingAsk(ask_id=f"ask-{seq}", from_agent_list=False) for seq in range(self.blocking_asks)
            },
        )


ROWS = TypeAdapter(list[AnswerRow]).validate_json(TABLE.read_text(encoding="utf-8"))


def test_every_row_answers_as_the_shared_table_says():
    wrong = []
    for row in ROWS:
        answer = tray.writer_answer(
            projection=row.projection(), terminal_running=True, screen=row.turn, box=row.box, now=NOW,
        )
        if answer != row.answer:
            wrong.append((row.name, answer))
    assert wrong == []


def test_the_shared_table_covers_each_state_harness_ask_watch_cause_and_box():
    assert [name for name, count in Counter(row.name for row in ROWS).items() if count > 1] == []
    assert {(row.harness, row.state) for row in ROWS} == set(product(get_args(Harness), get_args(SessionState)))
    assert {row.watch_cause for row in ROWS} == {None, *get_args(WatchCause)}
    assert {row.watch_level for row in ROWS} == set(get_args(WatchLevel))
    assert {(row.harness, row.blocking_asks > 0, row.idle_under_ask) for row in ROWS} == {
        (harness, *ask) for harness in get_args(Harness) for ask in ((False, False), (True, False), (True, True))
    }
    assert {(row.harness, row.limit) for row in ROWS if row.state == "limit_reached"} == set(
        product(get_args(Harness), (None, "open", "passed")),
    )
    # Each state that types over a clear box also has a Claude Code row whose hooks never run, which holds mid-turn.
    types = {row.state for row in ROWS if row.box == "clear" and row.answer in ("idle", "working")}
    assert types == {row.state for row in ROWS if row.harness == "claude_code" and row.watch_cause == "no_hooks"}
    # A fake sidecar can look up every read desktop main may post for an agent the table names.
    reads = set(product((None, *get_args(TrayScreenTurn)), (None, *get_args(TrayScreenBox))))
    for agent in {row.agent for row in ROWS}:
        assert {(row.turn, row.box) for row in ROWS if row.agent == agent} == reads, agent
