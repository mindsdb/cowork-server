"""The agents of test_picks_restart_both_ways.py: whether the sidecar offers the window a restart of each running Claude
Code agent for its saved picks. It uses only what 5186632e3, the base, has too, so the base column runs the same cells."""

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Literal, NamedTuple
from uuid import uuid4

from pydantic import BaseModel

from cowork.factory.models import FactorySendRecordRow, FactorySessionRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.write_path import write_transaction
from tests.factory.test_launch_go import OWNER, Store
from tests.factory.test_session_end import open_ask
from tests.factory.test_session_picks import OPUS, SONNET, Agent, coordinator, launched, picked, restored, stop
from tests.factory.test_stop_effort import send

Want = Literal["restarts", "waits"]


class Cell(NamedTuple):
    want: Want
    build: Callable[[Store], Awaitable[Agent]]


class CellOutcome(BaseModel):
    cell: str
    outcome: Want


class CellOutcomes(BaseModel):
    commit: str
    outcomes: list[CellOutcome]


def _turn(agent: Agent, prompt: str = "go on") -> None:
    send(capability=agent.capability, kind="UserPromptSubmit", conversation=agent.conversation, prompt=prompt)


async def _idle(store: Store, *, model: str = SONNET, effort: str = "low", ultracode: bool = True) -> Agent:
    agent = launched(store)
    stop(agent, "high")
    await picked(store=store, agent=agent, model=model, effort=effort, ultracode=ultracode)
    return agent


async def _picked_mid_turn(store: Store, *, ended: bool) -> Agent:
    agent = launched(store)
    _turn(agent)
    await picked(store=store, agent=agent, model=SONNET, effort="low", ultracode=False)
    if ended:
        stop(agent, "high")
    return agent


async def _second_turn(store: Store) -> Agent:
    agent = await _idle(store)
    _turn(agent, "one more thing")
    return agent


async def _back_to_what_runs(store: Store) -> Agent:
    agent = await _idle(store)
    await picked(store=store, agent=agent, model=OPUS, effort="high", ultracode=False)
    return agent


async def _no_pick(store: Store) -> Agent:
    agent = launched(store)
    stop(agent, "high")
    return agent


async def _restarted(store: Store) -> Agent:
    _, resumed = restored(store, await _idle(store))
    return resumed


async def _asks(store: Store) -> Agent:
    agent = await _idle(store)
    open_ask(store, agent.session_id, "question")
    return agent


async def _coordinator(store: Store) -> Agent:
    return await coordinator(store)


def _row(**fields: int | str) -> Callable[[Store], Awaitable[Agent]]:
    async def build(store: Store) -> Agent:
        agent = await _idle(store)
        with write_transaction(db_uri=store.db_uri) as db:
            row = db.get(FactorySessionRow, agent.session_id)
            row.projection = {**row.projection, **fields}
        return agent
    return build


def _text(*, state: str, ago: timedelta | None = None) -> Callable[[Store], Awaitable[Agent]]:
    async def build(store: Store) -> Agent:
        agent = await _idle(store)
        now = datetime.now(UTC)
        with write_transaction(db_uri=store.db_uri) as db:
            row = db.get(FactorySessionRow, agent.session_id)
            db.add(FactorySendRecordRow(
                record_id=f"rec_{uuid4().hex}", owner_user_id=OWNER, project_id=store.project_id,
                session_id=agent.session_id, agent_name="build", harness="claude_code", box="chat_view", state=state,
                text="Go on", launch_seq=row.projection["launch_seq"], created_at=now, updated_at=now,
                written_at=None if ago is None else now - ago,
            ))
        return agent
    return build


CELLS: dict[str, Cell] = {
    "a pick of model, effort and Ultracode while idle": Cell("restarts", _idle),
    "a pick of only the model while idle": Cell("restarts", lambda store: _idle(store, effort="high", ultracode=False)),
    "a pick of only the effort while idle": Cell("restarts", lambda store: _idle(store, model=OPUS, ultracode=False)),
    "a pick of only Ultracode while idle": Cell("restarts", lambda store: _idle(store, model=OPUS, effort="high")),
    "a pick mid-turn, once the turn ended": Cell("restarts", lambda store: _picked_mid_turn(store, ended=True)),
    "a message in Cowork's own queue": Cell("restarts", _text(state="queued")),
    "a message typed an hour ago that no turn took": Cell("restarts", _text(state="written", ago=timedelta(hours=1))),
    "a pick mid-turn, while the turn runs": Cell("waits", lambda store: _picked_mid_turn(store, ended=False)),
    "a pick while idle, then a new turn": Cell("waits", _second_turn),
    "a background task still runs": Cell("waits", _row(background_tasks=1)),
    "a wakeup is scheduled": Cell("waits", _row(pending_wakeups=1)),
    "a cron repeats": Cell("waits", _row(recurring_crons=1)),
    "a question is open": Cell("waits", _asks),
    "the agent needs an answer in its Terminal": Cell("waits", _row(state="needs_you")),
    "the agent waits on something outside": Cell("waits", _row(state="waiting_outside")),
    "the agent hit a usage limit": Cell("waits", _row(state="limit_reached")),
    "a Stop is under way": Cell("waits", _row(state="stopping")),
    "the user stopped the agent": Cell("waits", _row(state="stopped")),
    "Cowork typed a message a moment ago": Cell("waits", _text(state="written", ago=timedelta(0))),
    "a pick back to what runs": Cell("waits", _back_to_what_runs),
    "no pick": Cell("waits", _no_pick),
    "already restarted on the pick": Cell("waits", _restarted),
    "a coordinator": Cell("waits", _coordinator),
}


async def outcome(store: Store, cell: str) -> CellOutcome:
    agent = await CELLS[cell].build(store)
    (row,) = [row for row in read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER).sessions
              if row.session_id == agent.session_id]
    # The base's row has no such field, and its window restarts no agent for a pick.
    due = getattr(row, "picks_restart_due", False)
    return CellOutcome(cell=cell, outcome="restarts" if due else "waits")
