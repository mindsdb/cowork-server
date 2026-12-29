"""The agents of test_mail_loops_both_ways.py: how many times one agent's messages wake an idle one, by what opened the
sender's turns and what the user did meanwhile. Each cell drives the real hooks, sends and waits, and uses only what
bc441ebbb, the base, has too, so the base column runs the same cells."""

import asyncio
import hashlib
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Literal, NamedTuple
from uuid import uuid4

from pydantic import BaseModel, JsonValue

from cowork.capability_tokens import CapabilityRecord
from cowork.factory import events, prompt_origins
from cowork.factory.event_stream import append_event
from cowork.factory.models import FactoryClaudeHookState, FactoryPromptSubmission
from cowork.factory.send_record_contracts import SIGN_OFF_LINE
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_claude_hook_run_boundaries import send as send_hook
from tests.factory.test_mail import Agent, Mailroom
from tests.factory.test_mail_wake import _arm, _envelope, _finish, _row, _tab

Want = Literal["stops", "wakes"]
SENDER, PARTNER = "start-12", "start-13"
#: How Claude Code 2.1.355 starts each prompt it writes by itself (fixtures/claude_2_1_355).
TASK_DONE = "<task-notification>\n<task-id>b1</task-id>\n<status>completed</status>\n</task-notification>"
PEER = '<cross-session-message from="uds:/tmp/cc-socks/1.sock" from-name="probe">\nhi\n</cross-session-message>'
WAKEUP = "Check the build and tell the other agent."


class Room:
    """Idle Claude Code agents in one project, and the user who may act on them."""

    def __init__(self, mail: Mailroom) -> None:
        self.mail = mail
        self.conversations: dict[str, str] = {}
        self.waits: dict[str, asyncio.Task] = {}

    def agent(self, name: str) -> Agent:
        """The agent ``name``, launched and idle after a turn the user opened."""
        if name not in self.mail.agents:
            self.mail.start(name)
        agent = self.mail.agents[name]
        if name not in self.conversations:
            self.conversations[name] = str(uuid4())
            _tab(agent=agent, mode="default", available=False)
            self.hook(name, "SessionStart", source="startup")
        return agent

    def hook(self, name: str, kind: str, **fields: JsonValue) -> None:
        agent = self.mail.agents[name]
        capability = CapabilityRecord(purpose="hooks", session_id=agent.session_id, scope=agent.scope)
        send_hook(capability, kind, conversation=self.conversations[name], **fields)

    def prompt(self, name: str, text: str, *, typed: bool = False) -> None:
        """A prompt's hook at ``name``, after the window's receipt of the user's Enter when ``typed``."""
        agent = self.agent(name)
        if typed:
            with write_transaction(db_uri=agent.scope.db_uri) as db:
                index = db.get(FactoryClaudeHookState, agent.session_id).turn_index
                digest = hashlib.sha256(text.encode()).hexdigest()
                db.merge(FactoryPromptSubmission(
                    launch_seq=agent.scope.launch_seq, id="next", kind="terminal", at=datetime.now(UTC), spans=[],
                    native_turn=f"{self.conversations[name]}:{index + 1}", prompt=prompt_origins._digest(sha256=digest),
                ))
        self.hook(name, "UserPromptSubmit", prompt=text, prompt_id=str(uuid4()))

    def stop(self, name: str, *, crons: tuple[tuple[str, bool], ...] = ()) -> None:
        self.hook(name, "Stop", last_assistant_message="done", session_crons=[
            {"id": str(number), "schedule": "* * * * *", "recurring": recurring, "prompt": text}
            for number, (text, recurring) in enumerate(crons)
        ])

    def answers(self, name: str, *, answered_in: Literal["inbox", "tab", "auto"], line: bool = False) -> None:
        agent = self.agent(name)
        append_event(db_uri=agent.scope.db_uri, event=events.AskAnswered(
            **_envelope(agent), source="sidecar", data=events.AskAnsweredData(
                ask_id=str(uuid4()), decision="sign_off", answered_in=answered_in, continue_line=line,
            ),
        ))

    async def exchange(self, sender: str = SENDER, recipient: str = PARTNER, *, finish: bool = True) -> bool:
        """One message to an idle agent, and whether it woke. The turn it opened ends at once unless ``finish`` is off."""
        agent = self.agent(recipient)
        self.agent(sender)
        waiting = self.waits.get(recipient) or await _arm(room=self.mail, agent=agent)
        self.mail.clock.advance(3)
        error, sent = await self.mail.send(sender, recipient, f"message {uuid4()}")
        assert not error, sent
        async with asyncio.timeout(10):
            while self.mail.row(sent["id"]).announced_at is None:
                # A wake on its way reads ``no_wait`` until the agent's helper confirms it.
                if _row(agent=agent)["mail_holds"].get(sent["id"]) == "loop_stopped":
                    self.waits[recipient] = waiting
                    return False
                await asyncio.sleep(0.002)
        assert (await waiting)["exit_code"] == 2
        self.waits.pop(recipient, None)
        if finish:
            _finish(agent=agent, index=_row(agent=agent)["turn_index"])
        return True

    async def close(self) -> None:
        for waiting in self.waits.values():
            waiting.cancel()
        await asyncio.gather(*self.waits.values(), return_exceptions=True)

    def badge(self, name: str = PARTNER) -> str | None:
        return _row(agent=self.agent(name))["mail_badge"]

    def openers(self, name: str = SENDER) -> list[str]:
        with read_transaction(db_uri=self.agent(name).scope.db_uri) as db:
            return [event.data["opened_by"] for event in events_of(db=db, session_id=self.agent(name).session_id)]


def events_of(*, db, session_id: str):
    from sqlmodel import select

    from cowork.factory.models import FactoryEventRow

    return db.exec(select(FactoryEventRow).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "turn.started",
    ).order_by(FactoryEventRow.seq)).all()


Run = Callable[[Room], Awaitable[list[bool]]]


class Cell(NamedTuple):
    #: ``stops``: a loop that must be held after three wakes. ``wakes``: mail whose last message must still wake.
    want: Want
    run: Run


class CellOutcome(BaseModel):
    cell: str
    #: How many of the cell's messages woke their recipient, of how many.
    woke: int
    sent: int
    outcome: Want


class CellOutcomes(BaseModel):
    commit: str
    outcomes: list[CellOutcome]


async def _long_turn(room: Room, *, times: int = 8) -> list[bool]:
    room.prompt(SENDER, "Ask the other agent for a number until you have enough")
    return [await room.exchange() for _ in range(times)]


def _woken_by(text: str, *, crons: tuple[tuple[str, bool], ...] = ()) -> Run:
    """Eight turns of the sender, each opened by ``text`` with one message in it."""
    async def run(room: Room) -> list[bool]:
        room.prompt(SENDER, "Start it and tell the other agent each time")
        room.stop(SENDER, crons=crons)
        woke = []
        for _ in range(8):
            room.prompt(SENDER, text)
            woke.append(await room.exchange())
            room.stop(SENDER, crons=crons)
        return woke
    return run


async def _auto_signs_off(room: Room) -> list[bool]:
    woke = await _long_turn(room, times=3)
    for _ in range(3):
        room.stop(SENDER)
        room.answers(SENDER, answered_in="auto", line=True)
        room.prompt(SENDER, SIGN_OFF_LINE)
        woke.append(await room.exchange())
    return woke


async def _auto_answers(room: Room) -> list[bool]:
    woke = await _long_turn(room, times=3)
    for name in (SENDER, PARTNER):
        room.answers(name, answered_in="auto")
        woke.append(await room.exchange())
    return woke


async def _answer_each_other(room: Room) -> list[bool]:
    room.prompt(SENDER, "Settle it with the other agent")
    woke, names = [], (SENDER, PARTNER)
    for number in range(8):
        sender, recipient = names[number % 2], names[(number + 1) % 2]
        woke.append(await room.exchange(sender, recipient, finish=False))
        agent = room.agent(sender)
        _finish(agent=agent, index=_row(agent=agent)["turn_index"])
    return woke


async def _loop_with_task_turns(room: Room) -> list[bool]:
    """The partner wakes the sender, whose turn ends, and a background task opens the turn that answers."""
    room.prompt(SENDER, "Settle it with the other agent")
    woke = [await room.exchange(finish=False)]
    room.stop(SENDER)
    for _ in range(4):
        await room.exchange(PARTNER, SENDER)
        partner = room.agent(PARTNER)
        _finish(agent=partner, index=_row(agent=partner)["turn_index"])
        room.prompt(SENDER, TASK_DONE)
        woke.append(await room.exchange(finish=False))
        room.stop(SENDER)
    return woke


def _after_a_stop(act: Callable[[Room], None]) -> Run:
    """A stopped loop, the user's act while the sender's turn still runs, and the next message."""
    async def run(room: Room) -> list[bool]:
        woke = await _long_turn(room, times=4)
        act(room)
        return [*woke, await room.exchange()]
    return run


async def _many_recipients(room: Room) -> list[bool]:
    room.prompt(SENDER, "Tell every agent about the freeze")
    return [await room.exchange(recipient=f"agent-{number}") for number in range(8)]


async def _replies_to_one_sender(room: Room) -> list[bool]:
    room.prompt(SENDER, "Ask every agent for its status")
    names = [f"agent-{number}" for number in range(8)]
    for name in names:
        await room.exchange(recipient=name, finish=False)
    room.stop(SENDER)
    return [await room.exchange(name, SENDER) for name in names]


async def _a_prompt_each_time(room: Room) -> list[bool]:
    woke = []
    for number in range(8):
        room.prompt(SENDER, f"Send update {number}", typed=True)
        woke.append(await room.exchange())
        room.stop(SENDER)
    return woke


def _typed_each_time(text: str, *, crons: tuple[tuple[str, bool], ...] = ()) -> Run:
    async def run(room: Room) -> list[bool]:
        woke = []
        for _ in range(5):
            room.prompt(SENDER, text, typed=True)
            woke.append(await room.exchange())
            room.stop(SENDER, crons=crons)
        return woke
    return run


CELLS: dict[str, Cell] = {
    "one long turn the user opened": Cell("stops", _long_turn),
    "a finished background task opens each turn": Cell("stops", _woken_by(TASK_DONE)),
    "a scheduled wakeup opens each turn": Cell("stops", _woken_by(WAKEUP, crons=((WAKEUP, False),))),
    "a recurring cron opens each turn": Cell("stops", _woken_by(WAKEUP, crons=((WAKEUP, True),))),
    "an autonomous loop opens each turn": Cell("stops", _woken_by(
        "# Autonomous loop check\n\nYou're being invoked on a timer", crons=(("<<autonomous-loop-dynamic>>", False),))),
    "another Claude Code session's message opens each turn": Cell("stops", _woken_by(PEER)),
    "Auto signs off and Cowork types the line on": Cell("stops", _auto_signs_off),
    "Auto answers asks of both agents": Cell("stops", _auto_answers),
    "two agents answer each other": Cell("stops", _answer_each_other),
    "background tasks answer in place of the woken turn": Cell("stops", _loop_with_task_turns),
    "three exchanges in one turn": Cell("wakes", lambda room: _long_turn(room, times=3)),
    "one turn messages eight agents": Cell("wakes", _many_recipients),
    "eight agents answer the one that asked them": Cell("wakes", _replies_to_one_sender),
    "the user prompts the sender for each message": Cell("wakes", _a_prompt_each_time),
    "after a stop, the user prompts the sender mid-turn": Cell(
        "wakes", _after_a_stop(lambda room: room.prompt(SENDER, "Go on", typed=True))),
    "after a stop, the user prompts the recipient": Cell("wakes", _after_a_stop(
        lambda room: (room.prompt(PARTNER, "Read your mail", typed=True), room.stop(PARTNER))[0])),
    "after a stop, the user answers the sender's ask in the Inbox": Cell(
        "wakes", _after_a_stop(lambda room: room.answers(SENDER, answered_in="inbox"))),
    "after a stop, the user answers the recipient's ask in the tab": Cell(
        "wakes", _after_a_stop(lambda room: room.answers(PARTNER, answered_in="tab"))),
    "after a stop, the user signs off and Cowork types the line on": Cell("wakes", _after_a_stop(
        lambda room: (room.answers(SENDER, answered_in="inbox", line=True), room.prompt(SENDER, SIGN_OFF_LINE))[0])),
    "the user pastes a background task's notice each time": Cell("wakes", _typed_each_time(TASK_DONE)),
    "the user types the text of a cron each time": Cell("wakes", _typed_each_time(WAKEUP, crons=((WAKEUP, True),))),
}


async def outcome(mail: Mailroom, cell: str) -> CellOutcome:
    room = Room(mail)
    try:
        woke = await CELLS[cell].run(room)
    finally:
        await room.close()
    return CellOutcome(cell=cell, woke=sum(woke), sent=len(woke), outcome="wakes" if woke[-1] else "stops")
