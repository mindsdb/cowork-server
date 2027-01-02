"""Both ways for an agent's ``ask_user`` questions: one set of runs that asks what happens to a question when time
passes, an older ask holds it, Cowork restarts, or the user acts, recording what the user can still answer.

Each case drives the agents of ``both_ways_kept_asks.World``. Its ``ask_user`` calls go through the MCP route as the
cowork-mcp bridge sends them, with the tool timeout the agent's launch declares (``HeldWorld.rpc``). Time passes by
moving the open asks' own times back (``HeldWorld.pass_time``) and reading the Factory's state, as an open window does.

A run (``HeldRun``) records each step's outcome in order: whether a question is open and how many whole minutes it has
left, what its call returned, and which asks the Inbox holds as kept cards at the end.

The module imports only what the base commit had. It ran in an export of that commit to capture
fixtures/held_questions_both_ways_08fd3765f.json, and test_held_questions_both_ways.py runs it at the head and
compares. To capture the base again, follow both_ways_kept_asks.py's steps with this module, and name the fixture's
path in HELD_QUESTIONS_BOTH_WAYS_CAPTURE and the full commit in HELD_QUESTIONS_BOTH_WAYS_COMMIT.
"""

import asyncio
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel

import cowork
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Grant
from cowork.factory.claude_permission_asks import ClaudePermissions
from cowork.factory.credentials import MCP_PATH, MCP_TOKEN_HEADER
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.handoff_answers import answer_gate
from cowork.factory.hooks import create_hook_app
from cowork.factory.mcp_bridge import QUESTION_RECEIPTS_SUPPORTED
from cowork.factory.models import AskRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.write_path import write_transaction
from tests.factory.both_ways_kept_asks import BRIDGE, PICKED, Tab, World
from tests.factory.test_launch_go import OWNER, Store, _client, store  # noqa: F401 - store is the capture's fixture

#: What a launch at the head declares for the ``cowork`` server, which the base's sidecar ignores.
DECLARED = "86400"


class HeldRun(BaseModel):
    case: str
    steps: list[str]
    #: The case's names of the asks the Inbox holds as kept cards once the steps are done.
    cards: list[str]


class HeldRuns(BaseModel):
    commit: str
    runs: list[HeldRun]

    def case(self, name: str) -> HeldRun:
        run, = (run for run in self.runs if run.case == name)
        return run


@dataclass
class HeldWorld(World):
    #: The sessions of tabs that an older Cowork launched, which declare no tool timeout.
    undeclared: set[str] = field(default_factory=set)

    async def rpc(self, tab: Tab, body: dict, *, retry: bool = False) -> httpx.Response:
        headers = {MCP_TOKEN_HEADER: self.mcp_token(tab), QUESTION_RECEIPTS_SUPPORTED: "1",
                   "X-Cowork-MCP-Client": BRIDGE}
        if tab.scope.harness != "codex_engine" and tab.session_id not in self.undeclared:
            headers["X-Cowork-MCP-Tool-Timeout"] = DECLARED
        if retry:
            headers["X-Cowork-MCP-Retry"] = "1"
        return await self.bridge.post(MCP_PATH, headers=headers, json={"jsonrpc": "2.0", **body})

    async def agent(self, harness: str) -> Tab:
        return await self.recorded(harness=harness, flow_agent="build")

    async def pass_time(self, minutes: float) -> None:
        """``minutes`` go by with a Factory window open."""
        def move() -> None:
            with write_transaction(db_uri=self.db_uri) as db:
                for ask_id in self.names:
                    row = db.get(AskRow, ask_id)
                    if row.state == "open":
                        row.opened_at -= timedelta(minutes=minutes)
                        if row.expires_at is not None:
                            row.expires_at -= timedelta(minutes=minutes)
                        db.add(row)
            read_factory_state(db_uri=self.db_uri)

        await asyncio.to_thread(move)

    def see(self, name: str) -> None:
        row = self.row(name)
        if row.state != "open":
            self.results.append(f"{name}: {row.state}")
        elif row.expires_at is None:
            self.results.append(f"{name}: open, its time not started")
        else:
            left = round((row.expires_at - datetime.now(UTC)).total_seconds() / 60)
            self.results.append(f"{name}: open, {left} minutes left")

    async def finish(self, name: str) -> None:
        """What the call returned, in words that both commits share."""
        text = await self.call_result(name)
        said = ("answered" if text.endswith("answered") else "no answer, and it stays in the Inbox"
                if "stays in the user's Inbox" in text or "stays on your page in Cowork" in text else "no answer")
        self.results.append(f"{name}'s call: {said}")

    async def answer_and_finish(self, name: str) -> None:
        await self.answer(name, PICKED)
        await self.finish(name)

    async def cancel(self, name: str) -> None:
        tab, request_id, _ = self.calls[name]
        await self.notify(tab, "notifications/cancelled", request_id)
        await self.finish(name)


async def _expires(world: HeldWorld, harness: str) -> None:
    await world.ask_user(await world.agent(harness))
    await world.pass_time(11)
    await world.finish("question")


async def _answered_in_time(world: HeldWorld, harness: str) -> None:
    await world.ask_user(await world.agent(harness))
    await world.pass_time(6)
    world.see("question")
    await world.answer_and_finish("question")


async def _crash(world: HeldWorld, harness: str) -> None:
    await world.ask_user(await world.agent(harness))
    await world.crash()
    world.see("question")


async def _held_by_a_question(world: HeldWorld, harness: str) -> None:
    """Two of the agent's subagents each ask, and the user answers the first after half an hour."""
    tab = await world.agent(harness)
    await world.ask_user(tab, "first")
    await world.pass_time(5)
    await world.ask_user(tab)
    await world.pass_time(4)
    await world.answer_and_finish("first")
    world.see("question")
    await world.pass_time(8)
    world.see("question")
    await world.answer_and_finish("question")


async def _held_by_an_expiring_request(world: HeldWorld, harness: str) -> None:
    """A draft PR request that nobody answers holds the agent's question until it expires."""
    tab = await world.agent(harness)
    world.draft_pr(tab)
    await world.pass_time(1)
    await world.ask_user(tab)
    await world.pass_time(9.5)
    world.see("draft_pr")
    world.see("question")
    await world.pass_time(5)
    world.see("question")
    await world.answer_and_finish("question")


async def _held_for_hours_by_a_sign_off(world: HeldWorld) -> None:
    """The user comes back to the agent's sign-off after three hours, and then answers the question behind it."""
    tab = await world.launch(turns=1)
    world.prompt(tab)
    world.sign_off(tab)
    await world.ask_user(tab)
    await world.pass_time(180)
    world.see("question")
    row = world.row("sign_off")
    await asyncio.to_thread(answer_gate, db_uri=world.db_uri, owner=OWNER, ask_id=row.ask_id,
                            body={"decision": "sign_off", "opened_seq": row.opened_seq})
    world.see("question")
    if world.row("question").state == "open":
        await world.answer(name="question", body=PICKED)
    await world.finish("question")


async def _released_and_left(world: HeldWorld) -> None:
    """The user answers the ask that held a question, and then leaves the question for its ten minutes."""
    tab = await world.agent("codex_engine")
    await world.ask_user(tab, "first")
    await world.pass_time(5)
    await world.ask_user(tab)
    await world.answer_and_finish("first")
    await world.pass_time(11)
    await world.finish("question")


async def _held_for_a_day(world: HeldWorld) -> None:
    """Nobody comes back to the plan that holds the question for a whole day."""
    tab = await world.launch(turns=1)
    world.prompt(tab)
    world.sign_off(tab)
    await world.ask_user(tab)
    await world.pass_time(24 * 60 - 30)
    world.see("question")
    await world.pass_time(40)
    await asyncio.to_thread(get_ask_broker(db_uri=world.db_uri).settle_deadlines,
                            ask_ids=[world.row("question").ask_id], now=datetime.now(UTC))
    await world.finish("question")
    world.see("sign_off")


async def _three_in_line(world: HeldWorld) -> None:
    tab = await world.agent("codex_engine")
    for name in ("first", "second", "third"):
        await world.ask_user(tab, name)
    await world.pass_time(8)
    await world.answer_and_finish("first")
    world.see("second")
    world.see("third")
    await world.pass_time(8)
    await world.answer_and_finish("second") if world.row("second").state == "open" else await world.finish("second")
    world.see("third")
    await world.answer_and_finish("third") if world.row("third").state == "open" else await world.finish("third")


async def _restart_while_held(world: HeldWorld) -> None:
    """The sidecar alone restarts while a sign-off holds the question, and the tab's bridge asks again."""
    tab = await world.launch(turns=1)
    world.prompt(tab)
    world.sign_off(tab)
    await world.ask_user(tab)
    _, request_id, _ = world.calls["question"]
    await world.pass_time(9)
    await world.crash()
    await world.ask_user(tab, "retry", request_id=request_id, retry=True)
    await world.pass_time(9)
    world.see("retry")
    row = world.row("sign_off")
    await asyncio.to_thread(answer_gate, db_uri=world.db_uri, owner=OWNER, ask_id=row.ask_id,
                            body={"decision": "sign_off", "opened_seq": row.opened_seq})
    if world.row("retry").state == "open":
        await world.answer("retry", PICKED)
    await world.finish("retry")


async def _older_tab(world: HeldWorld) -> None:
    """An older Cowork launched the Codex tab, whose harness still gives up at ten minutes."""
    tab = await world.agent("codex_tab")
    world.undeclared.add(tab.session_id)
    await world.ask_user(tab, "first")
    await world.pass_time(5)
    await world.ask_user(tab)
    await world.answer_and_finish("first")
    world.see("question")
    await world.pass_time(11)
    await world.finish("question")


async def _later_asks(world: HeldWorld) -> None:
    """An ask that opens after a question, and closes again, leaves the question's running time alone."""
    tab = await world.agent("codex_engine")
    await world.ask_user(tab)
    await world.pass_time(4)
    await world.ask_user(tab, "later")
    world.see("question")
    await world.cancel("later")
    world.see("question")
    await world.answer_and_finish("question")


async def _asks_that_hold_nothing(world: HeldWorld) -> None:
    """A Library page's question and a Codex tab's own permission wait on the user, but hold no later question."""
    tab = await world.agent("codex_tab")
    world.page_question(tab)
    world.open_ask(tab, "permission", kind="permission", source="hook", summary="Run the tests?",
                   grant=Grant(type="mcp_tool", tool_name="shell"), answerable_in=["inbox", "tab"])
    await world.ask_user(tab)
    world.see("question")
    await world.answer_and_finish("question")


async def _question_after_a_kept_card(world: HeldWorld) -> None:
    """An agent's kept card holds none of its later questions."""
    tab = await world.agent("codex_tab")
    await world.ask_user(tab, "first")
    await world.pass_time(11)
    await world.finish("first")
    await world.ask_user(tab)
    world.see("question")
    await world.answer_and_finish("question")


async def _canceled_while_held(world: HeldWorld) -> None:
    """The agent gives up a question while an older one holds it."""
    tab = await world.agent("codex_engine")
    await world.ask_user(tab, "first")
    await world.ask_user(tab)
    await world.cancel("question")
    await world.answer_and_finish("first")


async def _end_agent_while_held(world: HeldWorld) -> None:
    """The user ends the agent while a sign-off holds its question."""
    tab = await world.launch(turns=1)
    world.prompt(tab)
    world.sign_off(tab)
    await world.ask_user(tab)
    await world.end_agent(tab)
    world.see("question")


async def _engine_requests(world: HeldWorld) -> None:
    """A Codex engine agent's draft PR and Linear requests expire, and Cowork crashes with new ones open."""
    tab = await world.agent("codex_engine")
    world.draft_pr(tab)
    world.linear(tab)
    await world.pass_time(11)
    world.draft_pr(tab, "draft_pr_again")
    world.linear(tab, "linear_again")
    await world.crash()
    for name in ("draft_pr", "linear", "draft_pr_again", "linear_again"):
        world.see(name)


def _on(run: Callable[[HeldWorld, str], Awaitable[None]], harness: str) -> Callable[[HeldWorld], Awaitable[None]]:
    async def case(world: HeldWorld) -> None:
        await run(world, harness)

    return case


HARNESSES = ("claude_code", "codex_tab", "codex_engine")
CASES: dict[str, Callable[[HeldWorld], Awaitable[None]]] = {
    **{f"expires_{harness}": _on(_expires, harness) for harness in HARNESSES},
    **{f"answered_in_time_{harness}": _on(_answered_in_time, harness) for harness in HARNESSES},
    "crash_codex_engine": _on(_crash, "codex_engine"),
    **{f"held_by_a_question_{harness}": _on(_held_by_a_question, harness) for harness in HARNESSES},
    **{f"held_by_an_expiring_request_{harness}": _on(_held_by_an_expiring_request, harness)
       for harness in ("codex_tab", "codex_engine")},
    "held_for_hours_by_a_sign_off": _held_for_hours_by_a_sign_off,
    "released_and_left": _released_and_left,
    "held_for_a_day": _held_for_a_day,
    "three_in_line": _three_in_line,
    "restart_while_held": _restart_while_held,
    "older_tab": _older_tab,
    "later_asks": _later_asks,
    "asks_that_hold_nothing": _asks_that_hold_nothing,
    "question_after_a_kept_card": _question_after_a_kept_card,
    "canceled_while_held": _canceled_while_held,
    "end_agent_while_held": _end_agent_while_held,
    "engine_requests": _engine_requests,
}


async def run_case(store: Store, name: str, monkeypatch: pytest.MonkeyPatch) -> HeldRun:  # noqa: F811
    """Run case ``name`` in a Cowork of its own, and record what it left."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    hook_app = httpx.ASGITransport(app=create_hook_app(db_uri=store.db_uri))
    async with _client() as desk, httpx.AsyncClient(transport=hook_app, base_url="http://cowork") as bridge:
        world = HeldWorld(store=store, desk=desk, bridge=bridge, permissions=ClaudePermissions(store.db_uri),
                          monkeypatch=monkeypatch)
        await CASES[name](world)
        assert not world.calls, f"{name} left calls in flight: {list(world.calls)}"
        kept = [world.names[row.kept_from] for row in world.rows(kind="kept_ask", state="open")]
        get_ask_broker(db_uri=world.db_uri).release_closed(ask_ids=[row.ask_id for row in world.rows()])
        return HeldRun(case=name, steps=world.results, cards=kept)


CAPTURE_PATH_VAR = "HELD_QUESTIONS_BOTH_WAYS_CAPTURE"
CAPTURE_COMMIT_VAR = "HELD_QUESTIONS_BOTH_WAYS_COMMIT"
_captured: dict[str, HeldRun] = {}


@pytest.fixture(scope="module")
def _capture_file():
    """Write the fixture once every case ran, and nothing when one failed or was left out."""
    yield
    if set(_captured) == set(CASES):
        fixture = HeldRuns(commit=os.environ[CAPTURE_COMMIT_VAR], runs=[_captured[name] for name in CASES])
        Path(os.environ[CAPTURE_PATH_VAR]).write_text(fixture.model_dump_json(indent=1) + "\n", encoding="utf-8")


@pytest.mark.skipif(CAPTURE_PATH_VAR not in os.environ, reason=f"captures the fixture only with {CAPTURE_PATH_VAR} set")
@pytest.mark.parametrize("case", list(CASES))
async def test_capture_runs(store, monkeypatch, _capture_file, case):  # noqa: F811
    # The capture measures the checkout it runs in, never code installed from another one.
    assert Path(cowork.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[2])
    _captured[case] = await run_case(store, case, monkeypatch)
