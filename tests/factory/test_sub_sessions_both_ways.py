"""Both ways for a sub-session: each walk of both_ways_sub_sessions.py at 8193cee86, which has none, beside the same
walk at the head with none, and with one that is starting, runs, waits on the person or has ended.

A sub-session runs beside a work item's stages, so no walk may change: not the agent's tools and calls, the stage,
the "+" by hand, Auto's answers, the sign-off, the next agent's Start or the side bar's search. The other direction is what a sub-session itself is refused, each call beside the
same call from the agent it was started from, which must still pass the agent check as it did at the base.
"""

import asyncio
import contextlib
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Literal, get_args
from uuid import uuid4

import pytest

from cowork.factory.contract import FACTORY_SUB_SESSIONS_PATH, SESSION_SUB_SESSION_PATH
from cowork.factory.models import AskRow
from cowork.factory.write_path import read_transaction
from tests.factory import both_ways_next_agent as page
from tests.factory.both_ways_next_agent import Agent, Desk, Item
from tests.factory.both_ways_sub_sessions import (  # noqa: F401 - api and desk are fixtures
    CALLS,
    CELLS,
    STATE_PATH,
    Beside,
    Cell,
    Step,
    Walk,
    Walks,
    api,
    call,
    desk,
    offered,
    reply_to,
    walk,
)
from tests.factory.test_factory_mcp import library_call
from tests.factory.test_launch_go import DESKTOP
from tests.factory.test_start_box import START

BASE_COMMIT = "8193cee86ba6f727f9d8ddd3e1effb58eb5e7e4f"
FIXTURE = Path(__file__).parent / "fixtures" / f"sub_sessions_both_ways_{BASE_COMMIT[:9]}.json"
#: Review ends at its sign-off at the head, where the base went on to Ask for reviews.
REVIEW_ENDS = ('"agent_step": "ask_for_reviews"', '"agent_step": "sign_off"')
BASE = Walks.model_validate_json(FIXTURE.read_text(encoding="utf-8").replace(*REVIEW_ENDS))


def _with_the_user_storys_tools(base: Walk) -> Walk:
    """``base`` with what an agent is offered since a work item's description became its User story: only the
    coordinator adds text to one, and Build and Review change its State and its checkboxes. test_user_story_both_ways.py
    measures that change itself."""
    gained = {"user_story_update"} if base.cell.agent != "start_work" else set()
    return base.model_copy(update={
        "tools": sorted({*base.tools} - {"work_item_note_append"} | gained),
        "calls": base.calls | {"work_item_note_append": "wrong_agent"},
    })


BASE_WALKS: dict[str, Walk] = {entry.cell.id: _with_the_user_storys_tools(entry) for entry in BASE.walks}

State = Literal["starting", "runs", "asks", "ended"]
STATES: tuple[State, ...] = get_args(State)
#: The tools an agent of a stage is offered and a sub-session is not.
STAGE_TOOLS = {"step_done", "linear_issue_update", "repository_add"}
#: What a sub-session's own calls of ``CALLS`` are refused with. Every other call is taken.
REFUSED = {"estimate_set": "wrong_agent", "work_item_note_append": "wrong_agent", "repository_add": "not_your_work_item",
           "linear_issue_update": "not_allowed"}


async def started(*, desk: Desk, parent: Agent) -> AskRow:  # noqa: F811
    """The person's Start session on ``parent``, with a passage and a note, and its recorded go."""
    opening = await desk.client.get(SESSION_SUB_SESSION_PATH.format(session_id=parent.session_id), headers=DESKTOP)
    assert opening.status_code == 200, opening.text
    shown = opening.json()
    answer = await desk.client.post(FACTORY_SUB_SESSIONS_PATH, headers=START, json={
        "request_id": str(uuid4()), "parent_session_id": parent.session_id,
        "passage": {"text": "attempts = 0", "source": "chat"}, "note": "Why does this retry forever?",
        "memory_level": None, **{name: shown[name] for name in ("model", "effort", "ultracode", "forks", "may_write")},
    })
    assert answer.status_code == 201, answer.text
    with read_transaction(db_uri=desk.db_uri) as db:
        return db.get(AskRow, answer.json()["proposal_ask_id"])


async def launched(*, desk: Desk, item: Item) -> Agent:  # noqa: F811
    """A running sub-session of the item's agent, on the harness it was started from."""
    ask = await started(desk=desk, parent=item.agent)
    if ask.go_pick["harness"] == "codex_tab":
        return await page._codex_go(desk=desk, item=item, ask=ask)
    return await page._go(desk=desk, item=item, ask=ask, tools="flags")


async def _question_opens(*, desk: Desk, session_id: str) -> None:  # noqa: F811
    async with asyncio.timeout(10):
        while True:
            state = (await desk.client.get(STATE_PATH, headers=DESKTOP)).json()
            if any(ask["session_id"] == session_id for ask in state["open_asks"]):
                return
            await asyncio.sleep(0.02)


@contextlib.asynccontextmanager
async def sub_session(state: State) -> AsyncIterator[Beside]:
    calls: list[asyncio.Task] = []

    async def beside(desk: Desk, item: Item) -> set[str]:  # noqa: F811
        if state == "starting":
            await started(desk=desk, parent=item.agent)
            return set()
        agent = await launched(desk=desk, item=item)
        if state == "ended":
            await page._end_agent(desk=desk, session_id=agent.session_id)
        if state == "asks":
            calls.append(asyncio.create_task(reply_to(desk=desk, token=agent.token, tool="ask_user", arguments={
                "question": "Keep the old limit?", "options": ["Yes", "No"], "suggested": "Yes",
            })))
            await _question_opens(desk=desk, session_id=agent.session_id)
        return {agent.session_id}

    try:
        yield beside
    finally:
        for waiting in calls:
            waiting.cancel()
        await asyncio.gather(*calls, return_exceptions=True)


def changed(*, base: Walk, head: Walk) -> dict[str, tuple[object, object]]:
    """Each difference between two walks, by ``tools``, a call, or a step and its field."""
    found: dict[str, tuple[object, object]] = {}
    if base.tools != head.tools:
        found["tools"] = (base.tools, head.tools)
    found |= {tool: (base.calls[tool], head.calls[tool]) for tool in CALLS if base.calls[tool] != head.calls[tool]}
    assert [step.does for step in base.steps] == [step.does for step in head.steps]
    for before, after in zip(base.steps, head.steps, strict=True):
        found |= {f"{before.does}: {name}": (getattr(before, name), getattr(after, name))
                  for name in Step.model_fields if getattr(before, name) != getattr(after, name)}
    return found


def test_the_fixture_holds_every_cell_at_the_base():
    assert BASE.commit == BASE_COMMIT
    assert [entry.cell for entry in BASE.walks] == CELLS


@pytest.mark.parametrize("cell", CELLS, ids=lambda cell: cell.id)
async def test_with_no_sub_session_nothing_changed(desk, cell: Cell):  # noqa: F811
    assert changed(base=BASE_WALKS[cell.id], head=await walk(desk=desk, cell=cell)) == {}


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("cell", CELLS, ids=lambda cell: cell.id)
async def test_beside_a_sub_session_nothing_else_changes(desk, cell: Cell, state: State):  # noqa: F811
    async with sub_session(state) as beside:
        head = await walk(desk=desk, cell=cell, beside=beside)
    assert changed(base=BASE_WALKS[cell.id], head=head) == {}


@pytest.mark.parametrize("cell", [cell for cell in CELLS if cell.mode == "manual"], ids=lambda cell: cell.id)
async def test_what_a_sub_session_is_refused_its_parent_may_still_do(desk, cell: Cell):  # noqa: F811
    item = await page._launched(desk=desk, agent=cell.agent, tools="flags", codex=cell.harness == "codex_tab")
    agent = await launched(desk=desk, item=item)
    base = BASE_WALKS[cell.id]
    draft_pr = {tool for tool in base.tools if tool == "pr_create_draft"}
    estimate = {tool for tool in base.tools if tool == "estimate_set"}
    story = {tool for tool in base.tools if tool == "user_story_update"}
    assert set(base.tools) - set(await offered(desk=desk, token=agent.token)) >= STAGE_TOOLS | draft_pr | estimate | story
    answers = {tool: await call(desk=desk, token=agent.token, item=item, tool=tool) for tool in CALLS}
    assert {tool: answer for tool, answer in answers.items() if answer != "ok"} == REFUSED
    assert await library_call(desk.hooks, agent.token, "step_done", agent_step="sign_off", summary="Done") == "wrong_agent"
    refused = await library_call(desk.hooks, agent.token, "user_story_update", state="Done")
    assert refused.startswith("wrong_agent: ")
    # The same calls from the agent it was started from answer as they did before sub-sessions.
    assert {tool: await call(desk=desk, token=item.agent.token, item=item, tool=tool) for tool in CALLS} == base.calls
