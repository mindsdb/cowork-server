"""Both ways for a sub-session: what every other agent of a work item is offered and may do, step by step.

A cell (``CELLS``) is one agent of a feature work item (Start work, Build or Review), its harness and the work item's
Mode. ``walk`` launches the agent through the routes desktop calls, as both_ways_next_agent.py does, and then takes it
from its first tool call to its plan (a Codex writer's), its sign-off, the person's answer and the next agent's
Start. It also asks for the next agent by hand, as the work item page's "+" does, while the sign-off waits. Each
``Step`` holds what the request answered, and the work item after it: its state and stage, whether a hand-off is under
way, each open ask with the answer Auto gives it, each agent's state, and what the side bar's search says of it.

``beside`` starts a sub-session from the agent before the walk's first step. Its own row and asks are left out of
every step, so two walks of a cell are equal when the sub-session changed nothing for anyone else.

The module imports only what 41d7ce2f9 had, which has no sub-session. test_sub_sessions_both_ways.py runs it at the
head and compares each cell with fixtures/sub_sessions_both_ways_41d7ce2f9.json, which the same module captured in an
export of 41d7ce2f9: run there as a test file, with SUB_SESSIONS_BOTH_WAYS_CAPTURE naming the fixture's path and
SUB_SESSIONS_BOTH_WAYS_COMMIT the full commit, ``test_capture_cells`` walks every cell and writes the fixture.
"""

import itertools
import json
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal
from unittest.mock import patch

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, JsonValue

import cowork
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH
from cowork.factory.credentials import MCP_PATH, MCP_TOKEN_HEADER
from cowork.factory.handoffs import StepDoneInput, following_agent
from cowork.factory.kind_pick_contract import FACTORY_KIND_OF_WORK_PATH
from cowork.factory.mcp_bridge import QUESTION_RECEIPTS_SUPPORTED
from cowork.factory.search import FACTORY_SEARCH_PATH
from cowork.factory.work_item_contracts import FlowAgent, WorkItemMode
from tests.factory import both_ways_next_agent as page
from tests.factory.both_ways_next_agent import Desk, Item, api, desk  # noqa: F401 - api and desk are fixtures
from tests.factory.draft_pr_world import BRIDGE
from tests.factory.test_factory_mcp import rpc
from tests.factory.test_launch_go import DESKTOP
from tests.factory.test_start_box import PICK, START

CAPTURE_PATH_VAR = "SUB_SESSIONS_BOTH_WAYS_CAPTURE"
CAPTURE_COMMIT_VAR = "SUB_SESSIONS_BOTH_WAYS_COMMIT"
STATE_PATH = "/api/v1/factory/state"
#: Auto answers for an agent MindsHub pays for, and leaves one on the person's own sign-in to the person.
PICKS: dict[WorkItemMode, dict[str, JsonValue]] = {"manual": PICK, "auto": {**PICK, "launch_mode": "mindshub"}}
#: The person's own pick for the kind's next agents, which Auto starts them on.
AUTO_ROW: dict[str, JsonValue] = {**PICKS["auto"], "harness": "claude_code", "mode": "manual"}
_CALL_IDS = itertools.count(1)

#: One call of each tool that changes the work item, its stage, its repositories or its ticket, and of the tools a
#: sub-session keeps. ``{item}`` stands for the work item's ID.
CALLS: dict[str, dict[str, JsonValue]] = {
    "estimate_set": {"low_hours": 1, "high_hours": 2, "basis": "build_after_go", "text": "1 to 2 hours"},
    "work_item_note_append": {"work_item_id": "{item}", "markdown": "The queue drops a job after one failure."},
    "repository_add": {"repository": "no-such-repository", "reason": "The queue lives there."},
    "linear_issue_update": {"issue": "ENG-12", "status": "In Progress"},
    "library_write": {"kind": "findings", "title": "Findings", "markdown": "The queue drops a job after one failure."},
    "work_item_get": {"work_item_id": "{item}"},
    "session_get": {},
    "mail_who": {},
}


class Cell(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    agent: FlowAgent
    harness: Literal["claude_code", "codex_tab"]
    mode: WorkItemMode

    @property
    def id(self) -> str:
        return f"{self.agent} / {self.harness} / {self.mode}"


#: Start work has no Codex cell: the walk's own world starts a work item's first agent on Claude Code.
CELLS: list[Cell] = [
    Cell(agent=agent, harness=harness, mode=mode)
    for agent, harness in (
        ("start_work", "claude_code"), ("build", "claude_code"), ("review", "claude_code"), ("review", "codex_tab"),
    )
    for mode in ("manual", "auto")
]


class OpenAsk(BaseModel):
    """An open ask of the work item, and what Auto does with it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str
    handoff: str | None
    asks_for: str | None
    auto: str | None
    auto_hold: str | None


class Step(BaseModel):
    """One request of a walk, and the work item after it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    does: str
    answer: str
    state: str
    flow_step: str | None
    agent_step: str | None
    handoff_under_way: bool
    asks: list[OpenAsk]
    agents: list[str]
    needs_you: bool
    running: bool


class Walk(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    cell: Cell
    tools: list[str]
    #: What each call of ``CALLS`` answered: ``ok``, or its refusal's code.
    calls: dict[str, str]
    steps: list[Step]


class Walks(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    commit: str
    walks: list[Walk]


#: Starts a sub-session of the item's agent and returns the sessions whose rows and asks a step leaves out.
Beside = Callable[[Desk, Item], Awaitable[set[str]]]


def answer_of(reply: dict) -> str:
    """``ok``, the tool's refusal code, or the message of a call the route refused before any tool took it."""
    if "error" in reply:
        return reply["error"]["message"]
    text = reply["result"]["content"][0]["text"]
    if not reply["result"]["isError"]:
        return "ok"
    return (json.loads(text)["error"] if text.startswith("{") else text).split(":")[0]


async def offered(*, desk: Desk, token: str) -> list[str]:  # noqa: F811
    return sorted(tool["name"] for tool in (await rpc(desk.hooks, token, "tools/list"))["result"]["tools"])


async def reply_to(*, desk: Desk, token: str, tool: str, arguments: dict[str, JsonValue]) -> dict:  # noqa: F811
    """One tool call as the bridge sends it, and its JSON-RPC reply."""
    sent = await desk.hooks.post(MCP_PATH, headers={
        # The identity cowork-mcp sends, which a tool that waits on the person needs to hold its call.
        MCP_TOKEN_HEADER: token, QUESTION_RECEIPTS_SUPPORTED: "1", "X-Cowork-MCP-Client": BRIDGE,
    }, json={"jsonrpc": "2.0", "id": next(_CALL_IDS), "method": "tools/call", "params": {"name": tool, "arguments": arguments}})
    sent.raise_for_status()
    return sent.json()


async def call(*, desk: Desk, token: str, item: Item, tool: str) -> str:  # noqa: F811
    arguments = {name: item.item_id if value == "{item}" else value for name, value in CALLS[tool].items()}
    return answer_of(await reply_to(desk=desk, token=token, tool=tool, arguments=arguments))


async def _step(*, desk: Desk, item: Item, does: str, answer: str, left_out: set[str]) -> Step:  # noqa: F811
    read = await desk.client.get(STATE_PATH, headers=DESKTOP)
    assert read.status_code == 200, read.text
    state = read.json()
    row, = (entry for entry in state["work_items"] if entry["id"] == item.item_id)
    found = await desk.client.get(FACTORY_SEARCH_PATH, headers=START, params={"q": item.item_id})
    assert found.status_code == 200, found.text
    hit, = (entry for entry in found.json()["results"] if entry.get("id") == item.item_id)
    asks = [ask for ask in state["open_asks"] if ask["work_item_id"] == item.item_id and ask["session_id"] not in left_out]
    return Step(
        does=does, answer=answer, state=row["state"], flow_step=row["flow_step"], agent_step=row["agent_step"],
        handoff_under_way=row["handoff_under_way"],
        asks=sorted((OpenAsk(
            kind=ask["kind"], handoff=(ask["handoff"] or {}).get("kind"),
            asks_for=(ask["proposal"] or {}).get("flow_agent"), auto=(ask.get("auto") or {}).get("decision"),
            auto_hold=ask.get("auto_start_hold"),
        ) for ask in asks), key=repr),
        agents=sorted(f"{agent['flow_agent']} {agent['state']}" for agent in state["sessions"]
                      if agent["work_item_id"] == item.item_id and agent["session_id"] not in left_out),
        needs_you=hit["needs_you"], running=hit["running"],
    )


def _said(response: httpx.Response) -> str:
    body = response.json() if response.content else {}
    code = next((body[key] for key in ("error", "reason", "detail") if isinstance(body, dict) and key in body), "")
    return f"{response.status_code} {code}".rstrip()


async def walk(*, desk: Desk, cell: Cell, beside: Beside | None = None) -> Walk:  # noqa: F811
    """Take ``cell``'s agent from its first tool call to the next agent's Start."""
    with patch.object(page, "PICK", PICKS[cell.mode]):
        return await _walk(desk=desk, cell=cell, beside=beside)


async def _walk(*, desk: Desk, cell: Cell, beside: Beside | None) -> Walk:  # noqa: F811
    codex = cell.harness == "codex_tab"
    if cell.mode == "auto":
        saved = await desk.client.put(f"{FACTORY_KIND_OF_WORK_PATH}/{page.KIND}", headers=START,
                                      params={"project_id": desk.project_id}, json=AUTO_ROW)
        assert saved.status_code == 200, saved.text
    item = await page._launched(desk=desk, agent=cell.agent, tools="flags", codex=codex)
    assert item.agent is not None and item.agent.token is not None
    if cell.mode == "auto":
        moved = await desk.client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{item.item_id}", headers=START, json={"mode": "auto"})
        assert moved.status_code == 200, moved.text
    left_out = await beside(desk, item) if beside is not None else set()
    token = item.agent.token
    steps: list[Step] = []

    async def record(does: str, answer: str = "ok") -> None:
        steps.append(await _step(desk=desk, item=item, does=does, answer=answer, left_out=left_out))

    await record("runs")
    tools = await offered(desk=desk, token=token)
    calls = {tool: await call(desk=desk, token=token, item=item, tool=tool) for tool in CALLS}
    await record("calls each tool")
    if codex:
        plan = await page._step_done(desk=desk, item=item, agent_step="fix_plan", summary=page.PLAN)
        await record("reports its plan")
        await page._answer(desk=desk, ask_id=plan, decision="approve_review_edits")
        await record("has its plan approved")
    # Review's sign-off in Auto says how many high findings are still open.
    high = {"open_high_findings": 0} if cell.agent == "review" and cell.mode == "auto" else {}
    signed = await page._step_done(desk=desk, item=item, agent_step="sign_off", summary=page.SUMMARIES[cell.agent], **high)
    await record("asks for its sign-off")
    following = following_agent(work_kind=page.KIND, flow_agent=cell.agent)
    if following is not None:
        by_hand = await desk.client.post(page.NEXT_AGENT_PATH.format(work_item_id=item.item_id), headers=START,
                                         json={"flow_agent": following})
        await record("the person asks for the next agent by hand", _said(by_hand))
    await page._answer(desk=desk, ask_id=signed, decision="sign_off")
    await record("is signed off")
    if following is None:
        # A commit whose hand-off takes no findings leaves them out, as both_ways_next_agent.py does.
        report = {"findings": {"raised": 0, "confirmed": 0, "refuted": 0}} if "findings" in StepDoneInput.model_fields else {}
        await page._step_done(desk=desk, item=item, summary=page.SUMMARIES[cell.agent], next=None, **report)
        await record("hands off to the close")
        return Walk(cell=cell, tools=tools, calls=calls, steps=steps)
    if page._draft_pr_due(desk=desk, item=item):
        await page._step_done(desk=desk, item=item, summary=page.SUMMARIES[cell.agent], next=following)
        await record("hands off after its draft PR")
    await page._start(desk=desk, item=item, ask=page._open_handoff(desk=desk, item_id=item.item_id, kind="next"))
    await record("the person starts the next agent")
    return Walk(cell=cell, tools=tools, calls=calls, steps=steps)


_captured: list[Walk] = []


@pytest.fixture(scope="module")
def _capture_file():
    """Write the fixture once every cell walked, and nothing when one failed or was left out."""
    yield
    if len(_captured) == len(CELLS):
        fixture = Walks(commit=os.environ[CAPTURE_COMMIT_VAR], walks=_captured)
        Path(os.environ[CAPTURE_PATH_VAR]).write_text(fixture.model_dump_json(indent=1) + "\n", encoding="utf-8")


@pytest.mark.timeout(600)
@pytest.mark.skipif(CAPTURE_PATH_VAR not in os.environ, reason=f"captures the fixture only with {CAPTURE_PATH_VAR} set")
@pytest.mark.parametrize("cell", CELLS, ids=lambda cell: cell.id)
async def test_capture_cells(*, desk, _capture_file, cell):  # noqa: F811
    assert Path(cowork.__file__).is_relative_to(Path.cwd()), "the capture runs the export's own code"
    _captured.append(await walk(desk=desk, cell=cell))
