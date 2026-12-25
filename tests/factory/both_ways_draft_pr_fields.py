"""Both ways for a ``pr_create_draft`` call whose fields don't fit the tool: one set of calls through a Claude Code
tab's hook, a Codex tab's hook and the tool itself, run on the world of draft_pr_world.py, recording what each step
leaves: the hook's decision, the asks it opens and the tool's answer.

The module imports only what the base commit bdfbdd466 had. It ran in an export of that commit to capture
fixtures/draft_pr_fields_both_ways_bdfbdd466.json, and test_draft_pr_fields_both_ways.py runs it at the head and
compares. To capture the base again, export the commit with `git archive`, copy this module into its tests/factory,
and run it there as a test file, without xdist, with DRAFT_PR_FIELDS_CAPTURE naming the fixture's path and
DRAFT_PR_FIELDS_COMMIT the full commit: ``test_capture_runs`` runs every case and writes the fixture once all of them
ran.

Must hold: a call with a misnamed, missing or extra field opens no ask in the Terminal or the Inbox where the Inbox
answers the tab, and the agent reads which field to use.
Must stay free: a well-formed call opens the same card and pushes the same way, a call on a release the Inbox doesn't
answer keeps its Terminal ask, and a call from an agent the tool refuses stays the tool's.
"""

import asyncio
import json
import os
from pathlib import Path

import pytest
from pydantic import BaseModel

from cowork.capability_tokens import SessionScope
from cowork.factory.ask_answers import ReachesPeopleAnswer
from cowork.factory.credentials import MCP_HOOKS_PATH, MCP_TOKEN_HEADER
from cowork.factory.mcp_bridge import NO_DECISION
from tests.factory.draft_pr_world import (  # noqa: F401 - world is the capture's fixture
    BRIDGE, CALL, Refused, World, answer, asks, call, launch, permission_request, token, world,
)

FIXTURES = Path(__file__).parent / "fixtures"
ALLOW = ReachesPeopleAnswer(decision="allow_once")
MISNAMED = {**{name: value for name, value in CALL.items() if name != "head"}, "branch": CALL["head"]}
NO_TITLE = {name: value for name, value in CALL.items() if name != "title"}
EXTRA = {**CALL, "draft": True}
NO_MERGE_AFTER = {name: value for name, value in CALL.items() if name != "merge_after"}


class Step(BaseModel):
    #: What the hook answered: allow, deny, held (it waits on a card or the tab) or none (Codex's own prompt asks).
    hook: str
    message: str | None = None
    #: Each ask open or answered after the step, as kind and where it can be answered.
    asks: list[str]


class CaseRun(BaseModel):
    case: str
    steps: list[Step]
    #: The tool's answer to the case's last call, when the case makes one: a PR or its refusal.
    result: str | None = None
    pushes: int = 0


class FieldRuns(BaseModel):
    commit: str
    runs: list[CaseRun]

    def case(self, name: str) -> CaseRun:
        return next(run for run in self.runs if run.case == name)


def _asks(world: World) -> list[str]:
    return [f"{row.kind} {row.state} {'+'.join(row.answerable_in)}" for row in asks(world)]


async def _claude(world: World, scope: SessionScope, session_id: str, seconds: float, tool_input: dict) -> Step:
    _, wait = permission_request(world, scope, session_id, seconds, tool_input=tool_input)
    if wait is None:
        return Step(hook="none", asks=_asks(world))
    try:
        body = (await asyncio.wait_for(asyncio.shield(wait.wait()), 0.5)).body()
    except TimeoutError:
        return Step(hook="held", asks=_asks(world))
    decision = body["hookSpecificOutput"]["decision"]
    await wait.disconnect()
    return Step(hook=decision["behavior"], message=decision.get("message"), asks=_asks(world))


async def _codex_hook(world: World, scope: SessionScope, tool_input: dict) -> Step:
    recorded = [json.loads(line) for line in (FIXTURES / "codex_0_173_permission_mcp_tools.jsonl")
                .read_text().splitlines()]
    hook_call = next(message for message in recorded if message["method"] == "tools/call")
    hook_call["params"]["arguments"].update(tool_name="mcp__cowork__pr_create_draft", tool_input=tool_input)
    response = await world.client.post(MCP_HOOKS_PATH, json=hook_call, headers={
        MCP_TOKEN_HEADER: token(scope, "build-1"), "X-Cowork-MCP-Client": BRIDGE,
    })
    response.raise_for_status()
    result = response.json()["result"]
    if result == NO_DECISION:
        return Step(hook="none", asks=_asks(world))
    decision = json.loads(result["content"][0]["text"])["hookSpecificOutput"]["decision"]
    return Step(hook=decision["behavior"], message=decision.get("message"), asks=_asks(world))


def _shown(result) -> str:
    return result.text if isinstance(result, Refused) else f"{result.repo}#{result.number} {result.state}"


async def _allowed_call(world: World, scope: SessionScope, **arguments) -> str:
    """The window's Allow once on the hook's open card, then the call that card lets through."""
    card = next(row for row in asks(world) if row.state == "open" and "inbox" in row.answerable_in)
    await answer(world, card, ALLOW)
    return _shown(await call(world, token(scope, "build-1"), **arguments))


async def _claude_then_retry(world: World, tool_input: dict) -> CaseRun:
    """A Claude Code tab's call with ``tool_input``, then the agent's retry with the recorded call, which the window
    allows."""
    scope = launch(world, "build-1", harness="claude_code")
    first = await _claude(world, scope, "build-1", 3, tool_input)
    retry = await _claude(world, scope, "build-1", 5, CALL)
    result = await _allowed_call(world, scope)
    return CaseRun(case="", steps=[first, retry], result=result, pushes=len(world.github.pushes))


async def run_case(world: World, case: str) -> CaseRun:
    run = await CASES[case](world)
    return run.model_copy(update={"case": case})


async def _well_formed(world: World) -> CaseRun:
    scope = launch(world, "build-1", harness="claude_code")
    step = await _claude(world, scope, "build-1", 3, CALL)
    return CaseRun(case="", steps=[step], result=await _allowed_call(world, scope), pushes=len(world.github.pushes))


async def _without_merge_after(world: World) -> CaseRun:
    scope = launch(world, "build-1", harness="claude_code")
    step = await _claude(world, scope, "build-1", 3, NO_MERGE_AFTER)
    result = await _allowed_call(world, scope, leave_out=("merge_after",))
    return CaseRun(case="", steps=[step], result=result, pushes=len(world.github.pushes))


async def _old_release_misnamed(world: World) -> CaseRun:
    scope = launch(world, "build-1", harness="claude_code", harness_version="2.0.0")
    return CaseRun(case="", steps=[await _claude(world, scope, "build-1", 3, MISNAMED)])


async def _plan_misnamed(world: World) -> CaseRun:
    scope = launch(world, "plan-1", flow_agent="start_work", harness="claude_code")
    return CaseRun(case="", steps=[await _claude(world, scope, "plan-1", 3, MISNAMED)])


async def _codex_tab(world: World, tool_input: dict) -> CaseRun:
    scope = launch(world, "build-1", harness="codex_tab", harness_version="0.173.0")
    return CaseRun(case="", steps=[await _codex_hook(world, scope, tool_input)])


async def _engine_call(world: World, *, leave_out: tuple[str, ...] = (), **arguments) -> CaseRun:
    """A Codex · MindsHub Build's call, which no hook sees: the tool's own answer."""
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1"), leave_out=leave_out, **arguments))
    for _ in range(100):
        if task.done() or any(row.state == "open" for row in asks(world)):
            break
        await asyncio.sleep(0.01)
    if not task.done():
        await answer(world, next(row for row in asks(world) if row.state == "open"), ALLOW)
    return CaseRun(case="", steps=[], result=_shown(await task), pushes=len(world.github.pushes))


CASES = {
    # Must hold.
    "claude_branch_for_head": lambda world: _claude_then_retry(world, MISNAMED),
    "claude_missing_title": lambda world: _claude_then_retry(world, NO_TITLE),
    "claude_extra_field": lambda world: _claude_then_retry(world, EXTRA),
    "claude_title_too_long": lambda world: _claude_then_retry(world, {**CALL, "title": "x" * 257}),
    "codex_branch_for_head": lambda world: _codex_tab(world, MISNAMED),
    "engine_branch_for_head": lambda world: _engine_call(world, leave_out=("head",), branch=CALL["head"]),
    "engine_missing_body": lambda world: _engine_call(world, leave_out=("body",)),
    # Must stay free.
    "claude_well_formed": _well_formed,
    "claude_without_merge_after": _without_merge_after,
    "claude_old_release_misnamed": _old_release_misnamed,
    "claude_plan_agent_misnamed": _plan_misnamed,
    "codex_well_formed": lambda world: _codex_tab(world, CALL),
    "engine_well_formed": lambda world: _engine_call(world),
}
FREE = ("claude_well_formed", "claude_without_merge_after", "claude_old_release_misnamed",
        "claude_plan_agent_misnamed", "codex_well_formed", "engine_well_formed")

_CAPTURED: list[CaseRun] = []


@pytest.mark.skipif(not os.environ.get("DRAFT_PR_FIELDS_CAPTURE"), reason="captures the base column only on request")
@pytest.mark.parametrize("case", list(CASES))
async def test_capture_runs(world, case):
    _CAPTURED.append(await run_case(world, case))
    if len(_CAPTURED) == len(CASES):
        Path(os.environ["DRAFT_PR_FIELDS_CAPTURE"]).write_text(FieldRuns(
            commit=os.environ["DRAFT_PR_FIELDS_COMMIT"], runs=_CAPTURED,
        ).model_dump_json(indent=2) + "\n", encoding="utf-8")
