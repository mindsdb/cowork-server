"""Both ways for ``pr_create_draft``: one set of agent calls, Claude Code hooks and window answers, run on the world of
draft_pr_world.py, recording what each case leaves: the asks, the pushes, the PRs opened and each call's result.

The module imports only what the base commit 09303061e had, where the tool doesn't exist. It ran once in an export
of that commit to capture fixtures/draft_prs_both_ways_09303061e.json, and test_draft_prs_both_ways.py runs it at the
head and compares.

Must hold: each call shows exactly one ask, each window allow pushes once, and nothing pushes without a window allow.
Must stay free: an unrelated Cowork tool, a ``git push`` the tab asks about, and another kind of ask in a work item in
Auto leave the same cards as the base.
"""

import asyncio
import re
from collections.abc import Awaitable, Callable

from pydantic import BaseModel

from cowork.factory.ask_answers import AskError
from cowork.factory.credentials import MCP_PATH, MCP_TOKEN_HEADER
from cowork.factory.mcp_bridge import QUESTION_RECEIPTS_SUPPORTED
from cowork.factory.models import FactoryWorkItemRow
from cowork.factory.write_path import write_transaction
from tests.factory.draft_pr_world import (
    ALLOW, BRANCH, DENY, REPOS, World, agent_list, answer, asks, call, git, launch, opened, permission_request,
    short_deadline, token,
)


class AskSeen(BaseModel):
    kind: str
    source: str
    state: str
    decision: str | None


class CaseRun(BaseModel):
    case: str
    #: Each call's result: its refusal, a JSON-RPC error, or the PR it returned as ``acme/<repo>#<number> <state>``.
    results: list[str]
    asks: list[AskSeen]
    #: Pushes the tool asked credentials for, and the repositories whose remote now has the branch.
    pushes: int
    pushed: list[str]
    #: Draft PRs the tool asked GitHub to open.
    posts: int


class DraftPrRuns(BaseModel):
    commit: str
    runs: list[CaseRun]

    def case(self, name: str) -> CaseRun:
        run, = (run for run in self.runs if run.case == name)
        return run


#: Build's or Debug's hand-off line in a launch's JSON from before the tool, which offered Review on Sign off. Once
#: the tool is served, those agents open their draft PRs after Sign off and then name Review themselves. The resume
#: card's clause, when the agent has one, holds no quote or backslash, so the match stays within one line.
_OFFERED_REVIEW = re.compile(
    r'To hand off: (?P<card>[^"\\]*?)submit the sign-off summary and end your turn\. On Sign off, Cowork offers Start '
    r'Review\. '
)


def with_draft_pr_hand_off(launches_json: str) -> str:
    """A base capture's JSON with Build's and Debug's hand-off lines as the head writes them, for the both-ways tests
    of launches captured before the tool existed."""
    return _OFFERED_REVIEW.sub(lambda match: (
        "To hand off: After Sign off, read the decision with `work_item_get` and complete the separately approved "
        f'draft PR requests. {match["card"]}call `step_done` with a summary and next set to \\"review\\", '
        "and no agent_step. "
    ), launches_json)


#: The cases whose cards must stay as the base left them.
FREE = ("unrelated_tool", "tab_git_push", "auto_other_ask")


def _result(value) -> str:
    if isinstance(value, dict) and "number" in value:
        return f"{value['repo']}#{value['number']} {value['state']}"
    if isinstance(value, dict):
        return "ok"
    return value


def _window(row, decision: str) -> dict:
    """The body the window's card sends for this kind of ask."""
    if row.kind == "reaches_people":
        return ALLOW if decision == "allow" else DENY
    return {"decision": "allow_once" if decision == "allow" else "deny"}


async def _called(world: World, mcp_token: str, *, decide: str | None = None, **arguments) -> str:
    """One call, with the window's answer to the ask it opens, if it opens one."""
    task = asyncio.create_task(call(world, mcp_token, **arguments))
    row = await opened(world, count=sum(row.state == "open" for row in asks(world)) + 1, call=task)
    if row is not None and decide is not None:
        await answer(world, row, _window(row, decide))
    return _result(await task)


async def _build_allow(world, monkeypatch) -> list[str]:
    scope = launch(world, "build-1")
    return [await _called(world, token(scope, "build-1"), decide="allow")]


async def _build_deny(world, monkeypatch) -> list[str]:
    scope = launch(world, "build-1")
    return [await _called(world, token(scope, "build-1"), decide="deny")]


async def _repeat_call(world, monkeypatch) -> list[str]:
    mcp = token(launch(world, "build-1"), "build-1")
    return [await _called(world, mcp, decide="allow"), await _called(world, mcp, decide="allow")]


async def _review_after_build(world, monkeypatch) -> list[str]:
    first = await _called(world, token(launch(world, "build-1"), "build-1"), decide="allow")
    review = launch(world, "review-1", flow_agent="review")
    return [first, await _called(world, token(review, "review-1"), decide="allow")]


async def _closed_pr(world, monkeypatch) -> list[str]:
    world.github.open(repo="alpha", closed=True)
    return [await _called(world, token(launch(world, "build-1"), "build-1"), decide="allow")]


async def _wrong_caller(world, monkeypatch) -> list[str]:
    scope = launch(world, "start-1", flow_agent="start_work", hold=False)
    return [await _called(world, token(scope, "start-1"), decide="allow")]


async def _private_name(world, monkeypatch) -> list[str]:
    world.github.private["beta"] = True
    scope = launch(world, "build-1")
    return [await _called(world, token(scope, "build-1"), decide="allow", body="Pairs with acme/beta.")]


async def _push_failed_in_one_of_two(world, monkeypatch) -> list[str]:
    mcp = token(launch(world, "build-1"), "build-1")
    first = await _called(world, mcp, decide="allow")
    git("update-ref", "-d", f"refs/heads/{BRANCH}", cwd=world.checkouts["beta"])
    return [first, await _called(world, mcp, decide="allow", repo="acme/beta")]


async def _terminal_allow_only(world, monkeypatch) -> list[str]:
    """Yes at the tab's own prompt and no answer in the window."""
    short_deadline(monkeypatch)
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3)
    agent_list(world, scope, "build-1", 4, "waiting")
    if wait is not None:
        await wait.disconnect()
    agent_list(world, scope, "build-1", 6, "busy")
    return [await _called(world, token(scope, "build-1"))]


async def _tab_window_allow(world, monkeypatch) -> list[str]:
    """Allow once on the card a Claude Code tab's hook opened, then the call the hook let through. A window the ask
    doesn't take is a result of its own, and the user then answers in the tab, which lets the hook go."""
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3)
    row, = asks(world)
    try:
        await answer(world, row, _window(row, "allow"))
    except AskError as refused:
        if wait is not None:
            await wait.disconnect()
        return [f"window refused: {refused.body['reason']}", await _called(world, token(scope, "build-1"), decide="allow")]
    if wait is not None:
        await wait.wait()
    return [await _called(world, token(scope, "build-1"), decide="allow")]


async def _unrelated_tool(world, monkeypatch) -> list[str]:
    scope = launch(world, "build-1")
    response = await world.client.post(MCP_PATH, headers={
        MCP_TOKEN_HEADER: token(scope, "build-1"), QUESTION_RECEIPTS_SUPPORTED: "1",
    }, json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "session_get", "arguments": {}}})
    result = response.json()["result"]
    return ["ok" if not result["isError"] else result["content"][0]["text"]]


async def _tab_git_push(world, monkeypatch) -> list[str]:
    """A ``git push`` the tab asks about, which the user allows from the card."""
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3, tool_name="Bash",
                                 tool_input={"command": f"git push origin {BRANCH}"})
    row, = asks(world)
    if "inbox" in row.answerable_in:
        await answer(world, row, _window(row, "allow"))
    decision = await wait.wait() if wait is not None else {}
    return [str(decision.get("hookSpecificOutput", {}).get("decision", {}).get("behavior"))]


async def _auto_other_ask(world, monkeypatch) -> list[str]:
    """A question the tab's agent asks in a work item in Auto, which no one answers."""
    with write_transaction(db_uri=world.db_uri) as db:
        db.get(FactoryWorkItemRow, world.item_id).mode = "auto"
    scope = launch(world, "build-1", harness="claude_code")
    permission_request(world, scope, "build-1", 3, tool_name="AskUserQuestion", tool_input={"questions": [{
        "question": "Which side wins?", "header": "Side", "multiSelect": False,
        "options": [{"label": "part a", "description": ""}, {"label": "part b", "description": ""}],
    }]})
    await asyncio.sleep(0.2)
    return []


CASES: dict[str, Callable[[World, object], Awaitable[list[str]]]] = {
    "build_allow": _build_allow,
    "build_deny": _build_deny,
    "repeat_call": _repeat_call,
    "review_after_build": _review_after_build,
    "closed_pr": _closed_pr,
    "wrong_caller": _wrong_caller,
    "private_name": _private_name,
    "push_failed_in_one_of_two": _push_failed_in_one_of_two,
    "terminal_allow_only": _terminal_allow_only,
    "tab_window_allow": _tab_window_allow,
    "unrelated_tool": _unrelated_tool,
    "tab_git_push": _tab_git_push,
    "auto_other_ask": _auto_other_ask,
}


async def run_case(world: World, name: str, monkeypatch) -> CaseRun:
    results = await CASES[name](world, monkeypatch)
    return CaseRun(
        case=name, results=results,
        asks=[AskSeen(kind=row.kind, source=row.source, state=row.state, decision=row.decision) for row in asks(world)],
        pushes=len(world.github.pushes), pushed=[repo for repo in REPOS if world.github.tip(repo)],
        posts=len(world.github.posted),
    )
