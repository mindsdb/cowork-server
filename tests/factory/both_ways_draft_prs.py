"""Both ways for ``pr_create_draft``: one set of agent calls, Claude Code hooks, window answers and restarts, run on
the world of draft_pr_world.py, recording what each case leaves: the asks, the pushes, the PRs opened and each call's
result.

The module imports only what the base commit 4bc96d13e had, where the tool doesn't exist. It ran in an export of that
commit to capture fixtures/draft_prs_both_ways_4bc96d13e.json, and test_draft_prs_both_ways.py runs it at the head and
compares. To capture the base again, export the commit with `git archive`, copy this module and draft_pr_world.py into
its tests/factory and the recorded hook (``RECORDED``) into its fixtures, and run this module there as a test file,
without xdist, with DRAFT_PRS_BOTH_WAYS_CAPTURE naming the fixture's path and DRAFT_PRS_BOTH_WAYS_COMMIT the full
commit: ``test_capture_runs`` runs every case and writes the fixture once all of them ran.

Must hold: each call shows exactly one draft PR ask, each window allow pushes once, and nothing pushes without a window
allow, for a subagent's call too, and when Cowork restarts while the ask waits.
Must stay free: an unrelated Cowork tool, an ``ask_user`` question that expires unanswered, a ``git push`` the tab asks
about, another kind of ask in a work item in Auto, and ordinary Bash cards that settle through the code the draft PR ask
shares: one whose hook drops, one the agent list closes, one the user's next prompt closes, and one that waits through
a restart. Each leaves the same cards as the base.
Changed: at the base, Build's Sign off offers Review and queues no Sign off line. At the head, the Sign off offers no
agent and queues the Sign off line for Build's tab, and Build opens its draft PR in the turn that line starts and then
offers Review with its own hand-off (``build_sign_off``).
"""

import asyncio
import os
import re
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from pydantic import BaseModel, JsonValue

from cowork.capability_tokens import SessionScope
from cowork.factory import mcp_questions
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.handoff_answers import answer_gate
from cowork.factory.models import FactoryWorkItemRow
from cowork.factory.send_record_contracts import SIGN_OFF_LINE, SendRecordWrite
from cowork.factory.send_records import SendRecordError, record_key, write_send_record
from cowork.factory.work_items import start_work_item
from cowork.factory.write_path import write_transaction
from tests.factory.draft_pr_world import (  # noqa: F401 - world is the capture's fixture
    BRANCH, RECORDED, REPOS, Refused, World, agent_list, answer, asks, call, git, hook, launch, opened,
    permission_request, short_deadline, token, tool_call, world,
)

if TYPE_CHECKING:
    from cowork.factory.ask_answers import ReachesPeopleAnswer
    from cowork.factory.draft_prs import DraftPrResult


class AskSeen(BaseModel):
    kind: str
    source: str
    state: str
    decision: str | None
    #: Where the ask can be answered: the window and the tab, or the tab's own prompt alone.
    answerable_in: list[str]


class CaseRun(BaseModel):
    case: str
    #: Each step's result in order: a call's refusal, a JSON-RPC error, or the PR it returned as
    #: ``acme/<repo>#<number> <state>``, and what the case's other steps left.
    results: list[str]
    #: The ``pr_create_draft`` calls the case made.
    calls: int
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


#: Build's or Debug's hand-off line in a frame from before the tool, which offered Review on Sign off. Once the tool is
#: served, those agents open their draft PRs after Sign off and then name Review themselves. The resume card's clause,
#: when the agent has one, stays within the line.
_OFFERED_REVIEW = re.compile(
    r"To hand off: (?P<card>[^\n]*?)submit the sign-off summary and end your turn\. On Sign off, Cowork offers Start "
    r"Review\. "
)
#: The line break before Review's hand-off line in a frame from before the tool. Once the tool is served, Review's frame
#: names it for Push fixes on a line of its own before the hand-off. Only Review's hand-off carries a findings object
#: with numeric counts.
_REVIEW_HAND_OFF = re.compile(r"\n(?=To hand off: [^\n]*?The summary carries a findings object with numeric raised)")
#: The line the head's Review frame has before its hand-off.
_PUSH_FIXES = ("At Push fixes, after the fix plan approval and before the sign-off, call `pr_create_draft` once per "
               "changed repository and wait for each answer; never push with git or gh unless its refusal says you may.")


def with_draft_pr_hand_off(text: str) -> str:
    """``text``, which holds a frame from before the tool, with Build's and Debug's hand-off lines, and Review's Push
    fixes line, as the head's frame writes them once the sidecar serves the tool. The both-ways tests of launches
    captured before the tool existed expect it as a changed case."""
    handed_off = _OFFERED_REVIEW.sub(lambda match: (
        "To hand off: On Sign off, Cowork sends you a line that starts your next turn. Whatever starts your next turn, "
        "read sign_off with `work_item_get` first. Only after Sign off, call `pr_create_draft` once per changed "
        "repository and wait for each answer; never push with git or gh unless its refusal says you may. Then "
        f"{match['card']}call `step_done` with a "
        'summary and next set to "review", and no agent_step. '
    ), text)
    return _REVIEW_HAND_OFF.sub(f"\n{_PUSH_FIXES}\n", handed_off)


#: The cases whose cards must stay as the base left them.
FREE = (
    "unrelated_tool", "ask_user_expires", "tab_git_push", "tab_git_push_hook_drops", "bash_agent_list_closes",
    "bash_prompt_closes", "bash_restart", "auto_other_ask",
)
#: A command Build runs in its tab, which Claude Code asks about.
_TESTS = {"tool_name": "Bash", "tool_input": {"command": "npm test"}}
#: A push the tab's agent runs itself, which Claude Code asks about.
_GIT_PUSH = {"tool_name": "Bash", "tool_input": {"command": f"git push origin {BRANCH}"}}


def _result(value: "DraftPrResult | Refused") -> str:
    if isinstance(value, Refused):
        return value.text
    return f"{value.repo}#{value.number} {value.state}"


def _window(row, decision: str) -> "ReachesPeopleAnswer | dict[str, JsonValue]":
    """The body the window's card sends for this kind of ask."""
    if row.kind == "reaches_people":
        # Imported here: the base commit has no such model, and no draft PR ask opens there.
        from cowork.factory.ask_answers import ReachesPeopleAnswer

        return ReachesPeopleAnswer(decision="allow_once" if decision == "allow" else "deny")
    return {"decision": "allow_once" if decision == "allow" else "deny"}


async def _called(world: World, mcp_token: str, *, decide: str | None = None, **arguments) -> str:
    """One call, with the window's answer to the ask it opens, if it opens one."""
    task = asyncio.create_task(call(world, mcp_token, **arguments))
    row = await opened(world, count=sum(row.state == "open" for row in asks(world)) + 1, call=task)
    if row is not None and decide is not None:
        await answer(world, row, _window(row, decide))
    return _result(await task)


async def _tool(world: World, mcp_token: str, name: str, **arguments: JsonValue) -> str:
    """One call of another Cowork tool: ``ok``, or its refusal or JSON-RPC error."""
    reply = await tool_call(world, mcp_token, name, arguments)
    if "error" in reply:
        return f"error: {reply['error']['message']}"
    result = reply["result"]
    return "ok" if not result["isError"] else result["content"][0]["text"]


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


async def _yes_at_the_tab(world: World) -> SessionScope:
    """A Claude Code Build whose PermissionRequest for the call the user answers Yes at the tab's own prompt, with no
    answer in the window, as the agent list sees it."""
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3)
    agent_list(world, scope, "build-1", 4, "waiting")
    if wait is not None:
        await wait.disconnect()
    agent_list(world, scope, "build-1", 6, "busy")
    return scope


async def _terminal_allow_only(world, monkeypatch) -> list[str]:
    """Yes at the tab's own prompt and no answer in the window."""
    short_deadline(monkeypatch)
    scope = await _yes_at_the_tab(world)
    return [await _called(world, token(scope, "build-1"))]


async def _tab_restart_with_ask_open(world, monkeypatch) -> list[str]:
    """Yes at the tab's own prompt lets the call through, and Cowork restarts while the call's ask waits for the
    window."""
    scope = await _yes_at_the_tab(world)
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    async with asyncio.timeout(5):
        # The head's call holds the hook's ask once it takes the ask over. The base's call ends at once.
        while not task.done() and not any(row.state == "open" and row.source == "mcp" for row in asks(world)):
            await asyncio.sleep(0.01)
    get_ask_broker(db_uri=world.db_uri).recover()
    return [_result(await task)]


async def _tab_window_allow(world, monkeypatch, **fields: JsonValue) -> list[str]:
    """Allow once on the card a Claude Code tab's hook opened, then the call the hook let through. A window the ask
    doesn't take is a result of its own, and the user then answers in the tab, which lets the hook go."""
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3, **fields)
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


async def _subagent_window_allow(world, monkeypatch) -> list[str]:
    """The same, when a subagent of the tab's Build makes the call: its PermissionRequest names the subagent."""
    return await _tab_window_allow(world, monkeypatch, agent_id="a91c7e2f40b3d6e1", agent_type="general-purpose")


def _offered(world: World) -> str:
    """The agents the open Next cards offer, or ``none``."""
    agents = [row.proposal["flow_agent"] for row in asks(world)
              if row.state == "open" and row.kind == "next_agent" and row.proposal is not None]
    return ", ".join(agents) or "none"


def _sign_off_line(world: World, *, ask_id: str, session_id: str) -> str:
    """Desktop main's create of the ``sign_off_delivery`` record that types the Sign off line into the agent's tab, as
    the window asks for it when the answer's receipt says ``continue_line``: the record's state, or the refusal."""
    write = SendRecordWrite(state="queued", session_id=session_id, box="sign_off_delivery", text=SIGN_OFF_LINE,
                            ask_id=ask_id)
    try:
        answer = write_send_record(db_uri=world.db_uri, owner_user_id="owner",
                                   record_id=record_key(f"rec_{uuid.uuid4().hex}"), write=write)
    except SendRecordError as refused:
        return f"Sign off line: {refused.code}"
    return f"Sign off line: {answer.record.state}"


async def _build_sign_off(world, monkeypatch) -> list[str]:
    """Build, in a Claude Code tab, submits its sign-off summary and the user signs it off in the window. Desktop main
    then tries to queue the Sign off line for Build's tab. Build calls the tool and hands off to Review, as the head's
    frame tells it to, and the user allows the draft PR. Each step records its result and the agents the open Next
    cards offer."""
    with write_transaction(db_uri=world.db_uri) as db:
        # The kind Start work picks, whose flow goes from Build to Review.
        db.get(FactoryWorkItemRow, world.item_id).work_kind = "feature"
    start_work_item(db_uri=world.db_uri, owner_user_id="owner", work_item_id=world.item_id, session_id="build-1",
                    flow_step="build", launch_id="build-1", start_line="Add retry to the sync job")
    mcp = token(launch(world, "build-1", harness="claude_code"), "build-1")
    submitted = await _tool(world, mcp, "step_done", agent_step="sign_off", summary="Retries the sync job three times.")
    gate, = (row for row in asks(world) if row.state == "open")
    await asyncio.to_thread(answer_gate, db_uri=world.db_uri, owner="owner", ask_id=gate.ask_id,
                            body={"decision": "sign_off", "opened_seq": gate.opened_seq})
    signed_off = _offered(world)
    line = _sign_off_line(world, ask_id=gate.ask_id, session_id="build-1")
    pushed = await _called(world, mcp, decide="allow")
    handed_off = await _tool(world, mcp, "step_done", summary="Opened the draft PR.", next="review")
    return [submitted, f"Sign off offers {signed_off}", line, pushed, handed_off,
            f"the hand-off offers {_offered(world)}"]


async def _unrelated_tool(world, monkeypatch) -> list[str]:
    scope = launch(world, "build-1")
    return [await _tool(world, token(scope, "build-1"), "session_get")]


async def _ask_user_expires(world, monkeypatch) -> list[str]:
    """A question Build asks with ``ask_user`` that nobody answers before its deadline."""
    monkeypatch.setattr(mcp_questions, "ASK_USER_TIMEOUT_SECONDS", 2)
    scope = launch(world, "build-1")
    return [await _tool(world, token(scope, "build-1"), "ask_user", question="Retry three times or five?",
                        options=["3", "5"])]


async def _tab_git_push(world, monkeypatch) -> list[str]:
    """A ``git push`` the tab asks about, which the user allows from the card."""
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3, **_GIT_PUSH)
    row, = asks(world)
    if "inbox" in row.answerable_in:
        await answer(world, row, _window(row, "allow"))
    answered = await wait.wait() if wait is not None else None
    decision = answered.body() if answered is not None else {}
    return [str(decision.get("hookSpecificOutput", {}).get("decision", {}).get("behavior"))]


async def _tab_git_push_hook_drops(world, monkeypatch) -> list[str]:
    """A ``git push`` card whose hook drops before anyone answers, which leaves the card to the tab's own prompt."""
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3, **_GIT_PUSH)
    if wait is not None:
        await wait.disconnect()
    return []


async def _bash_agent_list_closes(world, monkeypatch) -> list[str]:
    """A Bash card the user answers at the tab's own prompt while its hook still holds it: the agent list shows the
    agent waiting and then busy."""
    scope = launch(world, "build-1", harness="claude_code")
    permission_request(world, scope, "build-1", 3, **_TESTS)
    agent_list(world, scope, "build-1", 4, "waiting")
    agent_list(world, scope, "build-1", 6, "busy")
    return []


async def _bash_prompt_closes(world, monkeypatch) -> list[str]:
    """A Bash card whose hook drops when the user answers at the tab's own prompt, then the next prompt the user
    types in the tab."""
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3, **_TESTS)
    if wait is not None:
        await wait.disconnect()
    hook(world, scope, "build-1", 10, {
        "session_id": RECORDED["session_id"], "transcript_path": RECORDED["transcript_path"], "cwd": RECORDED["cwd"],
        "permission_mode": "default", "prompt_id": "5d0e9b62-4c1a-4f0e-9d2b-8e6f3a7c1b90",
        "hook_event_name": "UserPromptSubmit", "prompt": "Run the linter too.",
    })
    return []


async def _bash_restart(world, monkeypatch) -> list[str]:
    """Cowork restarts while a Bash card waits for an answer."""
    scope = launch(world, "build-1", harness="claude_code")
    permission_request(world, scope, "build-1", 3, **_TESTS)
    get_ask_broker(db_uri=world.db_uri).recover()
    return []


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
    "tab_restart_with_ask_open": _tab_restart_with_ask_open,
    "tab_window_allow": _tab_window_allow,
    "subagent_window_allow": _subagent_window_allow,
    "build_sign_off": _build_sign_off,
    "unrelated_tool": _unrelated_tool,
    "ask_user_expires": _ask_user_expires,
    "tab_git_push": _tab_git_push,
    "tab_git_push_hook_drops": _tab_git_push_hook_drops,
    "bash_agent_list_closes": _bash_agent_list_closes,
    "bash_prompt_closes": _bash_prompt_closes,
    "bash_restart": _bash_restart,
    "auto_other_ask": _auto_other_ask,
}


async def run_case(world: World, name: str, monkeypatch) -> CaseRun:
    results = await CASES[name](world, monkeypatch)
    return CaseRun(
        case=name, results=results, calls=world.calls,
        asks=[AskSeen(kind=row.kind, source=row.source, state=row.state, decision=row.decision,
                      answerable_in=row.answerable_in) for row in asks(world)],
        pushes=len(world.github.pushes), pushed=[repo for repo in REPOS if world.github.tip(repo)],
        posts=len(world.github.posted),
    )


#: The capture's settings: the fixture's path, and the commit the run is at.
CAPTURE_PATH_VAR = "DRAFT_PRS_BOTH_WAYS_CAPTURE"
CAPTURE_COMMIT_VAR = "DRAFT_PRS_BOTH_WAYS_COMMIT"
_captured: dict[str, CaseRun] = {}


@pytest.fixture(scope="module")
def _capture_file():
    """Write the fixture once every case ran, and nothing when one failed or was left out."""
    yield
    if _captured.keys() == CASES.keys():
        fixture = DraftPrRuns(commit=os.environ[CAPTURE_COMMIT_VAR], runs=[_captured[name] for name in CASES])
        Path(os.environ[CAPTURE_PATH_VAR]).write_text(fixture.model_dump_json(indent=1) + "\n", encoding="utf-8")


@pytest.mark.skipif(CAPTURE_PATH_VAR not in os.environ, reason=f"captures the fixture only with {CAPTURE_PATH_VAR} set")
@pytest.mark.parametrize("case", list(CASES))
async def test_capture_runs(world, monkeypatch, _capture_file, case):
    _captured[case] = await run_case(world, case, monkeypatch)
