"""``pr_create_draft`` against a fake GitHub and real Git remotes: one ask per call, or two in a Claude Code tab when
the call adds Depends-On lines that the hook's ask came without, and a push and a draft PR only on the window's Allow
once."""

import asyncio
import base64
import json
import os
import threading
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import get_args
from uuid import UUID

import pytest
from pydantic import ValidationError
from sqlmodel import Session, select

from cowork import capability_tokens
from cowork.capability_tokens import SessionScope
from cowork.coding.delivery import ProjectDeliveryService
from cowork.coding.workspace import GitRunner
from cowork.db import session as db_session
from cowork.factory import draft_prs, events
from cowork.factory.ask_answers import AskError, ReachesPeopleAnswer
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, DraftPrAgent, Harness, Proposal
from cowork.factory.credentials import HOOKS_PATH, HOOK_TOKEN_HEADER, MCP_HOOKS_PATH, MCP_PATH, MCP_TOKEN_HEADER
from cowork.factory.draft_prs import DRAFT_PR_AGENTS, DraftPrResult, draft_pr_calls
from cowork.factory.event_stream import append_event, append_in_transaction
from cowork.factory.go_records import GoAskNotNextAgent, GoPick, record_go
from cowork.factory.mcp_bridge import NO_DECISION, QUESTION_DISCONNECTED
from cowork.factory.mcp_questions import QuestionRequest
from cowork.factory.mcp_tools import PR_CREATE_DRAFT
from cowork.factory.models import (
    AskRow, FactoryBranchWorktree, FactoryEventRow, FactoryWorkItemMember, FactoryWorkItemRepositoryRow,
    FactoryWorkItemRow, FactoryWorktree,
)
from cowork.factory.schemas import AnswerHistoryQuery
from cowork.factory.sign_off_line import LINE_HARNESSES
from cowork.factory.snapshot import read_answer_history, read_factory_state
from cowork.factory.work_item_contracts import (
    Part, PullRequestRef, RepositorySelection, WorkItemCreate,
)
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.project import Project
from cowork.models.project_repository import ProjectRepository as ProjectRepositoryRow
from tests.factory import draft_pr_world
from tests.factory.draft_pr_world import (
    BRANCH, BRIDGE, CALL, RECORDED, START, TAKES, LinkedPr, Posted, Push, Refused, agent_list, answer, asks, call, git,
    hook, launch, make_pr_fix, opened, permission_request, posts, prs, short_deadline, token,
)
from tests._no_fetch import recording_server
from tests.support.git_https import git_https_remote, plant_credential_helper

world = draft_pr_world.world
ALLOW = ReachesPeopleAnswer(decision="allow_once")
DENY = ReachesPeopleAnswer(decision="deny")
AUTHOR = ("-c", "user.name=Fixture", "-c", "user.email=fixture@example.com")
#: The grant every draft PR ask carries, the call's own and a Claude Code tab hook's alike.
GRANT = {"type": "mcp_tool", "tool_name": "mcp__cowork__pr_create_draft", "command": None, "paths": [], "hosts": [],
         "arguments": [], "patch": None, "withheld": None, "program": None, "choices": []}
#: The harnesses whose call opens its own ask: Codex · MindsHub, which sends no PermissionRequest hook, and Codex · your
#: sign-in, whose hook opens no card for this tool
#: (``test_a_codex_tabs_permission_call_opens_no_card_and_the_call_opens_the_draft_pr_ask``). Both take the same path
#: today, and each runs it, so neither can drift alone.
NO_HOOK_HARNESSES = ("codex_engine", "codex_tab")


def test_a_draft_pr_ask_names_exactly_the_agents_the_tool_serves():
    assert set(get_args(DraftPrAgent)) == DRAFT_PR_AGENTS


@pytest.mark.parametrize("harness", get_args(Harness))
def test_the_tool_serves_exactly_the_harnesses_that_get_the_sign_off_line(harness):
    """Build's and Debug's Sign off opens no next agent while the tool is offered to them, and the Sign off line starts
    the turn that pushes. A harness offered the tool with no sender of that line, as Anton, whose call also carries no
    MCP request for its ask to hold, would leave the work item with no next agent."""
    for agent in DRAFT_PR_AGENTS:
        assert PR_CREATE_DRAFT.offered_to(flow_agent=agent, harness=harness, work_item_id="item") is (
            harness in LINE_HARNESSES)


def test_the_description_names_when_each_agent_calls_it():
    # Review pushes its fixes before its own sign-off, so a single "after your sign-off" would leave them unpushed.
    moments = ("Build calls it once per repository after Sign off; Debug after its Fix step and Sign off; Review after"
               " its fix plan is approved and before its Sign-off, to push its fixes to the open PR or open one where"
               " none exists.")
    assert moments in PR_CREATE_DRAFT.description
    assert "after your sign-off" not in PR_CREATE_DRAFT.description
    assert "Include test_result for this repository's changes" in PR_CREATE_DRAFT.description
    assert "If the result is unknown, omit test_result" in PR_CREATE_DRAFT.description


@pytest.mark.parametrize("harness", NO_HOOK_HARNESSES)
async def test_allow_once_pushes_the_branch_and_opens_one_draft_pr_with_exactly_one_ask(world, harness):
    scope = launch(world, "build-1", harness=harness)
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    row = await opened(world)
    shown = row.draft_pr
    assert (row.kind, row.source, row.session_id, row.answerable_in) == ("reaches_people", "mcp", "build-1", ["inbox", "tab"])
    assert row.grant == GRANT
    assert shown == {**CALL, "agent": "build"}
    assert row.summary == "Open a draft PR on acme/alpha?"
    # The window's snapshot carries what the card shows.
    card, = read_factory_state(db_uri=world.db_uri).open_asks
    assert card.model_dump(mode="json")["draft_pr"] == {**CALL, "agent": "build"}
    # Nothing reaches GitHub's branch or PR before the allow: only the reads of the repository and the branch's PRs ran.
    assert world.github.tip("alpha") is None and world.github.posted == []
    assert {(request.method, request.path) for request in world.github.requests} == {("GET", ()), ("GET", ("pulls",))}
    await answer(world, row, ALLOW)
    result = await task
    assert result == DraftPrResult(repo="acme/alpha", number=100, url="https://github.com/acme/alpha/pull/100",
                                   state="draft", merge_order=1)
    assert world.github.tip("alpha") == git("rev-parse", BRANCH, cwd=world.checkouts["alpha"])
    # Only the head reaches the remote, though the worktree also has main.
    assert world.github.refs("alpha") == [f"refs/heads/{BRANCH}"]
    assert world.github.pushes == [Push(url="https://github.com/acme/alpha", connection="work")]
    assert world.github.posted == [
        Posted(repo="alpha", title=CALL["title"], body=CALL["body"], head=BRANCH, base="main", draft=True),
    ]
    # The PR joins the work item under the calling session, and the agent's work_item_get lists it.
    assert prs(world) == [LinkedPr(repo="acme/alpha", number=100, state="draft", linked_by="branch", session_id="build-1")]
    assert (await work_item_get(world, token(scope, "build-1")))["prs"] == [
        {"repo": "acme/alpha", "number": 100, "state": "draft", "ci": "none", "merge_after": []},
    ]
    closed, = asks(world)
    assert (closed.state, closed.decision, closed.answered_in) == ("answered", "allow_once", "inbox")


@pytest.mark.parametrize("report", [
    None, {"status": "passed"}, {"status": "not_run"}, {"status": "failed", "failed_count": 2},
])
async def test_the_ask_and_its_history_keep_the_agents_report_out_of_the_published_pr(world, report):
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1"), test_result=report))
    row = await opened(world)
    expected = {**CALL, "agent": "build"}
    if report is not None:
        expected["test_result"] = report
    assert row.draft_pr == expected
    card, = read_factory_state(db_uri=world.db_uri).open_asks
    assert card.model_dump(mode="json")["draft_pr"] == expected
    await answer(world, row, ALLOW)
    assert (await task).number == 100
    assert world.github.posted == [
        Posted(repo="alpha", title=CALL["title"], body=CALL["body"], head=BRANCH, base="main", draft=True),
    ]
    history = read_answer_history(db_uri=world.db_uri, owner_user_id="owner",
                                  query=AnswerHistoryQuery(session_id="build-1"))
    saved, = history.asks
    assert saved.model_dump(mode="json")["draft_pr"] == expected


async def test_a_codex_tabs_permission_call_opens_no_card_and_the_call_opens_the_draft_pr_ask(world):
    """Codex 0.173.0's PermissionRequest hook relays an MCP tool's permission ask as a ``permission_request`` call
    (``codex_0_173_permission_mcp_tools.jsonl``), here for this tool with the recorded run's tool and input replaced.
    The cowork entry sets the tool to prompt, so the hook runs before every call. The hook decides nothing and opens no
    card, so Codex's own prompt stays in the Terminal. Yes there lets the call reach the tool, whose own draft PR ask is
    the call's one Inbox ask, and that ask's Allow once pushes."""
    scope = launch(world, "build-1", harness="codex_tab")
    mcp_token = token(scope, "build-1")
    recorded = [json.loads(line) for line in (draft_pr_world.FIXTURES / "codex_0_173_permission_mcp_tools.jsonl")
                .read_text().splitlines()]
    hook_call = next(message for message in recorded if message["method"] == "tools/call")
    hook_call["params"]["arguments"].update(tool_name="mcp__cowork__pr_create_draft", tool_input=CALL)
    response = await world.client.post(MCP_HOOKS_PATH, json=hook_call, headers={
        MCP_TOKEN_HEADER: mcp_token, "X-Cowork-MCP-Client": BRIDGE,
    })
    assert response.status_code == 200, response.text
    assert response.json()["result"] == NO_DECISION
    assert asks(world) == []
    task = asyncio.create_task(call(world, mcp_token))
    row = await opened(world)
    assert (row.kind, row.source, row.grant, row.answerable_in) == ("reaches_people", "mcp", GRANT, ["inbox", "tab"])
    await answer(world, row, ALLOW)
    result = await task
    assert result.number == 100 and world.github.tip("alpha") is not None and len(world.github.pushes) == 1
    closed, = asks(world)
    assert (closed.ask_id, closed.state, closed.decision) == (row.ask_id, "answered", "allow_once")


async def work_item_get(world, mcp_token: str) -> dict:
    """The agent's own read of its work item, through the MCP route."""
    response = await world.client.post(MCP_PATH, headers={MCP_TOKEN_HEADER: mcp_token}, json={
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "work_item_get", "arguments": {"work_item_id": world.item_id}},
    })
    result = response.json()["result"]
    assert not result["isError"], result
    return json.loads(result["content"][0]["text"])


@pytest.mark.parametrize("harness", NO_HOOK_HARNESSES)
async def test_deny_returns_ask_denied_and_reaches_no_github_write(world, harness):
    scope = launch(world, "build-1", harness=harness)
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), DENY)
    assert await task == Refused("ask_denied")
    assert world.github.tip("alpha") is None and world.github.posted == [] and world.github.pushes == []
    assert {request.method for request in world.github.requests} == {"GET"}
    closed, = asks(world)
    assert (closed.state, closed.decision) == ("answered", "deny")


def new_line(world) -> tuple[str, str, dict]:
    """The work item's one Inbox New entry: its key, line code and values."""
    entry, = read_factory_state(db_uri=world.db_uri, owner_user_id="owner").unread
    return entry.entry_key, entry.unread_reason, entry.unread_params.model_dump(exclude_defaults=True)


async def test_the_calls_own_ask_marks_its_work_item_new_with_the_branch_and_the_repository(world):
    """The window words the line from the branch and the repository, never from the card's English question."""
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    row = await opened(world)
    assert new_line(world) == (world.item_id, "ask.draft_pr",
                               {"agent": "build", "target": BRANCH, "repo": "acme/alpha"})
    await answer(world, row, DENY)
    assert await task == Refused("ask_denied")


async def test_the_answer_takes_only_allow_once_or_deny_with_no_note(world):
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    row = await opened(world)
    for body in ({"decision": "send_back", "note": None}, {"decision": "allow_once", "note": "ship it"},
                 {"decision": "allow"}, {"decision": "allow_once", "note": None, "remember": True}):
        with pytest.raises(AskError):
            await answer(world, row, body)
        assert asks(world)[0].state == "open"
    with pytest.raises(AskError) as missing:
        await asyncio.to_thread(get_ask_broker(db_uri=world.db_uri).answer, ask_id=row.ask_id,
                                body=ALLOW.model_dump(mode="json"))
    assert missing.value.status_code == 401
    await answer(world, row, DENY)
    assert await task == Refused("ask_denied")


async def test_a_repeat_call_and_reviews_call_return_the_open_pr_build_opened(world):
    build = launch(world, "build-1")
    first = asyncio.create_task(call(world, token(build, "build-1")))
    await answer(world, await opened(world), ALLOW)
    opened_pr = await first
    assert not opened_pr.existing and opened_pr.note is None
    # The open PR keeps its own title and body, and the result tells the agent so, in a field and in words.
    pr = opened_pr.model_copy(update={
        "existing": True, "note": "returned the open draft PR #100; its title and body stay as they were",
    })
    again = asyncio.create_task(call(world, token(build, "build-1"), title="A newer title", body="A newer body."))
    await answer(world, await opened(world), ALLOW)
    assert await again == pr
    # Build hands the branch to Review, which pushes its fixes and gets Build's PR back.
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.com", "commit", "--quiet", "--allow-empty",
        "-m", "Review's fix", cwd=world.checkouts["alpha"])
    review = launch(world, "review-1", flow_agent="review")
    task = asyncio.create_task(call(world, token(review, "review-1")))
    row = await opened(world)
    # The ask names the PR the push updates, in place of a draft PR that wouldn't open.
    assert row.draft_pr == {**CALL, "agent": "review", "open_pr": 100}
    assert row.summary == "Push to acme/alpha#100?"
    await answer(world, row, ALLOW)
    assert await task == pr
    assert posts(world) == ["alpha"]
    assert world.github.tip("alpha") == git("rev-parse", BRANCH, cwd=world.checkouts["alpha"])
    assert len(asks(world)) == 3


async def test_a_pr_that_closes_while_its_push_ask_is_open_opens_no_other_pr(world):
    # The card showed no title or body, so the allow can't publish them in a new PR.
    world.github.open(repo="alpha", at=START + timedelta(minutes=5))
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    row = await opened(world)
    assert row.draft_pr["open_pr"] == 100
    world.github.close("alpha", 100)
    await answer(world, row, ALLOW)
    assert await task == Refused(
        f"pr_closed: the push of {BRANCH} landed, but acme/alpha#100 closed while the ask was open, so no PR is open."
        " Call the tool again to ask for a new draft PR")
    assert posts(world) == [] and prs(world) == []
    closed, = asks(world)
    assert closed.draft_pr["failure"] == {
        "missing": None,
        "reason": "The push landed, but acme/alpha#100 closed while the ask was open, so no PR is open.",
    }
    again = asyncio.create_task(call(world, token(scope, "build-1")))
    row = await opened(world)
    assert row.summary == "Open a draft PR on acme/alpha?" and "open_pr" not in row.draft_pr
    await answer(world, row, ALLOW)
    assert (await again).number == 101


async def test_an_unread_pr_list_asks_with_the_title_and_the_body(world):
    # GitHub's list may hold an open PR, so the ask shows everything an allow could publish.
    world.github.open(repo="alpha", at=START + timedelta(minutes=5))
    world.github.denied_reads["alpha"] = (503, "Unavailable")
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    row = await opened(world)
    assert row.draft_pr == {**CALL, "agent": "build"}
    assert row.summary == "Open a draft PR on acme/alpha?"
    world.github.denied_reads.clear()
    await answer(world, row, ALLOW)
    assert ((result := await task).number, result.existing) == (100, True)
    assert posts(world) == []


async def test_a_closed_pr_on_the_branch_gets_a_new_draft(world):
    world.github.open(repo="alpha", closed=True, at=START + timedelta(minutes=5))
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), ALLOW)
    assert (await task).number == 101
    assert posts(world) == ["alpha"]


async def test_the_tools_own_pr_closes_and_the_next_call_opens_a_new_draft(world):
    scope = launch(world, "build-1")
    first = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), ALLOW)
    assert (await first).number == 100
    world.github.close("alpha", 100)
    again = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), ALLOW)
    result = await again
    assert (result.number, result.existing) == (101, False)
    assert posts(world) == ["alpha", "alpha"]
    assert LinkedPr(repo="acme/alpha", number=101, state="draft", linked_by="branch", session_id="build-1") in prs(world)


async def test_an_open_pr_from_before_the_branch_that_the_item_doesnt_link_isnt_its_pr(world):
    # It belongs to an earlier branch of the same name, and GitHub allows no second open PR on the same head and
    # base, so the call says why GitHub refused.
    world.github.open(repo="alpha", at=START - timedelta(days=2))
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), ALLOW)
    assert await task == Refused(f"pr_refused: Validation Failed: A pull request already exists for acme:{BRANCH}.")
    assert posts(world) == ["alpha"] and prs(world) == []


async def test_fix_my_prs_review_pushes_to_the_users_pr_from_before_the_branch(world):
    make_pr_fix(world)
    world.github.open(repo="alpha", draft=False, at=START - timedelta(days=1))
    scope = launch(world, "review-1", flow_agent="review")
    task = asyncio.create_task(call(world, token(scope, "review-1")))
    await answer(world, await opened(world), ALLOW)
    assert await task == DraftPrResult(
        repo="acme/alpha", number=100, url="https://github.com/acme/alpha/pull/100", state="open", merge_order=1,
        existing=True, note="returned the open PR #100; its title and body stay as they were",
    )
    assert posts(world) == [] and world.github.tip("alpha") is not None
    assert prs(world) == [LinkedPr(repo="acme/alpha", number=100, state="open", linked_by="branch", session_id="review-1")]


async def test_fix_my_prs_review_pushes_to_a_pr_another_work_item_records_and_returns_it(world):
    # An earlier work item's Build opened acme/alpha#100 with the Project's connection and still records it.
    other = create_work_item(
        db_uri=world.db_uri, owner_user_id="owner", project_id=world.project_id,
        item=WorkItemCreate(title="The earlier Build", repositories=[RepositorySelection(resource_id="alpha")]),
    )
    link = PullRequestRef(repo="acme/alpha", number=100, branch="other", session_id="build-0", linked_by="branch",
                          merge_after=[], state="open", ci="none")
    with write_transaction(db_uri=world.db_uri) as db:
        db.get(FactoryWorkItemRow, other.id).prs = [link.model_dump(mode="json")]
    make_pr_fix(world)
    world.github.open(repo="alpha", draft=False, at=START - timedelta(days=1))
    scope = launch(world, "review-1", flow_agent="review")
    task = asyncio.create_task(call(world, token(scope, "review-1")))
    await answer(world, await opened(world), ALLOW)
    assert await task == DraftPrResult(
        repo="acme/alpha", number=100, url="https://github.com/acme/alpha/pull/100", state="open", merge_order=1,
        existing=True, note=("returned the open PR #100; its title and body stay as they were; it stays linked to the"
                             " work item that recorded it"),
    )
    assert posts(world) == [] and world.github.tip("alpha") == git("rev-parse", BRANCH, cwd=world.checkouts["alpha"])
    assert prs(world) == []


async def test_a_pr_the_work_item_links_counts_whatever_its_age(world):
    scope = launch(world, "build-1")
    first = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), ALLOW)
    assert (await first).number == 100
    # The branch is made again after the PR opened, which leaves the PR the work item's own.
    with write_transaction(db_uri=world.db_uri) as db:
        for row in db.exec(select(FactoryWorkItemRepositoryRow).where(
            FactoryWorkItemRepositoryRow.work_item_id == world.item_id,
        )):
            row.branch_created_at = datetime.now(UTC) + timedelta(minutes=1)
    again = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), ALLOW)
    assert ((result := await again).number, result.existing) == (100, True)
    assert posts(world) == ["alpha"]


async def test_a_call_that_loses_the_race_to_open_the_branchs_pr_returns_the_one_another_call_opened(world):
    # Another call opens the branch's PR after this call read the branch and before its own POST.
    world.github.before_post = lambda: world.github.open(repo="alpha")
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), ALLOW)
    assert await task == DraftPrResult(
        repo="acme/alpha", number=100, url="https://github.com/acme/alpha/pull/100", state="draft", merge_order=1,
        existing=True, note="returned the open draft PR #100; its title and body stay as they were",
    )
    assert posts(world) == ["alpha"] and [pr.number for pr in world.github.pulls] == [100]
    assert prs(world) == [LinkedPr(repo="acme/alpha", number=100, state="draft", linked_by="branch", session_id="build-1")]


async def test_an_open_pr_that_isnt_a_draft_comes_back_as_it_is(world):
    world.github.open(repo="alpha", draft=False, at=START + timedelta(minutes=5))
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), ALLOW)
    assert await task == DraftPrResult(
        repo="acme/alpha", number=100, url="https://github.com/acme/alpha/pull/100", state="open", merge_order=1,
        existing=True, note="returned the open PR #100; its title and body stay as they were",
    )
    assert posts(world) == []


@pytest.mark.parametrize(("body", "tail"), [
    (CALL["body"], "\n\nDepends-On: https://github.com/acme/alpha/pull/100"),
    # The caller's body reaches GitHub as written, its trailing whitespace too.
    ("Retries the sync job.\n\n", "\n\nDepends-On: https://github.com/acme/alpha/pull/100"),
    ("", "Depends-On: https://github.com/acme/alpha/pull/100"),
])
async def test_merge_after_writes_depends_on_only_between_public_repositories(world, body, tail):
    scope = launch(world, "build-1")
    mcp = token(scope, "build-1")
    first = asyncio.create_task(call(world, mcp))
    await answer(world, await opened(world), ALLOW)
    alpha = await first
    second = asyncio.create_task(call(world, mcp, repo="acme/beta", body=body, merge_after=["acme/alpha#100"]))
    row = await opened(world)
    assert row.draft_pr == {**CALL, "repo": "acme/beta", "body": body, "merge_after": ["acme/alpha#100"],
                            "agent": "build", "published_body_tail": tail}
    # The card shows the lines Cowork adds, as the window's snapshot carries them, before anything reaches GitHub.
    card, = read_factory_state(db_uri=world.db_uri).open_asks
    assert card.model_dump(mode="json")["draft_pr"]["published_body_tail"] == tail
    assert world.github.tip("beta") is None
    await answer(world, row, ALLOW)
    assert (await second).merge_order == 2
    assert world.github.posted[-1].body == body + tail
    assert tail.endswith(f"Depends-On: {alpha.url}")
    # The work item stores the order the call named, beside the link.
    assert sorted(prs(world)) == [
        LinkedPr(repo="acme/alpha", number=100, state="draft", linked_by="branch", session_id="build-1"),
        LinkedPr(repo="acme/beta", number=101, state="draft", linked_by="branch", session_id="build-1",
                 merge_after=("acme/alpha#100",)),
    ]


async def test_a_later_call_that_names_no_merge_after_keeps_the_stored_order(world):
    scope = launch(world, "build-1")
    mcp = token(scope, "build-1")
    first = asyncio.create_task(call(world, mcp))
    await answer(world, await opened(world), ALLOW)
    await first
    second = asyncio.create_task(call(world, mcp, repo="acme/beta", merge_after=["acme/alpha#100"]))
    await answer(world, await opened(world), ALLOW)
    assert (await second).merge_order == 2
    # Review pushes its fixes to acme/beta's PR and names no order, so the PR keeps the one Build stored.
    review = launch(world, "review-1", flow_agent="review")
    third = asyncio.create_task(call(world, token(review, "review-1"), repo="acme/beta"))
    await answer(world, await opened(world), ALLOW)
    assert ((result := await third).number, result.existing, result.merge_order) == (101, True, 2)
    assert LinkedPr(repo="acme/beta", number=101, state="draft", linked_by="branch", session_id="build-1",
                    merge_after=("acme/alpha#100",)) in prs(world)


async def test_merge_after_names_each_pr_once_as_the_work_item_lists_it(world):
    scope = launch(world, "build-1")
    first = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), ALLOW)
    await first
    for merge_after, refusal in (
        (["acme/alpha#100", "acme/alpha#100"], "invalid_argument: merge_after names 'acme/alpha#100' twice"),
        (["Acme/Alpha#100"], "invalid_argument: merge_after names 'Acme/Alpha#100'; write it as acme/alpha#100"),
    ):
        assert await call(world, token(scope, "build-1"), repo="acme/beta", merge_after=merge_after) == Refused(refusal)
    assert len(asks(world)) == 1 and posts(world) == ["alpha"]


async def test_review_opening_a_repositorys_first_pr_links_it_to_review(world):
    build = launch(world, "build-1")
    first = asyncio.create_task(call(world, token(build, "build-1")))
    await answer(world, await opened(world), ALLOW)
    await first
    review = launch(world, "review-1", flow_agent="review")
    task = asyncio.create_task(call(world, token(review, "review-1"), repo="acme/beta"))
    await answer(world, await opened(world), ALLOW)
    assert ((result := await task).number, result.existing) == (101, False)
    assert sorted(prs(world)) == [
        LinkedPr(repo="acme/alpha", number=100, state="draft", linked_by="branch", session_id="build-1"),
        LinkedPr(repo="acme/beta", number=101, state="draft", linked_by="branch", session_id="review-1"),
    ]


async def test_the_pr_joins_the_calling_session_when_githubs_clock_reads_before_its_start(world):
    # GitHub's time for the new PR reads before the agent started, as when the sidecar's clock runs ahead.
    world.github.opens_at = START - timedelta(minutes=1)
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), ALLOW)
    assert (await task).number == 100
    assert prs(world) == [LinkedPr(repo="acme/alpha", number=100, state="draft", linked_by="branch", session_id="build-1")]


async def test_a_pr_that_cant_join_the_work_item_is_an_error_that_names_it(world):
    # Another of the user's work items links acme/alpha#100, the number GitHub gives the new PR.
    other = create_work_item(
        db_uri=world.db_uri, owner_user_id="owner", project_id=world.project_id,
        item=WorkItemCreate(title="Another item", repositories=[RepositorySelection(resource_id="alpha")]),
    )
    link = PullRequestRef(repo="acme/alpha", number=100, branch="other", session_id="other-1", linked_by="user",
                          merge_after=[], state="open", ci="none")
    with write_transaction(db_uri=world.db_uri) as db:
        db.get(FactoryWorkItemRow, other.id).prs = [link.model_dump(mode="json")]
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), ALLOW)
    assert await task == Refused(
        "pr_unlinked: the push landed and acme/alpha#100 is open, but Cowork couldn't link it to the work item",
    )
    assert prs(world) == []


@pytest.mark.parametrize(("private", "unreadable"), [
    # The PR it depends on is private, so a public PR can't link it.
    ({"alpha"}, set()),
    # This PR's repository is private, or GitHub can't read its visibility, so it names no other repository.
    ({"beta"}, set()),
    (set(), {"beta"}),
])
async def test_merge_after_writes_no_depends_on_line_unless_both_repositories_read_public(world, private, unreadable):
    for name in private:
        world.github.private[name] = True
    world.github.unreadable |= unreadable
    scope = launch(world, "build-1")
    first = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), ALLOW)
    await first
    second = asyncio.create_task(call(world, token(scope, "build-1"), repo="acme/beta", merge_after=["acme/alpha#100"]))
    row = await opened(world)
    # With no line to add, the card carries no tail.
    assert "published_body_tail" not in row.draft_pr
    await answer(world, row, ALLOW)
    assert (await second).merge_order == 2
    assert world.github.posted[-1] == Posted(repo="beta", title=CALL["title"], body=CALL["body"], head=BRANCH,
                                             base="main", draft=True)


async def test_merge_after_may_not_name_a_pr_of_the_same_repository(world):
    scope = launch(world, "build-1")
    first = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), ALLOW)
    await first
    assert prs(world) == [LinkedPr(repo="acme/alpha", number=100, state="draft", linked_by="branch", session_id="build-1")]
    refused = await call(world, token(scope, "build-1"), merge_after=["acme/alpha#100"])
    assert refused == Refused(
        "invalid_argument: merge_after names 'acme/alpha#100', which isn't another of the work item's PRs",
    )
    assert len(asks(world)) == 1


@pytest.mark.parametrize(("private", "unreadable", "repo", "arguments", "refused"), [
    # A public PR can't name the work item's private repository, in its body or its title, or in a URL.
    ({"beta"}, set(), "acme/alpha", {"body": "Pairs with acme/beta."}, True),
    ({"beta"}, set(), "acme/alpha", {"title": "Pair with acme/beta", "body": "Retries the sync job."}, True),
    ({"beta"}, set(), "acme/alpha", {"body": "See https://github.com/ACME/beta/pull/3"}, True),
    ({"beta"}, set(), "acme/alpha", {"title": "Clone https://github.com/acme/beta.git"}, True),
    ({"beta"}, set(), "acme/alpha", {"body": "See acme/beta.wiki and acme/beta.wiki.git"}, True),
    ({"beta"}, set(), "acme/alpha", {"body": "Pairs with acme/beta-tools and acme/beta.md"}, False),
    # GitHub shows each of these as the name: an HTML entity, a zero-width space, an encoded slash, a fullwidth
    # slash, a Markdown escape, an HTML comment, an HTML tag, Markdown's emphasis, strikethrough, code span and link,
    # a variation selector and a combining grapheme joiner.
    ({"beta"}, set(), "acme/alpha", {"body": "Pairs with acme&#47;beta."}, True),
    ({"beta"}, set(), "acme/alpha", {"title": "Pair with acme/​beta"}, True),
    ({"beta"}, set(), "acme/alpha", {"body": "See https://github.com/acme%2Fbeta"}, True),
    ({"beta"}, set(), "acme/alpha", {"body": "Pairs with acme／beta."}, True),
    ({"beta"}, set(), "acme/alpha", {"body": "Pairs with acme\\/beta."}, True),
    ({"beta"}, set(), "acme/alpha", {"body": "Pairs with acme/<!-- -->beta."}, True),
    ({"beta"}, set(), "acme/alpha", {"body": "Pairs with acme/<b></b>beta."}, True),
    ({"beta"}, set(), "acme/alpha", {"body": "Pairs with *acme/beta*."}, True),
    ({"beta"}, set(), "acme/alpha", {"body": "Pairs with acme/**beta**."}, True),
    ({"beta"}, set(), "acme/alpha", {"body": "Pairs with acme/b**e**ta."}, True),
    ({"beta"}, set(), "acme/alpha", {"body": "Pairs with acme/b*e*ta."}, True),
    ({"beta"}, set(), "acme/alpha", {"body": "Pairs with _acme/beta_."}, True),
    ({"beta"}, set(), "acme/alpha", {"body": "Pairs with __acme/beta__."}, True),
    ({"beta"}, set(), "acme/alpha", {"body": "Pairs with acme/_beta_."}, True),
    ({"beta"}, set(), "acme/alpha", {"title": "Pair with acme/~~beta~~"}, True),
    ({"beta"}, set(), "acme/alpha", {"body": "Pairs with acme/`beta`."}, True),
    ({"beta"}, set(), "acme/alpha", {"body": "Pairs with acme/[beta](https://example.com)."}, True),
    ({"beta"}, set(), "acme/alpha", {"body": "Pairs with acme/b\ufe0feta."}, True),
    ({"beta"}, set(), "acme/alpha", {"body": "Pairs with acme/b\u034feta."}, True),
    # A name that only starts with the private one's stays free with Markdown's marks dropped too.
    ({"beta"}, set(), "acme/alpha", {"body": "Pairs with acme/beta_v2 and acme/beta_tools."}, False),
    # A repository whose visibility GitHub can't read counts as private.
    (set(), {"beta"}, "acme/alpha", {"body": "Pairs with acme/beta."}, True),
    # A private PR may name anything, even another private repository, and a public one may name another public
    # repository.
    ({"beta"}, set(), "acme/beta", {"body": "Pairs with acme/alpha."}, False),
    ({"alpha", "beta"}, set(), "acme/beta", {"body": "Pairs with acme/alpha."}, False),
    (set(), set(), "acme/alpha", {"title": "Pair with acme/beta", "body": "Pairs with acme/beta."}, False),
])
async def test_a_public_pr_may_not_name_a_private_repository(world, private, unreadable, repo, arguments, refused):
    for name in private:
        world.github.private[name] = True
    world.github.unreadable |= unreadable
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1"), repo=repo, **arguments))
    if refused:
        name = next(iter(private | unreadable))
        assert await task == Refused(
            f"invalid_argument: a public PR's title and body can't name the private repository acme/{name}",
        )
        assert asks(world) == []
    else:
        await answer(world, await opened(world), DENY)
        assert await task == Refused("ask_denied")


@pytest.mark.parametrize(("text", "named"), [
    # A repository's name can hold "_", which a mark next to it or inside it can't hide.
    ("Pairs with acme/**my_repo**.", True),
    ("Pairs with acme/my_**repo**.", True),
    ("Pairs with acme/my\u200b_repo.", True),
    ("Pairs with acme/my&#95;repo.", True),
    ("Pairs with acme/my_repo_v2 and acme/my-repo.", False),
])
def test_the_private_name_check_reads_a_name_that_holds_an_underscore(text, named):
    assert draft_prs._Readings.of(title="", body=text).name(repo="acme/my_repo") is named


@pytest.mark.parametrize("body", [
    "Adds a retry to the **sync job** and a test in `tests/test_sync.py`.",
    "Fixes #12. See [the design](https://github.com/acme/alpha/issues/12).",
    "Pairs with acme/alpha#100 and acme/gamma.",
    "Renames `beta_tools` to `beta_utils` in acme/alpha.",
    "Bumps ~~v1~~ to v2 in acme/alpha's `pyproject.toml`.",
    "Uses __init__.py and *args in acme/alpha/src/retry.py.",
    "Mentions the beta flag and the acme_beta setting.",
    "Keeps the emoji \u2764\ufe0f in the summary.",
    "Snake case: acme/alpha_service and acme/my_repo_v2.",
    "Table | col_a | col_b |",
])
def test_an_everyday_body_names_no_private_repository(body):
    readings = draft_prs._Readings.of(title="Add retry to the sync job", body=body)
    assert not readings.name(repo="acme/beta") and not readings.name(repo="acme/my_repo")


#: A merge_after number with more digits than any PR has.
LONG_REF = "acme/beta#" + "9" * 5000


@pytest.mark.parametrize(("arguments", "refusal"), [
    ({"repo": "acme/gamma"}, "unknown_repository"),
    # The card shows the repository as the PR opens on it.
    ({"repo": "Acme/Alpha"}, "invalid_argument: repo is acme/alpha"),
    ({"head": "main"}, f"invalid_argument: head must be the work item's branch, {BRANCH}"),
    ({"base": "develop"}, "invalid_argument: base must be acme/alpha's base branch, main"),
    ({"merge_after": ["acme/beta#7"]}, "invalid_argument: merge_after names 'acme/beta#7', which isn't another of the work item's PRs"),
    ({"merge_after": ["acme/alpha#100"]}, "invalid_argument: merge_after names 'acme/alpha#100', which isn't another of the work item's PRs"),
    pytest.param({"merge_after": [LONG_REF]},
                 f"invalid_argument: merge_after names {LONG_REF!r}, which isn't another of the work item's PRs",
                 id="merge_after-long-number"),
    # Only Cowork writes a Depends-On line, from merge_after.
    ({"body": "Retries the sync job.\n\n  depends-on: https://github.com/acme/other/pull/1"}, "invalid_argument: leave Depends-On lines out; Cowork writes them from merge_after"),
    ({"title": "Depends-On: acme/other#1"}, "invalid_argument: leave Depends-On lines out; Cowork writes them from merge_after"),
    ({"body": "Log in with password: hunter2"}, "invalid_argument: Cowork can't show the title and body in full. Leave credential-shaped name: value or name=value text out of them."),
    ({"title": ""}, f"invalid_argument: title: String should have at least 1 character.{TAKES}"),
    ({"title": " \n\t"}, f"invalid_argument: title: the title is blank.{TAKES}"),
    # GitHub takes a title of at most 256 characters.
    ({"title": "x" * 257}, f"invalid_argument: title: String should have at most 256 characters.{TAKES}"),
    ({"merge_after": "acme/beta#7"}, f"invalid_argument: merge_after: Input should be a valid list.{TAKES}"),
    ({"draft": False}, f"invalid_argument: no field draft.{TAKES}"),
    # A field the agent misnamed names the one the tool takes, so the agent can retry without asking anyone.
    pytest.param({"head": None, "branch": BRANCH}, f"invalid_argument: head is missing; no field branch (use head).{TAKES}",
                 id="branch-for-head"),
    # A name that isn't a short identifier is the caller's own text, which the refusal leaves out.
    pytest.param({"<b>x</b>": 1}, f"invalid_argument: an unknown field.{TAKES}", id="odd-field-name"),
])
async def test_a_call_the_tool_cant_carry_out_is_refused_before_any_ask(world, arguments, refusal):
    world.github.open(repo="alpha")
    scope = launch(world, "build-1")
    left_out = tuple(name for name, value in arguments.items() if value is None)
    sent = {name: value for name, value in arguments.items() if value is not None}
    assert await call(world, token(scope, "build-1"), leave_out=left_out, **sent) == Refused(refusal)
    assert asks(world) == [] and world.github.posted == [] and world.github.pushes == []


@pytest.mark.parametrize("report", [
    "passed", {}, {"status": "unrecognized input"}, {"status": "not_run", "failed_count": 1},
    {"status": "passed", "failed_count": None}, {"status": "passed", "extra": True}, {"status": "failed"},
    *({"status": "failed", "failed_count": count} for count in (None, 0, -1, True, 1.0, "2", 2**53)),
])
def test_an_invalid_test_result_names_its_fields_without_echoing_the_input(report):
    with pytest.raises(ValidationError) as caught:
        draft_prs.DraftPrInput.model_validate({**CALL, "test_result": report})
    assert draft_prs.input_refusal(error=caught.value) == (
        "invalid_argument: test_result needs status passed, not_run or failed. For failed, include a positive integer"
        f" failed_count. Otherwise omit failed_count.{TAKES}"
    )


async def test_empty_arguments_and_a_missing_failure_count_open_no_ask_in_the_hook_or_the_tool(world):
    scope = launch(world, "build-1", harness="claude_code")
    for seconds, fields, reason in (
        (3, {}, "repo is missing; head is missing; base is missing; title is missing; body is missing"),
        (5, {**CALL, "test_result": {"status": "failed"}},
         "test_result needs status passed, not_run or failed. For failed, include a positive integer failed_count."
         " Otherwise omit failed_count"),
    ):
        message = f"invalid_argument: {reason}.{TAKES}"
        _, wait = permission_request(world, scope, "build-1", seconds, tool_input=fields)
        async with asyncio.timeout(5):
            assert (await wait.wait()).body()["hookSpecificOutput"]["decision"] == {"behavior": "deny", "message": message}
            await wait.disconnect()
            refused = await call(world, token(scope, "build-1"), leave_out=tuple(CALL.keys() - fields.keys()), **fields)
        assert refused == Refused(message)
        assert asks(world) == [] and world.github.pushes == []


@pytest.mark.parametrize("flow_agent", ["start_work", "answer", "pr_review", "coordinator"])
async def test_only_build_debug_and_review_may_call_it(world, flow_agent):
    scope = launch(world, f"{flow_agent}-1", flow_agent=flow_agent, hold=False)
    assert await call(world, token(scope, f"{flow_agent}-1")) == Refused("wrong_agent")
    assert asks(world) == []


async def test_debug_on_a_debug_work_item_pushes_and_opens_its_draft_pr(world):
    with write_transaction(db_uri=world.db_uri) as db:
        row = db.get(FactoryWorkItemRow, world.item_id)
        row.work_kind, row.flow_step = "debug", "debug"
    scope = launch(world, "debug-1", flow_agent="debug")
    task = asyncio.create_task(call(world, token(scope, "debug-1")))
    row = await opened(world)
    assert (row.session_id, row.draft_pr) == ("debug-1", {**CALL, "agent": "debug"})
    await answer(world, row, ALLOW)
    assert await task == DraftPrResult(repo="acme/alpha", number=100, url="https://github.com/acme/alpha/pull/100",
                                       state="draft", merge_order=1)
    assert world.github.tip("alpha") == git("rev-parse", BRANCH, cwd=world.checkouts["alpha"])
    assert posts(world) == ["alpha"]
    assert prs(world) == [LinkedPr(repo="acme/alpha", number=100, state="draft", linked_by="branch", session_id="debug-1")]


async def test_a_part_and_an_agent_without_the_branch_are_refused(world):
    scope = launch(world, "part-1", hold=False)
    refused = Refused(f"invalid_argument: you hold no worktree of acme/alpha on {BRANCH}")
    assert await call(world, token(scope, "part-1")) == refused
    part = Part(label="a", behavior="Retry the sync job", repository_ids=["alpha"], low_hours=1, high_hours=2,
                session_id="part-1", state="running")
    with write_transaction(db_uri=world.db_uri) as db:
        db.get(FactoryWorkItemRow, world.item_id).parts = [part.model_dump(mode="json")]
    assert await call(world, token(scope, "part-1")) == Refused("wrong_agent")
    assert asks(world) == []


async def test_a_session_the_go_launched_as_a_part_is_refused_though_it_holds_the_branch(world):
    # The go that launched part-2 names part b, and the work item's parts don't list part-2's session.
    get_ask_broker(db_uri=world.db_uri).open(
        ask=Ask(ask_id="go-part-b", kind="next_agent", summary="Build part b", answerable_in=["inbox"],
                work_item_id=world.item_id, proposal=Proposal(
                    flow_agent="build", work_item_id=world.item_id, start_line="Build part b", harness="codex_engine",
                    working_folder="/tmp/work", part_label="b",
                )),
        user_id="owner", project_id=world.project_id, source="sidecar",
    )
    with write_transaction(db_uri=world.db_uri) as db:
        db.get(AskRow, "go-part-b").launch_session_id = "part-2"
    scope = launch(world, "part-2")
    assert await call(world, token(scope, "part-2")) == Refused("wrong_agent")
    assert [row.ask_id for row in asks(world)] == ["go-part-b"] and world.github.pushes == []


async def test_push_failed_in_one_of_two_repositories_leaves_the_other_pr(world):
    scope = launch(world, "build-1")
    mcp = token(scope, "build-1")
    first = asyncio.create_task(call(world, mcp))
    await answer(world, await opened(world), ALLOW)
    await first
    git("update-ref", "-d", f"refs/heads/{BRANCH}", cwd=world.checkouts["beta"])
    second = asyncio.create_task(call(world, mcp, repo="acme/beta"))
    await answer(world, await opened(world), ALLOW)
    assert await second == Refused(f"push_failed: {BRANCH} has no commit in your worktree")
    # The remote refuses the push, as a branch rule does.
    hook = world.github.remotes["beta"] / "hooks" / "pre-receive"
    hook.write_text("#!/bin/sh\necho 'policy: denied' >&2\nexit 1\n", encoding="utf-8", newline="\n")
    hook.chmod(0o755)
    git(*AUTHOR, "commit", "--quiet", "--allow-empty", "-m", "Retry the sync job in beta", cwd=world.checkouts["beta"])
    third = asyncio.create_task(call(world, mcp, repo="acme/beta"))
    await answer(world, await opened(world), ALLOW)
    refused = (await third).text
    assert refused.startswith("push_failed: ") and "policy: denied" in refused and "[remote rejected]" in refused
    # The push ran with the connection's Git environment, and Git's message carries none of its token.
    assert "work-fixture" not in refused and base64.b64encode(b"x-access-token:work-fixture").decode() not in refused
    assert world.github.tip("beta") is None
    assert posts(world) == ["alpha"] and prs(world) == [
        LinkedPr(repo="acme/alpha", number=100, state="draft", linked_by="branch", session_id="build-1"),
    ]


async def test_github_refusing_the_draft_pr_returns_githubs_reason(world):
    world.github.refused["alpha"] = f"No commits between main and {BRANCH}"
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), ALLOW)
    assert await task == Refused(f"pr_refused: Validation Failed: No commits between main and {BRANCH}")
    assert prs(world) == []
    # The call read the branch's open PRs before its ask, after its push and once more after the refusal.
    assert [request.method for request in world.github.requests if request.path] == ["GET", "GET", "POST", "GET"]


async def test_a_branch_that_tracks_files_with_git_lfs_is_never_pushed(world):
    checkout = world.checkouts["alpha"]
    (checkout / ".gitattributes").write_text("*.bin filter=lfs diff=lfs merge=lfs -text\n", encoding="utf-8")
    git("add", ".gitattributes", cwd=checkout)
    git(*AUTHOR, "commit", "--quiet", "-m", "Track binaries with Git LFS", cwd=checkout)
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), ALLOW)
    # The agent hears that the push is the user's, never the push itself as a next step.
    assert await task == Refused(
        "push_failed: acme/alpha uses Git LFS, which Cowork can't push. Keep the commits local and tell the user;"
        " don't push it yourself."
    )
    assert world.github.tip("alpha") is None and world.github.posted == [] and prs(world) == []


async def test_a_worktree_gone_from_disk_is_refused_and_a_retry_asks_again(world):
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3)
    hook_ask, = asks(world)
    await answer(world, hook_ask, ALLOW)
    assert (await wait.wait()).body()["hookSpecificOutput"]["decision"] == {"behavior": "allow"}
    alpha = world.checkouts["alpha"]
    away = alpha.with_name("alpha-away")
    alpha.rename(away)
    try:
        refused = await call(world, token(scope, "build-1"))
    finally:
        away.rename(alpha)
    assert refused == Refused(
        f"invalid_argument: your worktree of acme/alpha on {BRANCH} can't be read: Choose an available local folder",
    )
    spent, = asks(world)
    assert (spent.state, spent.decision) == ("answered", "allow_once")
    # The refused call spent the window's allow, so the same call again opens a new ask.
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    own = await own_ask(world)
    assert own.ask_id != hook_ask.ask_id and world.github.pushes == []
    await answer(world, own, DENY)
    assert await task == Refused("ask_denied")
    assert world.github.pushes == []


async def test_a_worktree_gone_from_disk_after_the_allow_is_a_push_failure(world):
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    row = await opened(world)
    alpha = world.checkouts["alpha"]
    away = alpha.with_name("alpha-away")
    alpha.rename(away)
    try:
        await answer(world, row, ALLOW)
        assert await task == Refused("push_failed: Choose an available local folder")
    finally:
        away.rename(alpha)
    assert world.github.pushes == [] and world.github.tip("alpha") is None


async def test_a_commit_while_the_ask_is_open_is_never_pushed(world):
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    row = await opened(world)
    git(*AUTHOR, "commit", "--quiet", "--allow-empty", "-m", "One more change", cwd=world.checkouts["alpha"])
    await answer(world, row, ALLOW)
    assert await task == Refused(f"push_failed: {BRANCH} moved while the ask was open")
    assert world.github.tip("alpha") is None and world.github.posted == [] and prs(world) == []


def move_to_another_connection(world, session_id):
    with Session(db_session.get_engine(world.db_uri)) as session:
        project = session.get(Project, UUID(world.project_id))
        project.code_connections = [{"provider": "github", "name": name} for name in ("work", "personal")]
        row = session.exec(select(ProjectRepositoryRow).where(
            ProjectRepositoryRow.project_id == project.id, ProjectRepositoryRow.resource_id == "alpha",
        )).one()
        row.resource = {**row.resource, "connector_name": "personal"}
        session.commit()


def hand_the_branch_on(world, session_id, *, to="build-2"):
    with write_transaction(db_uri=world.db_uri) as db:
        for tree in db.exec(select(FactoryBranchWorktree).where(FactoryBranchWorktree.work_item_id == world.item_id)):
            tree.holder_session_id = to


def move_the_worktree(world, session_id):
    with write_transaction(db_uri=world.db_uri) as db:
        tree = db.exec(select(FactoryBranchWorktree).where(
            FactoryBranchWorktree.work_item_id == world.item_id, FactoryBranchWorktree.resource_id == "alpha",
        )).one()
        db.get(FactoryWorktree, tree.worktree_id).path = str(world.checkouts["alpha"].with_name("alpha-moved"))


def change_the_base(world, session_id):
    with write_transaction(db_uri=world.db_uri) as db:
        db.exec(select(FactoryWorkItemRepositoryRow).where(
            FactoryWorkItemRepositoryRow.work_item_id == world.item_id,
            FactoryWorkItemRepositoryRow.resource_id == "alpha",
        )).one().base_branch = "develop"


def rename_the_branch(world, session_id):
    with write_transaction(db_uri=world.db_uri) as db:
        db.get(FactoryWorkItemRow, world.item_id).branch = "work/renamed"


def leave_the_work_item(world, session_id):
    with write_transaction(db_uri=world.db_uri) as db:
        db.delete(db.exec(select(FactoryWorkItemMember).where(
            FactoryWorkItemMember.work_item_id == world.item_id, FactoryWorkItemMember.session_id == session_id,
        )).one())


@pytest.mark.parametrize(("change", "refusal"), [
    (move_to_another_connection, "connection_ambiguous: acme/alpha's GitHub connection changed while the ask was open"),
    (hand_the_branch_on, f"invalid_argument: you hold no worktree of acme/alpha on {BRANCH}"),
    (move_the_worktree, f"invalid_argument: your worktree of acme/alpha on {BRANCH} changed while the ask was open"),
    (change_the_base, "invalid_argument: base must be acme/alpha's base branch, develop"),
    (rename_the_branch, "invalid_argument: head must be the work item's branch, work/renamed"),
    (leave_the_work_item, "not_your_work_item"),
], ids=["connection", "lease", "worktree", "base", "head", "member"])
async def test_a_change_to_the_records_while_the_ask_is_open_stops_the_push(world, change, refusal):
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    row = await opened(world)
    await asyncio.to_thread(change, world, "build-1")
    await answer(world, row, ALLOW)
    assert await task == Refused(refusal)
    assert world.github.pushes == [] and world.github.tip("alpha") is None and world.github.posted == []


@pytest.mark.parametrize("scope_variable", ["GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM"])
async def test_the_users_git_config_cant_send_the_push_to_another_remote(world, monkeypatch, tmp_path, scope_variable):
    remote = world.github.remotes["alpha"]
    decoy = tmp_path / "decoy.git"
    git("init", "--quiet", "--bare", str(decoy), cwd=tmp_path)
    config = tmp_path / "user.gitconfig"
    git("config", "--file", str(config), f"url.{decoy}.insteadOf", str(remote), cwd=tmp_path)
    monkeypatch.delenv("GIT_CONFIG_NOSYSTEM", raising=False)
    monkeypatch.setenv(scope_variable, str(config))
    # The planted rule moves any other Git command's push.
    assert git("ls-remote", "--get-url", str(remote), cwd=tmp_path) == str(decoy)
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), ALLOW)
    assert (await task).number == 100
    assert world.github.tip("alpha") == git("rev-parse", BRANCH, cwd=world.checkouts["alpha"])
    assert git("for-each-ref", cwd=decoy) == ""


@pytest.mark.parametrize("scope_variable", ["GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM"])
async def test_a_refused_push_asks_no_credential_helper(world, monkeypatch, tmp_path, scope_variable):
    planted = plant_credential_helper(folder=tmp_path, monkeypatch=monkeypatch, variable=scope_variable)
    with git_https_remote(folder=tmp_path / "remote") as github:
        url = f"{github.origin}/acme/alpha.git"
        world.github.push_urls["alpha"] = url
        scope = launch(world, "build-1")
        task = asyncio.create_task(call(world, token(scope, "build-1")))
        await answer(world, await opened(world), ALLOW)
        assert (await task).text.startswith("no_write_access: ")
        assert github.seen, "the push never reached the remote"
        assert not planted.asked.exists() and world.github.posted == []
        # Any other Git command asks the planted helper on the same refusal. It reads only the planted config, so no
        # helper that Git's installer configured, such as Git Credential Manager, answers first.
        alone = {"GIT_CONFIG_NOSYSTEM": "1"} if scope_variable == "GIT_CONFIG_GLOBAL" else {"GIT_CONFIG_GLOBAL": os.devnull}
        GitRunner().run(tmp_path, "ls-remote", url, check=False, environment=alone)
    assert "get" in planted.asked.read_text(encoding="utf-8").split()


async def test_the_push_keeps_the_users_tls_choices_and_none_of_their_rewrites_or_helpers(world, monkeypatch, tmp_path):
    planted = plant_credential_helper(folder=tmp_path, monkeypatch=monkeypatch, variable="GIT_CONFIG_GLOBAL")
    # The remote's certificate is self-signed, so only the user's own http.sslVerify lets Git reach it.
    monkeypatch.delenv("GIT_SSL_NO_VERIFY")
    decoy = tmp_path / "decoy.git"
    git("init", "--quiet", "--bare", str(decoy), cwd=tmp_path)
    with git_https_remote(folder=tmp_path / "remote") as github:
        url = f"{github.origin}/acme/alpha.git"
        git("config", "--file", str(planted.config), "http.sslVerify", "false", cwd=tmp_path)
        git("config", "--file", str(planted.config), f"url.{decoy}.insteadOf", url, cwd=tmp_path)
        assert git("ls-remote", "--get-url", url, cwd=tmp_path) == str(decoy)
        world.github.push_urls["alpha"] = url
        scope = launch(world, "build-1")
        task = asyncio.create_task(call(world, token(scope, "build-1")))
        await answer(world, await opened(world), ALLOW)
        assert (await task).text.startswith("no_write_access: ")
        assert github.seen, "the push never reached the remote"
    assert git("for-each-ref", cwd=decoy) == "" and not planted.asked.exists() and world.github.posted == []


def test_the_isolated_push_reads_the_users_http_transport_settings_as_git_does(monkeypatch, tmp_path):
    config = tmp_path / "user.gitconfig"
    # A bare key is Git's own true.
    config.write_text("[http]\n\tversion = HTTP/1.1\n\tpostBuffer = 524288000\n\tschannelUseSSLCAInfo\n"
                      "\textraHeader = Authorization: Bearer planted\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    clean = tmp_path / "clean.git"
    git("init", "--quiet", "--bare", str(clean), cwd=tmp_path)
    environment = ProjectDeliveryService(GitRunner())._isolated(
        clean=clean, remote_url="https://github.com/acme/alpha.git", environment={},
    )

    def read(*args: str) -> str:
        return GitRunner().run(clean, "config", *args, environment=environment, check=False).stdout.strip()

    assert read("--get", "http.version") == "HTTP/1.1"
    assert read("--type=int", "--get", "http.postbuffer") == "524288000"
    assert read("--type=bool", "--get", "http.schannelusesslcainfo") == "true"
    assert read("--get-all", "http.extraheader") == ""


async def test_the_push_follows_no_redirect(world, monkeypatch, tmp_path):
    monkeypatch.setenv("GIT_SSL_NO_VERIFY", "1")
    with git_https_remote(folder=tmp_path / "remote", redirect=True) as github:
        world.github.push_urls["alpha"] = f"{github.origin}/acme/alpha.git"
        scope = launch(world, "build-1")
        task = asyncio.create_task(call(world, token(scope, "build-1")))
        await answer(world, await opened(world), ALLOW)
        assert (await task).text.startswith("push_failed: ")
        assert github.seen, "the push never reached the remote"
        assert [path for path in github.seen if path.startswith("/moved/")] == []
    assert world.github.posted == []


async def test_the_push_reaches_github_through_the_users_proxy(world, monkeypatch, tmp_path):
    config = tmp_path / "user.gitconfig"
    for variable in ("ALL_PROXY", "all_proxy", "HTTPS_PROXY", "https_proxy", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(variable, raising=False)
    with recording_server() as proxy:
        git("config", "--file", str(config), "http.proxy", proxy.url, cwd=tmp_path)
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
        # A host no resolver knows, so only the proxy can reach it.
        world.github.push_urls["alpha"] = "https://git.example.invalid/acme/alpha.git"
        scope = launch(world, "build-1")
        task = asyncio.create_task(call(world, token(scope, "build-1")))
        await answer(world, await opened(world), ALLOW)
        assert (await task).text.startswith("push_failed: ")
        hits = proxy.hits()
    assert "CONNECT git.example.invalid:443 HTTP/1.1" in hits


async def test_an_unanswered_ask_closes_as_no_answer_and_never_pushes(world, monkeypatch):
    short_deadline(monkeypatch)
    scope = launch(world, "build-1")
    assert await call(world, token(scope, "build-1")) == Refused("no_answer")
    closed, = asks(world)
    assert (closed.state, closed.decision) == ("expired", None)
    assert world.github.pushes == [] and world.github.tip("alpha") is None


async def test_a_cancel_that_reaches_the_sidecar_before_its_call_ends_the_call(world):
    scope = launch(world, "build-1")
    mcp = token(scope, "build-1")
    response = await world.client.post(MCP_PATH, headers={MCP_TOKEN_HEADER: mcp, "X-Cowork-MCP-Client": BRIDGE}, json={
        "jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 9},
    })
    assert response.status_code == 202
    assert await call(world, mcp, request_id=9) == Refused("no_answer")
    assert asks(world) == [] and world.github.pushes == []


@pytest.mark.parametrize(("harness", "method", "reason"), [
    # Codex · MindsHub's engine withdrew its own request.
    ("codex_engine", "notifications/cancelled", "Agent withdrew the request"),
    # Anywhere else no engine runs: the user's Esc cancels the call, and the bridge's harness exit loses its hold.
    ("claude_code", "notifications/cancelled", "Request canceled"),
    ("claude_code", QUESTION_DISCONNECTED, "Hold lost"),
])
async def test_a_cancelled_call_withdraws_its_ask(world, harness, method, reason):
    scope = launch(world, "build-1", harness=harness)
    mcp = token(scope, "build-1")
    task = asyncio.create_task(call(world, mcp, request_id=9))
    row = await opened(world)
    assert row.ask_id.startswith("mcp-draft-pr-")
    response = await world.client.post(MCP_PATH, headers={MCP_TOKEN_HEADER: mcp, "X-Cowork-MCP-Client": BRIDGE}, json={
        "jsonrpc": "2.0", "method": method, "params": {"requestId": 9},
    })
    assert response.status_code == 202
    assert await task == Refused("no_answer")
    closed, = asks(world)
    assert closed.state == "withdrawn"
    history = read_answer_history(db_uri=world.db_uri, owner_user_id="owner",
                                  query=AnswerHistoryQuery(session_id="build-1"))
    assert [(ask.ask_id, ask.withdrawal_reason) for ask in history.asks] == [(row.ask_id, reason)]
    with pytest.raises(AskError):
        await answer(world, closed, ALLOW)
    assert world.github.pushes == []


def call_id(scope: SessionScope, session_id: str, request_id: int) -> str:
    """The identity a cancel names the call by: its bridge's and its request's."""
    return QuestionRequest(client=BRIDGE, request_id=request_id, retry=False).ask_id(scope=scope, session_id=session_id)


def relaunch(world, session_id: str, *, harness: str = "codex_engine", withdraw_asks: bool = True) -> SessionScope:
    """The session's next launch, as the launcher records it, which withdraws the session's open asks. With
    ``withdraw_asks`` false, the earlier launch's asks stay open, which no relaunch does, to show what the call reads."""
    tab = harness == "claude_code"
    event = events.SessionLaunching(
        user_id="owner", project_id=world.project_id, session_id=session_id, work_item_id=world.item_id,
        harness=harness, source="launcher", data=events.SessionLaunchingData(
            name=session_id, mode="manual", flow_agent="build", started_by="user",
            launch_mode="own_login" if tab else None, harness_version="2.1.337" if tab else None,
        ),
    )
    if withdraw_asks:
        seq = append_event(db_uri=world.db_uri, event=event).row.seq
    else:
        with write_transaction(db_uri=world.db_uri) as db:
            seq = append_in_transaction(session=db, event=event).row.seq
    return world.scope(harness=harness, launch_seq=seq)


@pytest.mark.parametrize("withdraw", ["cancel", "relaunch"])
async def test_an_ask_withdrawn_after_the_window_allow_reached_the_call_pushes_nothing(world, withdraw):
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1"), request_id=9))
    row = await opened(world)
    # Both run on the event loop, so the allow reaches the call's wait, and the withdraw lands before the call wakes
    # to record the allow.
    get_ask_broker(db_uri=world.db_uri).answer(ask_id=row.ask_id, body=ALLOW.model_dump(mode="json"),
                                               owner_for_mcp=lambda: "owner")
    if withdraw == "cancel":
        draft_pr_calls(db_uri=world.db_uri).cancel(call_id=call_id(scope, "build-1", 9), disconnected=False)
    else:
        relaunch(world, "build-1")
    assert await task == Refused("no_answer")
    closed, = asks(world)
    assert (closed.state, closed.decision) == ("withdrawn", None)
    assert world.github.pushes == [] and world.github.tip("alpha") is None and world.github.posted == []


async def test_a_cancel_after_the_call_woke_on_the_allow_and_before_its_record_pushes_nothing(world, monkeypatch):
    scope = launch(world, "build-1")
    calls = draft_pr_calls(db_uri=world.db_uri)
    confirm = calls.broker.confirm

    def cancel_first(*, ask_id):
        # The harness's cancel reaches the sidecar after the allow woke the call and before the record keeps it.
        calls.cancel(call_id=call_id(scope, "build-1", 9), disconnected=False)
        return confirm(ask_id=ask_id)

    monkeypatch.setattr(calls.broker, "confirm", cancel_first)
    task = asyncio.create_task(call(world, token(scope, "build-1"), request_id=9))
    await answer(world, await opened(world), ALLOW)
    assert await task == Refused("no_answer")
    closed, = asks(world)
    assert (closed.state, closed.decision) == ("withdrawn", None)
    assert world.github.pushes == [] and world.github.tip("alpha") is None and world.github.posted == []


async def test_a_cancel_while_the_checks_run_long_stops_the_call_before_any_ask(world, monkeypatch):
    scope = launch(world, "build-1")
    mcp = token(scope, "build-1")
    checking, finish = threading.Event(), threading.Event()
    check = draft_prs._check

    def slow_check(**arguments):
        checking.set()
        finish.wait(5)
        return check(**arguments)

    monkeypatch.setattr(draft_prs, "_check", slow_check)
    task = asyncio.create_task(call(world, mcp, request_id=9))
    assert await asyncio.to_thread(checking.wait, 5)
    response = await world.client.post(MCP_PATH, headers={MCP_TOKEN_HEADER: mcp, "X-Cowork-MCP-Client": BRIDGE}, json={
        "jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 9},
    })
    assert response.status_code == 202
    # The checks' GitHub reads hang past the 30 seconds a cancel that came before its call is kept for.
    monotonic = time.monotonic
    monkeypatch.setattr(draft_prs, "time", SimpleNamespace(monotonic=lambda: monotonic() + 31))
    finish.set()
    async with asyncio.timeout(5):
        assert await task == Refused("no_answer")
    assert asks(world) == [] and world.github.pushes == []


async def test_a_call_without_the_bridges_identity_is_refused(world):
    scope = launch(world, "build-1")
    response = await world.client.post(MCP_PATH, headers={MCP_TOKEN_HEADER: token(scope, "build-1")}, json={
        "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "pr_create_draft", "arguments": CALL},
    })
    assert response.json()["error"] == {"code": -32602, "message": "Invalid draft PR request"}
    assert asks(world) == [] and world.github.requests == []


@pytest.mark.parametrize(("harness", "seconds"), [
    # Claude Code waits its whole 600-second tool timeout, and Codex keeps one more second back, as for ask_user.
    ("claude_code", 570),
    ("codex_engine", 569),
])
async def test_the_ask_closes_the_push_allowance_before_the_harness_gives_up(world, harness, seconds):
    scope = launch(world, "build-1", harness=harness)
    started = time.time()
    task = asyncio.create_task(call(world, token(scope, "build-1"), started_at=started))
    row = await opened(world)
    # Codex counts from the call's start, and Claude Code from the ask's opening, however long the call takes between.
    expires = row.expires_at.timestamp() - seconds
    assert started - 0.001 <= expires <= row.opened_at.timestamp()
    if harness == "codex_engine":
        assert expires == pytest.approx(started, abs=0.001)
    await answer(world, row, DENY)
    assert await task == Refused("ask_denied")


@pytest.mark.parametrize("age", [
    # Older than the harness's whole tool timeout.
    600,
    # Inside the tool timeout, with less time left than the push allowance.
    575,
])
async def test_a_codex_call_with_no_time_left_for_its_ask_and_push_opens_no_ask(world, age):
    scope = launch(world, "build-1")
    assert await call(world, token(scope, "build-1"), started_at=time.time() - age) == Refused("no_answer")
    assert asks(world) == [] and world.github.pushes == []


async def test_a_restart_withdraws_the_calls_ask(world):
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    await opened(world)
    get_ask_broker(db_uri=world.db_uri).recover()
    assert await task == Refused("no_answer")
    assert asks(world)[0].state == "withdrawn"


async def test_auto_never_answers_a_draft_pr_ask(world):
    with write_transaction(db_uri=world.db_uri) as db:
        db.get(FactoryWorkItemRow, world.item_id).mode = "auto"
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    row = await opened(world)
    # Auto settles an ask only through record_go, on the user's standing go, and that takes a next-agent ask alone.
    auto = GoPick(flow_agent="build", harness="claude_code", launch_mode="mindshub", mode="manual")
    with pytest.raises(GoAskNotNextAgent):
        await asyncio.to_thread(record_go, db_uri=world.db_uri, ask_id=row.ask_id, pick=auto, start_line="go",
                                go_by="auto")
    still, = asks(world)
    assert (still.state, still.sent_at, still.decision, still.go_by) == ("open", None, None, None)
    assert not task.done() and world.github.pushes == []
    await answer(world, row, ALLOW)
    assert (await task).number == 100


# A Claude Code tab: its ask rule raises the draft PR ask through the PermissionRequest hook, before the call.


async def test_a_claude_code_tabs_window_allow_is_the_calls_one_ask(world):
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3)
    row, = asks(world)
    assert (row.kind, row.source, row.answerable_in) == ("reaches_people", "hook", ["inbox", "tab"])
    assert (row.grant, row.draft_pr) == (GRANT, {**CALL, "agent": "build"})
    await answer(world, row, ALLOW)
    assert (await wait.wait()).body() == {"hookSpecificOutput": {"hookEventName": "PermissionRequest",
                                                        "decision": {"behavior": "allow"}}}
    result = await call(world, token(scope, "build-1"))
    assert result.number == 100 and world.github.tip("alpha") is not None
    closed, = asks(world)
    assert (closed.state, closed.decision, closed.answered_in) == ("answered", "allow_once", "inbox")


async def test_a_claude_code_tabs_hook_ask_names_the_open_pr_and_is_the_calls_one_ask(world):
    world.github.open(repo="alpha", at=START + timedelta(minutes=5))
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3)
    row, = asks(world)
    assert row.draft_pr == {**CALL, "agent": "build", "open_pr": 100}
    assert row.summary == "Push to acme/alpha#100?"
    await answer(world, row, ALLOW)
    assert (await wait.wait()).body()["hookSpecificOutput"]["decision"] == {"behavior": "allow"}
    result = await call(world, token(scope, "build-1"))
    assert (result.number, result.existing) == (100, True)
    assert len(asks(world)) == 1 and posts(world) == []


async def test_a_tabs_allow_to_push_to_a_pr_that_closed_since_is_asked_again(world):
    world.github.open(repo="alpha", at=START + timedelta(minutes=5))
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3)
    hook_ask, = asks(world)
    await answer(world, hook_ask, ALLOW)
    await wait.wait()
    world.github.close("alpha", 100)
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    # The allowed card named a PR and showed no title or body, so the call asks again with them.
    row = await own_ask(world)
    assert row.ask_id != hook_ask.ask_id and row.summary == "Open a draft PR on acme/alpha?"
    assert row.draft_pr == {**CALL, "agent": "build"}
    assert world.github.tip("alpha") is None and posts(world) == []
    await answer(world, row, ALLOW)
    assert (await task).number == 101


async def test_the_recorded_hook_through_the_tabs_hook_route_is_the_calls_one_ask(world):
    scope = launch(world, "build-1", harness="claude_code")
    hooks_token = capability_tokens.mint(purpose="hooks", session_id="build-1", scope=scope)
    # The relay stamps each hook it posts with its shim's start.
    relayed = {**RECORDED, "started_at": datetime.now(UTC).isoformat()}
    posted = asyncio.create_task(world.client.post(HOOKS_PATH, headers={HOOK_TOKEN_HEADER: hooks_token}, json=relayed))
    row = await opened(world)
    assert (row.kind, row.source, row.session_id, row.answerable_in) == ("reaches_people", "hook", "build-1",
                                                                          ["inbox", "tab"])
    assert (row.grant, row.draft_pr) == (GRANT, {**CALL, "agent": "build"})
    await answer(world, row, ALLOW)
    response = await posted
    assert (response.status_code, response.json()) == (200, {"hookSpecificOutput": {
        "hookEventName": "PermissionRequest", "decision": {"behavior": "allow"},
    }})
    result = await call(world, token(scope, "build-1"))
    assert result.number == 100 and world.github.tip("alpha") is not None
    closed, = asks(world)
    assert (closed.state, closed.decision, closed.answered_in) == ("answered", "allow_once", "inbox")


async def test_a_hook_whose_tool_input_leaves_out_merge_after_is_the_calls_one_ask(world):
    # A model that names no merge_after leaves it out, and Claude Code's tool_input then lacks it too.
    scope = launch(world, "build-1", harness="claude_code")
    tool_input = {name: value for name, value in CALL.items() if name != "merge_after"}
    _, wait = permission_request(world, scope, "build-1", 3, tool_input=tool_input)
    row, = asks(world)
    assert (row.source, row.draft_pr) == ("hook", {**CALL, "merge_after": [], "agent": "build"})
    await answer(world, row, ALLOW)
    assert (await wait.wait()).body()["hookSpecificOutput"]["decision"] == {"behavior": "allow"}
    result = await call(world, token(scope, "build-1"), leave_out=("merge_after",))
    assert result.number == 100 and world.github.tip("alpha") is not None
    closed, = asks(world)
    assert (closed.state, closed.decision) == ("answered", "allow_once")


@pytest.mark.parametrize(("tool_input", "harness_version", "answerable_in", "line"), [
    (CALL, None, ["inbox", "tab"], ("ask.draft_pr", {"agent": "build", "target": BRANCH, "repo": "acme/alpha"})),
    # On a release the Inbox doesn't answer, input the card can't show leaves the ask in the Terminal with the tool's
    # name as its summary, which names no action, so the line reads as a Reaches other people ask's with none.
    ({**CALL, "title": ""}, "2.0.0", ["tab"], ("ask.reaches_people", {"agent": "build"})),
])
async def test_a_claude_code_tabs_hook_ask_marks_its_work_item_new(world, tool_input, harness_version, answerable_in,
                                                                   line):
    scope = launch(world, "build-1", harness="claude_code", harness_version=harness_version)
    permission_request(world, scope, "build-1", 3, tool_input=tool_input)
    row, = asks(world)
    assert (row.kind, row.source, row.answerable_in) == ("reaches_people", "hook", answerable_in)
    assert new_line(world) == (world.item_id, *line)


async def test_a_claude_code_tabs_window_deny_reaches_the_agent_as_ask_denied(world):
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3)
    await answer(world, asks(world)[0], DENY)
    decision = (await wait.wait()).body()["hookSpecificOutput"]["decision"]
    assert decision == {"behavior": "deny", "message": "ask_denied"}
    assert world.github.pushes == [] and len(asks(world)) == 1


async def test_a_claude_code_tabs_terminal_allow_never_pushes(world, monkeypatch):
    short_deadline(monkeypatch)
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3)
    agent_list(world, scope, "build-1", 4, "waiting")
    # Yes at the terminal: Claude Code drops the hook and the agent moves on, and the ask stays open for the call.
    await wait.disconnect()
    agent_list(world, scope, "build-1", 6, "busy")
    row, = asks(world)
    assert (row.state, row.source) == ("open", "hook")
    assert await call(world, token(scope, "build-1")) == Refused("no_answer")
    closed, kept = asks(world)
    assert (closed.state, closed.source) == ("expired", "mcp")
    # The deadline keeps the request the call gave up on as a card in the Inbox.
    assert (kept.kind, kept.state, kept.kept_from, kept.kept["cut"]) == ("kept_ask", "open", closed.ask_id, "timeout")
    assert world.github.pushes == [] and world.github.tip("alpha") is None


async def test_after_a_terminal_allow_the_call_takes_the_ask_over_and_waits_for_the_window(world):
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3)
    await wait.disconnect()
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    async with asyncio.timeout(5):
        while asks(world)[0].source != "mcp":
            await asyncio.sleep(0.01)
    row, = asks(world)
    assert (row.state, row.hook_match, row.answerable_in) == ("open", None, ["inbox", "tab"])
    await answer(world, row, ALLOW)
    assert (await task).number == 100
    assert len(asks(world)) == 1


#: acme/beta's call after Build opened acme/alpha#100: both read public, so Cowork adds a Depends-On line.
BETA = {**CALL, "repo": "acme/beta", "merge_after": ["acme/alpha#100"]}
DEPENDS_ON = "\n\nDepends-On: https://github.com/acme/alpha/pull/100"


async def open_alphas_pr(world) -> None:
    """Build on Codex · MindsHub opens acme/alpha#100, which a later call for acme/beta names in merge_after."""
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), ALLOW)
    assert (await task).number == 100


async def own_ask(world) -> AskRow:
    """The open ask that a call opened or took over."""
    async with asyncio.timeout(5):
        while True:
            rows = [row for row in await asyncio.to_thread(asks, world) if row.state == "open" and row.source == "mcp"]
            if rows:
                return rows[-1]
            await asyncio.sleep(0.01)


async def test_a_tab_call_that_adds_depends_on_lines_asks_with_them_in_place_of_the_hooks_ask(world):
    await open_alphas_pr(world)
    scope = launch(world, "build-2", harness="claude_code")
    _, wait = permission_request(world, scope, "build-2", 3, tool_input=BETA)
    hook_ask, = [row for row in asks(world) if row.source == "hook"]
    # The tab's hook opens its ask before the call, so its card can't know the line yet.
    assert hook_ask.draft_pr == {**BETA, "agent": "build"}
    await wait.disconnect()
    task = asyncio.create_task(call(world, token(scope, "build-2"), repo="acme/beta", merge_after=["acme/alpha#100"]))
    row = await own_ask(world)
    assert row.ask_id != hook_ask.ask_id
    assert (row.grant, row.draft_pr) == (GRANT, {**BETA, "agent": "build", "published_body_tail": DEPENDS_ON})
    # A click on the hook's card, which showed no line, lands on a closed ask.
    with pytest.raises(AskError):
        await answer(world, hook_ask, ALLOW)
    assert world.github.tip("beta") is None and posts(world) == ["alpha"]
    await answer(world, row, ALLOW)
    assert (await task).number == 101
    assert world.github.posted[-1].body == CALL["body"] + DEPENDS_ON
    closed = {each.ask_id: (each.state, each.decision) for each in asks(world)}
    assert len(closed) == 3
    assert (closed[hook_ask.ask_id], closed[row.ask_id]) == (("withdrawn", None), ("answered", "allow_once"))
    history = read_answer_history(db_uri=world.db_uri, owner_user_id="owner",
                                  query=AnswerHistoryQuery(session_id="build-2"))
    assert {ask.ask_id: ask.withdrawal_reason for ask in history.asks}[hook_ask.ask_id] == "Superseded by a newer request"


async def test_a_tabs_window_allow_before_the_call_is_asked_again_when_the_call_adds_depends_on_lines(world):
    await open_alphas_pr(world)
    scope = launch(world, "build-2", harness="claude_code")
    _, wait = permission_request(world, scope, "build-2", 3, tool_input=BETA)
    hook_ask, = [row for row in asks(world) if row.source == "hook"]
    await answer(world, hook_ask, ALLOW)
    assert (await wait.wait()).body()["hookSpecificOutput"]["decision"] == {"behavior": "allow"}
    task = asyncio.create_task(call(world, token(scope, "build-2"), repo="acme/beta", merge_after=["acme/alpha#100"]))
    # The allowed card showed no Depends-On line, so that allow publishes nothing, and the call asks again with it.
    row = await own_ask(world)
    assert row.ask_id != hook_ask.ask_id
    assert (row.grant, row.draft_pr) == (GRANT, {**BETA, "agent": "build", "published_body_tail": DEPENDS_ON})
    assert world.github.tip("beta") is None and posts(world) == ["alpha"]
    await answer(world, row, ALLOW)
    assert (await task).number == 101
    assert world.github.posted[-1].body == CALL["body"] + DEPENDS_ON
    closed = {row.ask_id: (row.state, row.decision, row.source) for row in asks(world)}
    assert closed[hook_ask.ask_id] == ("answered", "allow_once", "hook")
    assert closed[row.ask_id] == ("answered", "allow_once", "mcp")


async def test_a_call_with_other_arguments_gets_its_own_ask(world, monkeypatch):
    short_deadline(monkeypatch)
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3)
    await answer(world, asks(world)[0], ALLOW)
    assert await call(world, token(scope, "build-1"), title="Another title") == Refused("no_answer")
    hook_ask, own, kept = asks(world)
    assert (hook_ask.state, own.source, own.draft_pr["title"]) == ("open", "mcp", "Another title")
    assert (kept.kind, kept.kept_from, kept.kept["shown"]["draft_pr"]["title"]) == ("kept_ask", own.ask_id, "Another title")
    assert world.github.pushes == []


@pytest.mark.parametrize("count", [1, 2])
async def test_the_hook_allow_only_serves_a_call_with_the_same_test_report(world, count):
    scope = launch(world, "build-1", harness="claude_code")
    fields = {**CALL, "test_result": {"status": "failed", "failed_count": 1}}
    _, wait = permission_request(world, scope, "build-1", 3, tool_input=fields)
    original, = asks(world)
    assert original.draft_pr == {**fields, "agent": "build"}
    await answer(world, original, ALLOW)
    assert (await wait.wait()).body()["hookSpecificOutput"]["decision"] == {"behavior": "allow"}
    report = {"status": "failed", "failed_count": count}
    task = asyncio.create_task(call(world, token(scope, "build-1"), test_result=report))
    if count == 1:
        assert (await asyncio.wait_for(task, 5)).number == 100
        assert len(asks(world)) == 1 and len(world.github.pushes) == 1
    else:
        changed = await own_ask(world)
        assert changed.ask_id != original.ask_id and changed.draft_pr["test_result"] == report
        await answer(world, changed, DENY)
        assert await task == Refused("ask_denied")
        assert world.github.pushes == []


async def test_a_window_allow_after_the_hook_let_go_still_reaches_the_call(world):
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3)
    # The hook's request ended, as at Claude Code's hook timeout, and the card stays for the call.
    await wait.disconnect()
    row, = asks(world)
    assert (row.state, row.answerable_in) == ("open", ["inbox", "tab"])
    await answer(world, row, ALLOW)
    assert (await call(world, token(scope, "build-1"))).number == 100
    closed, = asks(world)
    assert (closed.state, closed.decision, closed.answered_in) == ("answered", "allow_once", "inbox")


async def test_a_later_prompt_leaves_a_hook_ask_for_the_call(world, monkeypatch):
    short_deadline(monkeypatch)
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3)
    await wait.disconnect()
    hook(world, scope, "build-1", 60, {"session_id": RECORDED["session_id"], "cwd": "/project",
                                       "hook_event_name": "UserPromptSubmit", "prompt": "And the docs", "prompt_id": "p2"})
    assert asks(world)[0].state == "open"
    assert await call(world, token(scope, "build-1")) == Refused("no_answer")
    closed, kept = asks(world)
    assert (closed.state, closed.source) == ("expired", "mcp")
    # The deadline keeps the request the call gave up on as a card in the Inbox.
    assert (kept.kind, kept.state, kept.kept_from, kept.kept["cut"]) == ("kept_ask", "open", closed.ask_id, "timeout")


async def test_a_hooks_late_end_leaves_the_ask_the_call_took_over(world):
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3)
    # Yes at the terminal lets the call through, and the call takes the ask over before the hook's request ends.
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    row = await own_ask(world)
    await wait.disconnect()
    taken, = asks(world)
    assert (taken.state, taken.source) == ("open", "mcp")
    await answer(world, row, ALLOW)
    assert (await task).number == 100
    assert len(world.github.pushes) == 1


async def test_a_retrys_newer_hook_ask_answers_the_call_and_withdraws_the_older_one(world):
    scope = launch(world, "build-1", harness="claude_code")
    _, first = permission_request(world, scope, "build-1", 3)
    # Claude Code's hook timeout ends the first hook's request, and the agent asks again.
    await first.disconnect()
    _, second = permission_request(world, scope, "build-1", 10)
    older, newer = asks(world)
    assert (older.state, newer.state, newer.source) == ("open", "open", "hook")
    # The window takes the older card's answer first, and the user denies it, then allows the newer one.
    await answer(world, older, DENY)
    await answer(world, newer, ALLOW)
    assert (await second.wait()).body()["hookSpecificOutput"]["decision"] == {"behavior": "allow"}
    result = await call(world, token(scope, "build-1"))
    assert result.number == 100 and len(world.github.pushes) == 1
    assert {row.ask_id: (row.state, row.decision) for row in asks(world)} == {
        older.ask_id: ("withdrawn", None), newer.ask_id: ("answered", "allow_once"),
    }
    with read_transaction(db_uri=world.db_uri) as db:
        withdrawals = db.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "ask.withdrawn")).all()
    assert [(event.data["ask_id"], event.data["reason"]) for event in withdrawals] == [
        (older.ask_id, "Superseded by a newer request"),
    ]
    # The answer history names the reason, so the older card says why the user's answer on it went unused.
    history = read_answer_history(db_uri=world.db_uri, owner_user_id="owner",
                                  query=AnswerHistoryQuery(session_id="build-1"))
    assert {ask.ask_id: ask.withdrawal_reason for ask in history.asks} == {
        older.ask_id: "Superseded by a newer request", newer.ask_id: None,
    }


async def test_a_window_allow_for_a_call_the_tool_refuses_answers_that_call_alone(world):
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3)
    hook_ask, = asks(world)
    await answer(world, hook_ask, ALLOW)
    assert (await wait.wait()).body()["hookSpecificOutput"]["decision"] == {"behavior": "allow"}
    # The branch changed hands between the checked card and the tool call.
    hand_the_branch_on(world, "build-1")
    refused = await call(world, token(scope, "build-1"))
    assert refused == Refused(f"invalid_argument: you hold no worktree of acme/alpha on {BRANCH}")
    spent, = asks(world)
    assert (spent.state, spent.decision) == ("answered", "allow_once")
    # The same call again, once the agent holds the branch, asks again and pushes only on its own allow.
    hand_the_branch_on(world, "build-2", to="build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    own = await own_ask(world)
    assert own.ask_id != hook_ask.ask_id and world.github.pushes == []
    await answer(world, own, ALLOW)
    assert (await task).number == 100 and len(world.github.pushes) == 1


@pytest.mark.parametrize("caller", ["another session", "another launch"])
async def test_only_the_calls_own_session_and_launch_lend_it_a_hook_asks_allow(world, caller):
    first = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, first, "build-1", 3)
    await answer(world, asks(world)[0], ALLOW)
    await wait.wait()
    allowed, = asks(world)
    if caller == "another session":
        session_id, scope = "build-2", launch(world, "build-2", harness="claude_code")
    else:
        # The same session's next launch, with the earlier launch's ask left open, which its relaunch would withdraw.
        session_id, scope = "build-1", relaunch(world, "build-1", harness="claude_code", withdraw_asks=False)
    task = asyncio.create_task(call(world, token(scope, session_id)))
    own = await own_ask(world)
    assert own.session_id == session_id and own.ask_id != allowed.ask_id
    untouched = next(row for row in asks(world) if row.ask_id == allowed.ask_id)
    assert (untouched.state, untouched.source, untouched.decision) == ("open", "hook", "allow_once")
    assert untouched.sent_at == allowed.sent_at
    assert world.github.pushes == []
    await answer(world, own, ALLOW)
    assert (await task).number == 100 and len(world.github.pushes) == 1


def misnamed(name: str, meant: str) -> dict:
    """``CALL`` with ``meant`` given as ``name``, as an agent that misnamed the field sends it."""
    return {**{field: value for field, value in CALL.items() if field != meant}, name: CALL[meant]}


def without(field: str) -> dict:
    return {name: value for name, value in CALL.items() if name != field}


async def test_a_hook_denies_a_misnamed_field_at_once_and_the_retry_opens_the_card(world):
    """The clean run's call: ``branch`` where the tool takes ``head``. No ask opens in the Terminal or the Inbox, the
    agent reads which field to use, and its retry opens the normal draft PR card."""
    scope = launch(world, "build-1", harness="claude_code")
    stored, wait = permission_request(world, scope, "build-1", 3, tool_input=misnamed("branch", "head"))
    assert stored and (await wait.wait()).body() == {"hookSpecificOutput": {
        "hookEventName": "PermissionRequest",
        "decision": {"behavior": "deny", "message": f"invalid_argument: head is missing; no field branch (use head).{TAKES}"},
    }}
    await wait.disconnect()
    assert asks(world) == [] and world.github.pushes == []
    _, retry = permission_request(world, scope, "build-1", 5)
    row, = asks(world)
    assert (row.kind, row.source, row.answerable_in, row.draft_pr) == ("reaches_people", "hook", ["inbox", "tab"],
                                                                        {**CALL, "agent": "build"})
    await answer(world, row, ALLOW)
    assert (await retry.wait()).body()["hookSpecificOutput"]["decision"] == {"behavior": "allow"}
    assert (await call(world, token(scope, "build-1"))).number == 100 and len(world.github.pushes) == 1


@pytest.mark.parametrize("field", ["repo", "head", "base", "title", "body"])
async def test_a_hook_denies_a_call_missing_a_required_field_at_once(world, field):
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3, tool_input=without(field))
    decision = (await wait.wait()).body()["hookSpecificOutput"]["decision"]
    assert decision == {"behavior": "deny", "message": f"invalid_argument: {field} is missing.{TAKES}"}
    await wait.disconnect()
    assert asks(world) == []


async def test_a_denied_call_leaves_an_older_hook_ask_open(world):
    """Only the tool withdraws an older hook ask (``DraftPrCalls._admit``), and a call the hook denies never reaches
    it, so the card the user may be reading stays as it was."""
    scope = launch(world, "build-1", harness="claude_code")
    permission_request(world, scope, "build-1", 3)
    older, = asks(world)
    _, wait = permission_request(world, scope, "build-1", 5, tool_input=misnamed("branch", "head"))
    assert (await wait.wait()).body()["hookSpecificOutput"]["decision"]["behavior"] == "deny"
    await wait.disconnect()
    kept, = asks(world)
    assert (kept.ask_id, kept.state, kept.sent_at) == (older.ask_id, "open", older.sent_at)
    with read_transaction(db_uri=world.db_uri) as db:
        assert db.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "ask.withdrawn")).all() == []


async def test_a_release_the_inbox_doesnt_answer_keeps_a_misnamed_call_in_the_tab(world):
    scope = launch(world, "build-1", harness="claude_code", harness_version="2.0.0")
    _, wait = permission_request(world, scope, "build-1", 3, tool_input=misnamed("branch", "head"))
    row, = asks(world)
    assert (row.kind, row.answerable_in, row.draft_pr, wait) == ("reaches_people", ["tab"], None, None)
    assert row.summary == "mcp__cowork__pr_create_draft"
    with pytest.raises(AskError):
        await answer(world, row, ALLOW)


async def test_a_restart_withdraws_a_hook_ask_no_hook_holds(world):
    scope = launch(world, "build-1", harness="claude_code")
    permission_request(world, scope, "build-1", 3)
    get_ask_broker(db_uri=world.db_uri).recover()
    assert asks(world)[0].state == "withdrawn"
