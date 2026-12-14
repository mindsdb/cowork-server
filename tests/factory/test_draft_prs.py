"""``pr_create_draft`` against a fake GitHub and real Git remotes: one ask per call, and a push and a draft PR only
on the window's Allow once."""

import asyncio
from datetime import timedelta
from uuid import UUID

import pytest
from sqlmodel import Session, select

from cowork.db import session as db_session
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.credentials import MCP_PATH, MCP_TOKEN_HEADER
from cowork.factory.models import FactoryWorkItemRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import Part
from cowork.factory.write_path import write_transaction
from cowork.models.project import Project
from cowork.models.project_repository import ProjectRepository as ProjectRepositoryRow
from tests.factory import draft_pr_world
from tests.factory.draft_pr_world import (
    ALLOW, BRANCH, BRIDGE, CALL, DENY, RECORDED, START, agent_list, answer, asks, call, git, hook, launch, opened,
    permission_request, posts, prs, short_deadline, token,
)

world = draft_pr_world.world


async def test_allow_once_pushes_the_branch_and_opens_one_draft_pr_with_exactly_one_ask(world):
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    row = await opened(world)
    shown = row.draft_pr
    assert (row.kind, row.source, row.session_id, row.answerable_in) == ("reaches_people", "mcp", "build-1", ["inbox", "tab"])
    assert shown == {**CALL, "agent": "build"}
    assert row.summary == f"Push {BRANCH} and open a draft PR on acme/alpha into main?"
    # The window's snapshot carries what the card shows.
    card, = read_factory_state(db_uri=world.db_uri).open_asks
    assert card.model_dump(mode="json")["draft_pr"] == {**CALL, "agent": "build"}
    # Nothing reaches GitHub's branch or PR before the allow: only the visibility reads ran.
    assert world.github.tip("alpha") is None and world.github.posted == []
    assert {(method, path) for method, _, path in world.github.requests} == {("GET", ())}
    await answer(world, row, ALLOW)
    result = await task
    assert result == {"repo": "acme/alpha", "number": 100, "url": "https://github.com/acme/alpha/pull/100",
                      "state": "draft", "merge_order": 1}
    assert world.github.tip("alpha") == git("rev-parse", BRANCH, cwd=world.checkouts["alpha"])
    assert world.github.pushes == [("https://github.com/acme/alpha", "work")]
    (repo, body), = world.github.posted
    assert (repo, body) == ("alpha", {"title": CALL["title"], "body": CALL["body"], "head": BRANCH, "base": "main",
                                      "draft": True})
    assert prs(world) == [("acme/alpha", 100, "draft")]
    closed, = asks(world)
    assert (closed.state, closed.decision, closed.answered_in) == ("answered", "allow_once", "inbox")


async def test_deny_returns_ask_denied_and_reaches_no_github_write(world):
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), DENY)
    assert await task == "ask_denied"
    assert world.github.tip("alpha") is None and world.github.posted == [] and world.github.pushes == []
    assert [method for method, _, path in world.github.requests if path] == []
    closed, = asks(world)
    assert (closed.state, closed.decision) == ("answered", "deny")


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
        await asyncio.to_thread(get_ask_broker(db_uri=world.db_uri).answer, ask_id=row.ask_id, body=ALLOW)
    assert missing.value.status_code == 401
    await answer(world, row, DENY)
    assert await task == "ask_denied"


async def test_a_repeat_call_and_reviews_call_return_the_open_pr_build_opened(world):
    build = launch(world, "build-1")
    first = asyncio.create_task(call(world, token(build, "build-1")))
    await answer(world, await opened(world), ALLOW)
    pr = await first
    again = asyncio.create_task(call(world, token(build, "build-1")))
    await answer(world, await opened(world), ALLOW)
    assert await again == pr
    # Build hands the branch to Review, which pushes its fixes and gets Build's PR back.
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.com", "commit", "--quiet", "--allow-empty",
        "-m", "Review's fix", cwd=world.checkouts["alpha"])
    review = launch(world, "review-1", flow_agent="review")
    task = asyncio.create_task(call(world, token(review, "review-1")))
    row = await opened(world)
    assert row.draft_pr["agent"] == "review"
    await answer(world, row, ALLOW)
    assert await task == pr
    assert posts(world) == ["alpha"]
    assert world.github.tip("alpha") == git("rev-parse", BRANCH, cwd=world.checkouts["alpha"])
    assert len(asks(world)) == 3


async def test_a_closed_pr_on_the_branch_gets_a_new_draft(world):
    world.github.open(repo="alpha", closed=True, at=START + timedelta(minutes=5))
    # An open PR from before the branch was made belongs to an earlier branch of the same name.
    world.github.open(repo="alpha", at=START - timedelta(days=2))
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), ALLOW)
    assert (await task)["number"] == 102
    assert posts(world) == ["alpha"]


async def test_merge_after_writes_depends_on_only_between_public_repositories(world):
    scope = launch(world, "build-1")
    mcp = token(scope, "build-1")
    first = asyncio.create_task(call(world, mcp))
    await answer(world, await opened(world), ALLOW)
    alpha = await first
    second = asyncio.create_task(call(world, mcp, repo="acme/beta", merge_after=["acme/alpha#100"]))
    row = await opened(world)
    assert row.draft_pr["merge_after"] == ["acme/alpha#100"]
    await answer(world, row, ALLOW)
    assert (await second)["merge_order"] == 2
    assert world.github.posted[-1][1]["body"] == f"{CALL['body']}\n\nDepends-On: {alpha['url']}"
    assert sorted(prs(world)) == [("acme/alpha", 100, "draft"), ("acme/beta", 101, "draft")]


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
    await answer(world, await opened(world), ALLOW)
    assert (await second)["merge_order"] == 2
    assert world.github.posted[-1] == ("beta", {"title": CALL["title"], "body": CALL["body"], "head": BRANCH,
                                                "base": "main", "draft": True})


async def test_merge_after_may_not_name_a_pr_of_the_same_repository(world):
    scope = launch(world, "build-1")
    first = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), ALLOW)
    await first
    assert prs(world) == [("acme/alpha", 100, "draft")]
    refused = await call(world, token(scope, "build-1"), merge_after=["acme/alpha#100"])
    assert refused == "invalid_argument: merge_after names 'acme/alpha#100', which isn't another of the work item's PRs"
    assert len(asks(world)) == 1


@pytest.mark.parametrize(("private", "unreadable", "repo", "text", "refused"), [
    # A public PR can't name the work item's private repository, in its body or its title, or in a URL.
    ({"beta"}, set(), "acme/alpha", "Pairs with acme/beta.", True),
    ({"beta"}, set(), "acme/alpha", "See https://github.com/ACME/beta/pull/3", True),
    ({"beta"}, set(), "acme/alpha", "Pairs with acme/beta-tools and acme/beta.md", False),
    # A repository whose visibility GitHub can't read counts as private.
    (set(), {"beta"}, "acme/alpha", "Pairs with acme/beta.", True),
    # A private PR may name anything, and a public one may name another public repository.
    ({"beta"}, set(), "acme/beta", "Pairs with acme/alpha.", False),
    (set(), set(), "acme/alpha", "Pairs with acme/beta.", False),
])
async def test_a_public_pr_may_not_name_a_private_repository(world, private, unreadable, repo, text, refused):
    for name in private:
        world.github.private[name] = True
    world.github.unreadable |= unreadable
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1"), repo=repo, body=text))
    if refused:
        name = next(iter(private | unreadable))
        assert await task == f"invalid_argument: a public PR's title and body can't name the private repository acme/{name}"
        assert asks(world) == []
    else:
        await answer(world, await opened(world), DENY)
        assert await task == "ask_denied"


@pytest.mark.parametrize(("arguments", "refusal"), [
    ({"repo": "acme/gamma"}, "unknown_repository"),
    ({"head": "main"}, f"invalid_argument: head must be the work item's branch, {BRANCH}"),
    ({"base": "develop"}, "invalid_argument: base must be acme/alpha's base branch, main"),
    ({"merge_after": ["acme/beta#7"]}, "invalid_argument: merge_after names 'acme/beta#7', which isn't another of the work item's PRs"),
    ({"merge_after": ["acme/alpha#100"]}, "invalid_argument: merge_after names 'acme/alpha#100', which isn't another of the work item's PRs"),
    ({"body": "Log in with password: hunter2"}, "invalid_argument: Cowork can't show the title and body in full. Leave credential-shaped name: value or name=value text out of them."),
    ({"title": ""}, "invalid_argument"),
    ({"merge_after": "acme/beta#7"}, "invalid_argument"),
    ({"draft": False}, "invalid_argument"),
])
async def test_a_call_the_tool_cant_carry_out_is_refused_before_any_ask(world, arguments, refusal):
    world.github.open(repo="alpha")
    scope = launch(world, "build-1")
    assert await call(world, token(scope, "build-1"), **arguments) == refusal
    assert asks(world) == [] and world.github.posted == [] and world.github.pushes == []


@pytest.mark.parametrize("flow_agent", ["start_work", "answer", "pr_review", "coordinator"])
async def test_only_build_debug_and_review_may_call_it(world, flow_agent):
    scope = launch(world, f"{flow_agent}-1", flow_agent=flow_agent, hold=False)
    assert await call(world, token(scope, f"{flow_agent}-1")) == "wrong_agent"
    assert asks(world) == []


async def test_a_part_and_an_agent_without_the_branch_are_refused(world):
    scope = launch(world, "part-1", hold=False)
    assert await call(world, token(scope, "part-1")) == "invalid_argument: you hold no worktree of acme/alpha on " + BRANCH
    part = Part(label="a", behavior="Retry the sync job", repository_ids=["alpha"], low_hours=1, high_hours=2,
                session_id="part-1", state="running")
    with write_transaction(db_uri=world.db_uri) as db:
        db.get(FactoryWorkItemRow, world.item_id).parts = [part.model_dump(mode="json")]
    assert await call(world, token(scope, "part-1")) == "wrong_agent"
    assert asks(world) == []


async def test_a_repository_with_no_single_connection_is_refused(world):
    with Session(db_session.get_engine(world.db_uri)) as session:
        project = session.get(Project, UUID(world.project_id))
        project.code_connections = [{"provider": "github", "name": name} for name in ("work", "personal")]
        row = session.exec(select(ProjectRepositoryRow).where(
            ProjectRepositoryRow.project_id == project.id, ProjectRepositoryRow.resource_id == "alpha",
        )).one()
        row.resource = {**row.resource, "connector_name": None}
        session.commit()
    scope = launch(world, "build-1")
    refusal = await call(world, token(scope, "build-1"))
    assert refusal == "connection_ambiguous: acme/alpha has no GitHub connection. Pick one in Project settings"
    assert asks(world) == []


async def test_push_failed_in_one_of_two_repositories_leaves_the_other_pr(world):
    scope = launch(world, "build-1")
    mcp = token(scope, "build-1")
    first = asyncio.create_task(call(world, mcp))
    await answer(world, await opened(world), ALLOW)
    await first
    git("update-ref", "-d", f"refs/heads/{BRANCH}", cwd=world.checkouts["beta"])
    second = asyncio.create_task(call(world, mcp, repo="acme/beta"))
    await answer(world, await opened(world), ALLOW)
    assert await second == f"push_failed: {BRANCH} has no commit in your worktree"
    world.github.remotes["beta"].rename(world.github.remotes["beta"].with_suffix(".gone"))
    git("checkout", "--quiet", "-b", BRANCH, cwd=world.checkouts["beta"])
    third = asyncio.create_task(call(world, mcp, repo="acme/beta"))
    await answer(world, await opened(world), ALLOW)
    assert (await third).startswith("push_failed: ")
    assert posts(world) == ["alpha"] and prs(world) == [("acme/alpha", 100, "draft")]


async def test_github_refusing_the_draft_pr_names_its_status(world):
    world.github.refused.add("alpha")
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), ALLOW)
    assert await task == "provider_unavailable: GitHub refused the draft PR: The connected developer tool returned HTTP 422"
    assert prs(world) == []


async def test_an_unanswered_ask_closes_as_no_answer_and_never_pushes(world, monkeypatch):
    short_deadline(monkeypatch)
    scope = launch(world, "build-1")
    assert await call(world, token(scope, "build-1")) == "no_answer"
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
    assert await call(world, mcp, request_id=9) == "no_answer"
    assert asks(world) == [] and world.github.pushes == []


async def test_a_cancelled_call_withdraws_its_ask(world):
    scope = launch(world, "build-1")
    mcp = token(scope, "build-1")
    task = asyncio.create_task(call(world, mcp, request_id=9))
    row = await opened(world)
    assert row.ask_id.startswith("mcp-draft-pr-")
    response = await world.client.post(MCP_PATH, headers={MCP_TOKEN_HEADER: mcp, "X-Cowork-MCP-Client": BRIDGE}, json={
        "jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 9},
    })
    assert response.status_code == 202
    assert await task == "no_answer"
    closed, = asks(world)
    assert closed.state == "withdrawn"
    with pytest.raises(AskError):
        await answer(world, closed, ALLOW)
    assert world.github.pushes == []


async def test_a_restart_withdraws_the_calls_ask(world):
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    await opened(world)
    get_ask_broker(db_uri=world.db_uri).recover()
    assert await task == "no_answer"
    assert asks(world)[0].state == "withdrawn"


async def test_auto_never_answers_a_draft_pr_ask(world):
    with write_transaction(db_uri=world.db_uri) as db:
        db.get(FactoryWorkItemRow, world.item_id).mode = "auto"
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    row = await opened(world)
    await asyncio.sleep(0.5)
    assert asks(world)[0].state == "open" and not task.done() and world.github.pushes == []
    await answer(world, row, ALLOW)
    assert (await task)["number"] == 100


# A Claude Code tab: its ask rule raises the draft PR ask through the PermissionRequest hook, before the call.


async def test_a_claude_code_tabs_window_allow_is_the_calls_one_ask(world):
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3)
    row, = asks(world)
    assert (row.kind, row.source, row.answerable_in) == ("reaches_people", "hook", ["inbox", "tab"])
    assert row.draft_pr == {**CALL, "agent": "build"}
    await answer(world, row, ALLOW)
    assert await wait.wait() == {"hookSpecificOutput": {"hookEventName": "PermissionRequest",
                                                        "decision": {"behavior": "allow"}}}
    result = await call(world, token(scope, "build-1"))
    assert result["number"] == 100 and world.github.tip("alpha") is not None
    closed, = asks(world)
    assert (closed.state, closed.decision, closed.answered_in) == ("answered", "allow_once", "inbox")


async def test_a_claude_code_tabs_window_deny_reaches_the_agent_as_ask_denied(world):
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3)
    await answer(world, asks(world)[0], DENY)
    decision = (await wait.wait())["hookSpecificOutput"]["decision"]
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
    assert await call(world, token(scope, "build-1")) == "no_answer"
    closed, = asks(world)
    assert (closed.state, closed.source) == ("expired", "mcp")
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
    assert (await task)["number"] == 100
    assert len(asks(world)) == 1


async def test_a_call_with_other_arguments_gets_its_own_ask(world, monkeypatch):
    short_deadline(monkeypatch)
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3)
    await answer(world, asks(world)[0], ALLOW)
    assert await call(world, token(scope, "build-1"), title="Another title") == "no_answer"
    hook_ask, own = asks(world)
    assert (hook_ask.state, own.source, own.draft_pr["title"]) == ("open", "mcp", "Another title")
    assert world.github.pushes == []


async def test_a_window_allow_after_the_hook_let_go_still_reaches_the_call(world):
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3)
    # The hook's request ended, as at Claude Code's hook timeout, and the card stays for the call.
    await wait.disconnect()
    row, = asks(world)
    assert (row.state, row.answerable_in) == ("open", ["inbox", "tab"])
    await answer(world, row, ALLOW)
    assert (await call(world, token(scope, "build-1")))["number"] == 100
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
    assert await call(world, token(scope, "build-1")) == "no_answer"
    closed, = asks(world)
    assert (closed.state, closed.source) == ("expired", "mcp")


async def test_a_hook_ask_for_input_the_tool_refuses_stays_in_the_tab(world):
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3, tool_input={**CALL, "title": ""})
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
