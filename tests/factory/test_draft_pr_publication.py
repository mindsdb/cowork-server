"""What the draft PR would publish, including the branch and messages outside the PR text."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import pytest

from cowork import capability_tokens
from cowork.factory import draft_prs
from cowork.factory.ask_answers import ReachesPeopleAnswer
from cowork.factory.credentials import HOOKS_PATH, HOOK_TOKEN_HEADER
from cowork.factory.models import FactoryWorkItemRow
from cowork.factory.schemas import AnswerHistoryQuery
from cowork.factory.snapshot import read_answer_history
from cowork.factory.write_path import write_transaction
from tests.factory import draft_pr_world
from tests.factory.draft_pr_world import (
    BRANCH, CALL, RECORDED, Refused, World, answer, asks, call, git, launch, opened, permission_request, prs, token,
)
from tests.factory.test_draft_prs import own_ask

world = draft_pr_world.world
ALLOW = ReachesPeopleAnswer(decision="allow_once")
DENY = ReachesPeopleAnswer(decision="deny")
AUTHOR = ("-c", "user.name=Fixture", "-c", "user.email=fixture@example.com")


def _commit(*, world: World, message: str) -> str:
    checkout = world.checkouts["alpha"]
    git(*AUTHOR, "commit", "--quiet", "--allow-empty", "-m", message, cwd=checkout)
    return git("rev-parse", "HEAD", cwd=checkout)


def _nothing_published(*, world: World) -> None:
    assert world.github.refs("alpha") == [] and world.github.pushes == []
    assert world.github.posted == [] and prs(world) == []


def _private_refusal(*, text: str, location: str) -> None:
    assert text.startswith("invalid_argument:") and location in text and "private" in text
    assert "beta" not in text.casefold() and "confidential" not in text.casefold()


async def test_private_branch_name_opens_no_card_on_the_hook_route_or_in_the_tool(world, monkeypatch):
    branch = "work/acme/beta/confidential"
    monkeypatch.setattr(draft_pr_world, "BRANCH", branch)
    with write_transaction(db_uri=world.db_uri) as db:
        db.get(FactoryWorkItemRow, world.item_id).branch = branch
    for checkout in world.checkouts.values():
        git("branch", "-m", branch, cwd=checkout)
    world.github.private["beta"] = True
    scope = launch(world, "build-1", harness="claude_code")
    hooks_token = capability_tokens.mint(purpose="hooks", session_id="build-1", scope=scope)
    payload = {**RECORDED, "tool_input": {**CALL, "head": branch}, "started_at": datetime.now(UTC).isoformat()}
    async with asyncio.timeout(5):
        response = await world.client.post(HOOKS_PATH, headers={HOOK_TOKEN_HEADER: hooks_token}, json=payload)
        assert response.status_code == 200
        decision = response.json()["hookSpecificOutput"]["decision"]
        assert decision["behavior"] == "deny"
        _private_refusal(text=decision["message"], location="branch")
        assert await call(world, token(scope, "build-1"), head=branch) == Refused(decision["message"])
    assert asks(world) == []
    _nothing_published(world=world)


@pytest.mark.parametrize(("harness", "unreadable"), [
    ("codex_engine", None), ("codex_tab", "alpha"), ("claude_code", "beta"),
])
async def test_private_name_in_an_earlier_message_stops_the_call_before_the_card(world, harness, unreadable):
    world.github.private["beta"] = True
    if unreadable:
        world.github.unreadable.add(unreadable)
    revision = _commit(world=world, message="Change retry policy\n\nConfidential: https://github.com/ACME/beta/pull/8")
    _commit(world=world, message="Update docs")
    scope = launch(world, "build-1", harness=harness)
    async with asyncio.timeout(5):
        if harness == "claude_code":
            _, wait = permission_request(world, scope, "build-1", 3)
            decision = (await wait.wait()).body()["hookSpecificOutput"]["decision"]
            await wait.disconnect()
            assert decision["behavior"] == "deny"
            _private_refusal(text=decision["message"], location=f"commit {revision[:12]}")
        result = await call(world, token(scope, "build-1"))
    assert isinstance(result, Refused)
    _private_refusal(text=result.text, location=f"commit {revision[:12]}")
    assert asks(world) == []
    _nothing_published(world=world)


async def test_a_message_on_the_merged_side_branch_is_checked_as_github_shows_it(world):
    world.github.private["beta"] = True
    checkout = world.checkouts["alpha"]
    git("checkout", "-b", "part", "main", cwd=checkout)
    revision = _commit(world=world, message="Confidential: acme%2Fbeta")
    git("checkout", BRANCH, cwd=checkout)
    git(*AUTHOR, "merge", "--no-ff", "-m", "Integrate part", "part", cwd=checkout)
    scope = launch(world, "build-1")
    result = await asyncio.wait_for(call(world, token(scope, "build-1")), 5)
    assert isinstance(result, Refused)
    _private_refusal(text=result.text, location=f"commit {revision[:12]}")
    assert asks(world) == []
    _nothing_published(world=world)


@pytest.mark.parametrize("case", ["private destination", "public sibling", "different name", "already on remote"])
async def test_a_safe_push_publishes_the_approved_tip_once(world, case):
    world.github.private["alpha"] = case == "private destination"
    world.github.private["beta"] = case != "public sibling"
    _commit(world=world, message="See acme/beta-tools" if case == "different name" else "See acme/beta")
    if case == "already on remote":
        git("push", "--no-verify", str(world.github.remotes["alpha"]), "HEAD:refs/heads/other",
            cwd=world.checkouts["alpha"])
    revision = _commit(world=world, message="Finish the change")
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    row = await opened(world, call=task)
    assert row is not None and world.github.tip("alpha") is None
    await answer(world, row, ALLOW)
    assert (await task).number == 100 and world.github.tip("alpha") == revision
    assert len(world.github.pushes) == len(world.github.posted) == len(asks(world)) == 1


async def test_the_hook_allow_cannot_cover_a_later_commit_even_with_the_same_pr_fields(world):
    world.github.private["beta"] = True
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3)
    original, = asks(world)
    await answer(world, original, ALLOW)
    assert (await wait.wait()).body()["hookSpecificOutput"]["decision"]["behavior"] == "allow"
    _commit(world=world, message="One more change")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    renewed = await own_ask(world)
    assert renewed.ask_id != original.ask_id
    await answer(world, renewed, DENY)
    assert await task == Refused("ask_denied")
    _nothing_published(world=world)


@pytest.mark.parametrize("changed", ["destination became public", "sibling became private"])
async def test_visibility_is_checked_again_after_the_allow(world, changed):
    world.github.private["alpha"] = world.github.private["beta"] = changed == "destination became public"
    revision = _commit(world=world, message="Confidential: acme/beta")
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    row = await opened(world, call=task)
    assert row is not None
    world.github.private.update(alpha=False, beta=True)
    await answer(world, row, ALLOW)
    result = await task
    assert isinstance(result, Refused)
    _private_refusal(text=result.text, location=f"commit {revision[:12]}")
    history, = read_answer_history(db_uri=world.db_uri, owner_user_id="owner",
                                   query=AnswerHistoryQuery(session_id="build-1")).asks
    reason = history.draft_pr.failure.reason.casefold()
    assert "beta" not in reason and "confidential" not in reason
    _nothing_published(world=world)


async def test_an_unreadable_work_item_cannot_bypass_the_hook_scan(world, monkeypatch):
    scope = launch(world, "build-1", harness="claude_code")

    def unreadable(**kwargs):
        raise RuntimeError("confidential work item")

    monkeypatch.setattr(draft_prs, "get_agent_work_item", unreadable)
    async with asyncio.timeout(5):
        _, wait = permission_request(world, scope, "build-1", 3)
        assert asks(world) == []
        decision = (await wait.wait()).body()["hookSpecificOutput"]["decision"]
        assert decision["behavior"] == "deny"
        assert "could not check" in decision["message"] and "confidential" not in decision["message"]
    _nothing_published(world=world)


async def test_a_failed_outgoing_scan_never_opens_a_card_or_exposes_the_git_error(world, tmp_path):
    world.github.private["beta"] = True
    world.github.push_urls["alpha"] = str(tmp_path / "confidential-missing-remote.git")
    scope = launch(world, "build-1")
    result = await asyncio.wait_for(call(world, token(scope, "build-1")), 5)
    assert isinstance(result, Refused)
    assert result.text.startswith("invalid_argument: Cowork could not check all outgoing commit messages")
    assert "confidential" not in result.text
    assert asks(world) == []
    _nothing_published(world=world)


async def test_a_remote_branch_move_can_expose_an_older_message_without_changing_the_local_tip(world):
    world.github.private["beta"] = True
    checkout = world.checkouts["alpha"]
    remote = world.github.remotes["alpha"]
    revision = _commit(world=world, message="Confidential: acme/beta")
    git("push", "--no-verify", str(remote), "HEAD:refs/heads/other", cwd=checkout)
    _commit(world=world, message="Latest change")
    scope = launch(world, "build-1")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    row = await opened(world, call=task)
    assert row is not None
    git("update-ref", "refs/heads/other", git("rev-parse", "main", cwd=checkout), cwd=remote)
    await answer(world, row, ALLOW)
    result = await task
    assert isinstance(result, Refused)
    _private_refusal(text=result.text, location=f"commit {revision[:12]}")
    assert world.github.refs("alpha") == ["refs/heads/other"]
    assert world.github.pushes == [] and world.github.posted == [] and prs(world) == []
