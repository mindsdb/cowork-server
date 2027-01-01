"""``repository_add`` and the Project's Claude Code trust answers: a Claude Code agent's call for a repository the
Project declined for Claude Code is refused before any ask opens, so no folder there reaches the agent, and the agent
reads that the person trusts the repository on the Repositories card first. A Codex agent's call is unaffected."""

import asyncio
import os
from uuid import UUID

import pytest

from cowork.factory import worktrees
from cowork.factory.claude_trust import save_claude_trust
from cowork.factory.contract import ClaudeTrustAnswer, ClaudeTrustTargetKind, ClaudeTrustWrite
from tests.factory.draft_pr_world import answer, launch, opened, token
from tests.factory.test_repository_add import (  # noqa: F401
    ALLOW, SESSION, add, refused_without_ask, repositories, world,
)


def answer_for(world, resource: str, *, trusted: bool) -> None:
    save_claude_trust(db_uri=world.db_uri, project_id=UUID(world.project_id), write=ClaudeTrustWrite(answers=[
        ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.repository, target=resource, trusted=trusted),
    ]))


def start_reader(world, *, harness: str) -> str:
    """Launch the Start work agent on ``harness`` and make its folders, as desktop main does. Answers its MCP token."""
    scope = launch(world, SESSION, flow_agent="start_work", harness=harness, hold=False)
    worktrees.prepare_worktrees(
        db_uri=world.db_uri, owner_user_id="owner", session_id=SESSION, work_item_id=world.item_id,
        flow_agent="start_work", environment={"PATH": os.environ["PATH"]},
    )
    return token(scope, SESSION)


async def test_a_claude_code_agent_is_refused_a_repository_the_project_declined_and_opens_no_ask(world):
    answer_for(world, "client", trusted=False)
    mcp_token = start_reader(world, harness="claude_code")

    reply = await refused_without_ask(world, mcp_token, "client")

    assert reply.text.startswith("claude_trust_declined: "), reply.text
    assert "acme/client" in reply.text and "Repositories card" in reply.text
    assert repositories(world) == ["acme/server"]


@pytest.mark.parametrize(("harness", "trusted"), [
    # A Codex agent never reads the Project's Claude Code answers.
    ("codex_engine", False),
    # A Claude Code agent may ask for a repository the Project trusts, or never answered for.
    ("claude_code", True),
    ("claude_code", None),
])
async def test_the_ask_opens_for_a_codex_agent_or_a_repository_the_project_didnt_decline(world, harness, trusted):
    if trusted is not None:
        answer_for(world, "client", trusted=trusted)
    mcp_token = start_reader(world, harness=harness)

    call = asyncio.create_task(add(world, mcp_token, "client"))
    row = await opened(world, call=call)
    assert row is not None and row.kind == "repository_add"
    await answer(world, row, ALLOW)
    result = (await call).result()

    assert result["repository"] == "acme/client"
    assert repositories(world) == ["acme/server", "acme/client"]
