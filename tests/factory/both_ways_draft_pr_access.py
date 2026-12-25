"""Both ways for ``pr_create_draft`` when the Project's GitHub connection is missing or can't write: one set of calls
on each harness that is offered the tool, recording how often the user is asked, what is pushed and what the agent
reads.

The module imports only what the base commit 2f6dd2870 had. It ran in an export of that commit to capture
fixtures/draft_pr_access_both_ways_2f6dd2870.json, and test_draft_pr_access_both_ways.py runs it at the head and
compares. To capture the base again, export the commit with `git archive`, copy this module, draft_pr_world.py and
tests/support/git_https.py into it, and run this module there as a test file, without xdist, with
DRAFT_PR_ACCESS_CAPTURE naming the fixture's path and DRAFT_PR_ACCESS_COMMIT the full commit.

Must change (``BLOCKED``): no connection can push or open the PR, so the agent must read what is missing, and a call
that could never push must not ask. A connector read there must name the connection too.
Must stay (every other case): a call that worked keeps its one ask, its push and its PR, and a refusal that isn't
about access keeps its code and frees no push.
"""

import asyncio
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from pydantic import BaseModel

from cowork.capability_tokens import SessionScope
from cowork.factory.ask_answers import ReachesPeopleAnswer
from tests.factory.draft_pr_world import (  # noqa: F401 - world is the capture's fixture
    CALL, Refused, World, answer, asks, call, launch, managed_settings, move_repository, permission_request,
    set_connections, short_deadline, token, tool_call, world,
)
from tests.support.git_https import Refusal, git_https_remote

HARNESSES = ("claude_code", "codex_tab", "codex_engine")


class AccessRun(BaseModel):
    case: str
    harness: str
    #: What the agent reads from each call, its first line: the PR, or the refusal.
    results: list[str]
    #: Each draft PR ask's state and answer, in order.
    asks: list[str]
    #: Each answered ask's ``failure``, as ``<missing>: <reason>`` with the reason's first line, in order.
    failures: list[str]
    pushes: int
    posts: int


class AccessRuns(BaseModel):
    commit: str
    runs: list[AccessRun]


async def _ask_and_call(world: World, harness: str, *, decision: str = "allow_once", second: int = 3,
                        scope: SessionScope | None = None, repo: str = "acme/alpha") -> str:
    """One call as the harness makes it: a Claude Code tab's hook first, whose deny ends the call."""
    given = ReachesPeopleAnswer(decision=decision)
    scope = scope or launch(world, "build-1", harness=harness)
    before = len(asks(world))
    if harness == "claude_code":
        _, wait = permission_request(world, scope, "build-1", second, tool_input={**CALL, "repo": repo})
        if len(asks(world)) > before:
            await answer(world, asks(world)[-1], given)
        body = (await wait.wait()).body()["hookSpecificOutput"]["decision"]
        if body["behavior"] == "deny":
            return body["message"]
        result = await call(world, token(scope, "build-1"), repo=repo)
    else:
        task = asyncio.create_task(call(world, token(scope, "build-1"), repo=repo))
        while not task.done() and len(asks(world)) == before:
            await asyncio.sleep(0.01)
        if not task.done():
            await answer(world, asks(world)[-1], given)
        result = await task
    return result.text if isinstance(result, Refused) else f"{result.repo}#{result.number} {result.state}"


def _refusing_remote(refusal: Refusal, *, path: str = "acme/alpha.git",
                     before: Callable[[World], object] = lambda world: None,
                     ) -> Callable[[World, str, pytest.MonkeyPatch], Awaitable[list[str]]]:
    """A push to a remote that answers ``refusal``, at ``path`` on it, after ``before`` set up the world."""
    async def run(world: World, harness: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        monkeypatch.setenv("GIT_SSL_NO_VERIFY", "1")
        before(world)
        with TemporaryDirectory() as folder, git_https_remote(
            folder=Path(folder) / "remote", refusal=refusal, allow_discovery=True,
        ) as github:
            world.github.push_urls["alpha"] = f"{github.origin}/{path}"
            result = await _ask_and_call(world, harness)
            if world.github.pushes:
                assert f"/{path}/info/refs?service=git-receive-pack" in github.seen
            return [result]
    return run


def _remote_hook(text: str) -> Callable[[World, str, pytest.MonkeyPatch], Awaitable[list[str]]]:
    async def run(world: World, harness: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        hook = world.github.remotes["alpha"] / "hooks" / "pre-receive"
        hook.write_text(f"#!/bin/sh\necho '{text}' >&2\nexit 1\n", encoding="utf-8", newline="\n")
        hook.chmod(0o755)
        return [await _ask_and_call(world, harness)]
    return run


def _connections(*names: str) -> Callable[[World, str, pytest.MonkeyPatch], Awaitable[list[str]]]:
    async def run(world: World, harness: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        set_connections(world, *names)
        return [await _ask_and_call(world, harness)]
    return run


def _pr_refused(status: int, message: str) -> Callable[[World, str, pytest.MonkeyPatch], Awaitable[list[str]]]:
    async def run(world: World, harness: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        world.github.denied["alpha"] = (status, message)
        return [await _ask_and_call(world, harness)]
    return run


def _pr_read_refused(status: int, message: str) -> Callable[[World, str, pytest.MonkeyPatch], Awaitable[list[str]]]:
    async def run(world: World, harness: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        world.github.denied_reads["alpha"] = (status, message)
        return [await _ask_and_call(world, harness)]
    return run


def _stored(fields: dict | None) -> Callable[[World, str, pytest.MonkeyPatch], Awaitable[list[str]]]:
    """The Project's connection ``work`` as Connect Apps and Data saves it: None when it is gone."""
    async def run(world: World, harness: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        world.github.stored["work"] = fields
        return [await _ask_and_call(world, harness)]
    return run


async def _not_github(world: World, harness: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """``alpha`` is on a self-hosted Git server, and the user's only GitHub connection is for github.com."""
    move_repository(world, "alpha", "https://git.acme.com/acme/alpha.git")
    world.github.accounts = ["work"]
    return [await _ask_and_call(world, harness)]


async def _managed_rules_only(world: World, harness: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """No connection, in a launch whose organization's managed Claude Code settings drop the ask rules."""
    set_connections(world)
    scope = launch(world, "build-1", harness=harness)
    managed_settings(world, scope, "build-1", settings={"allowManagedPermissionRulesOnly": True})
    return [await _ask_and_call(world, harness, scope=scope)]


def _cant_push(world: World) -> None:
    world.github.can_push["alpha"] = False


def _signed_out(world: World) -> None:
    world.github.repository_refused["alpha"] = (401, "Bad credentials")


async def _allow(world: World, harness: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    return [await _ask_and_call(world, harness)]


async def _allow_twice(world: World, harness: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    scope = launch(world, "build-1", harness=harness)
    return [await _ask_and_call(world, harness, scope=scope), await _ask_and_call(world, harness, scope=scope, second=9)]


async def _deny(world: World, harness: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    return [await _ask_and_call(world, harness, decision="deny")]


async def _unanswered(world: World, harness: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    short_deadline(monkeypatch)
    result = await call(world, token(launch(world, "build-1", harness=harness), "build-1"))
    return [result.text if isinstance(result, Refused) else "opened"]


async def _connected_after_a_refusal(world: World, harness: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The user picks the account after the first refusal, and the agent calls again."""
    scope = launch(world, "build-1", harness=harness)
    set_connections(world)
    first = await _ask_and_call(world, harness, scope=scope)
    set_connections(world, "work")
    return [first, await _ask_and_call(world, harness, scope=scope, second=9)]


async def _unknown_repository(world: World, harness: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    result = await call(world, token(launch(world, "build-1", harness=harness), "build-1"), repo="acme/elsewhere")
    return [result.text if isinstance(result, Refused) else "opened"]


async def _other_repository(world: World, harness: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """``alpha`` names an account the Project dropped, and the call is for ``beta``, which has its own."""
    set_connections(world, "work", alpha="gone")
    return [await _ask_and_call(world, harness, repo="acme/beta")]


def _read(repo: str) -> Callable[[World, str, pytest.MonkeyPatch], Awaitable[list[str]]]:
    """A connector read of ``repo``, in a Project with no GitHub connection."""
    async def run(world: World, harness: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        set_connections(world)
        mcp = token(launch(world, "build-1", harness=harness), "build-1")
        reply = await tool_call(world, mcp, "github_pr_status", {"repo": repo, "number": 5})
        return [reply["result"]["content"][0]["text"]]
    return run


BLOCKED: dict[str, Callable[[World, str, pytest.MonkeyPatch], Awaitable[list[str]]]] = {
    "no_connection": _connections(),
    "two_connections_none_picked": _connections("work", "personal"),
    "read_only_push": _refusing_remote(Refusal(status=403, text="Permission to acme/alpha.git denied to octocat.")),
    "expired_sign_in": _refusing_remote(Refusal(status=401)),
    "organization_blocks_the_app": _refusing_remote(Refusal(status=403, text=(
        "Although you appear to have the correct authorization credentials, the `acme` organization has enabled OAuth"
        " App access restrictions, meaning that data access to third-parties is limited."))),
    "workflow_file": _remote_hook(
        "refusing to allow an OAuth App to create or update workflow .github/workflows/ci.yml without workflow scope"),
    "pr_permission_missing": _pr_refused(403, "Resource not accessible by personal access token"),
    "pr_scope_missing": _pr_refused(404, "Not Found"),
    "pr_unknown_refusal": _pr_refused(403, "Organization policy forbids it."),
    "pr_read_permission_missing": _pr_read_refused(403, "Resource not accessible by personal access token"),
    "pr_read_scope_missing": _pr_read_refused(404, "Not Found"),
    "read_with_no_connection": _read("acme/alpha"),
    "archived_in_the_name": _refusing_remote(Refusal(status=403), path="acme/archived-docs.git"),
    "deleted_connection": _stored(None),
    "needs_reconnect": _stored({"access_token": "work-fixture", "status": "needs_reconnect"}),
    "not_github": _not_github,
    "push_permission_false": _refusing_remote(
        Refusal(status=403, text="Permission to acme/alpha.git denied to octocat."), before=_cant_push),
    "repository_read_signed_out": _refusing_remote(Refusal(status=401), before=_signed_out),
    "managed_rules_only": _managed_rules_only,
}
CASES = {
    **BLOCKED,
    "connected_after_a_refusal": _connected_after_a_refusal,
    "allow": _allow,
    "allow_twice": _allow_twice,
    "one_connection_not_picked": _connections("work"),
    "other_repository": _other_repository,
    "deny": _deny,
    "unanswered": _unanswered,
    "branch_rule": _remote_hook("policy: denied"),
    "rate_limit": _pr_refused(403, "API rate limit exceeded for user ID 1."),
    "archived_push": _refusing_remote(Refusal(status=403, text="This repository was archived so it is read-only.")),
    "archived_pr": _pr_refused(403, "Repository was archived so is read-only."),
    "network_not_allowed": _refusing_remote(Refusal(status=403, text=(
        "Although you appear to have the correct authorization credentials, the `acme` organization has an IP allow"
        " list enabled, and your IP address is not permitted to access this resource."))),
    "unknown_repository": _unknown_repository,
    "read_outside_the_project": _read("acme/elsewhere"),
}


async def run_case(world: World, case: str, harness: str, monkeypatch: pytest.MonkeyPatch) -> AccessRun:
    results = await CASES[case](world, harness, monkeypatch)
    rows = asks(world)
    return AccessRun(
        case=case, harness=harness, results=[result.splitlines()[0].rstrip() for result in results],
        asks=[f"{row.state} {row.decision}" for row in rows],
        failures=[f"{failure['missing']}: {failure['reason'].splitlines()[0].rstrip()}" for row in rows
                  if (failure := (row.draft_pr or {}).get("failure")) is not None],
        pushes=len(world.github.pushes), posts=len(world.github.posted),
    )


CAPTURE_PATH_VAR = "DRAFT_PR_ACCESS_CAPTURE"
CAPTURE_COMMIT_VAR = "DRAFT_PR_ACCESS_COMMIT"
_captured: list[AccessRun] = []


@pytest.fixture(scope="module")
def _capture_file():
    """Write the fixture once every case ran, and nothing when one failed or was left out."""
    yield
    if len(_captured) == len(CASES) * len(HARNESSES):
        runs = AccessRuns(commit=os.environ[CAPTURE_COMMIT_VAR], runs=_captured)
        Path(os.environ[CAPTURE_PATH_VAR]).write_text(runs.model_dump_json(indent=1) + "\n", encoding="utf-8")


@pytest.mark.skipif(CAPTURE_PATH_VAR not in os.environ, reason=f"captures the fixture only with {CAPTURE_PATH_VAR} set")
@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize("case", list(CASES))
async def test_capture_runs(world, monkeypatch, _capture_file, case, harness):  # noqa: F811
    _captured.append(await run_case(world, case, harness, monkeypatch))
