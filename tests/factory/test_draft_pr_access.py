"""``pr_create_draft`` when the Project's GitHub connection is missing or can't write: no ask that could never push, a
refusal that names what is missing, the same reason on the answered ask, and the user's own git only on a harness that
asks before each command."""

import asyncio

import pytest
from sqlmodel import select

from cowork.coding.integrations import DeveloperConnectionUnusable
from cowork.coding.workspace import WorkspaceError
from cowork.factory import draft_prs
from cowork.factory.ask_answers import ReachesPeopleAnswer
from cowork.factory.ask_records import DraftPrFailure
from cowork.factory.draft_pr_access import ASKS_BEFORE_PUSH, push_missing
from cowork.factory.models import FactoryWorkItemRepositoryRow
from cowork.factory.schemas import AnswerHistoryQuery
from cowork.factory.snapshot import read_answer_history
from cowork.factory.write_path import write_transaction
from tests.factory import draft_pr_world
from tests.factory.draft_pr_world import (
    BRANCH, CALL, Refused, answer, asks, call, launch, opened, permission_request, set_connections, short_deadline,
    token,
)
from tests.support.git_https import Refusal, git_https_remote

world = draft_pr_world.world
ALLOW = ReachesPeopleAnswer(decision="allow_once")
DENY = ReachesPeopleAnswer(decision="deny")
TAB_PUSH = (f"Tell the user what is missing. For this repository you may now push {BRANCH} with `git push` and open the"
            f" draft PR with `gh pr create --draft --head {BRANCH}`, each as a plain command: the user is asked before"
            " each one. Stop if they deny it.")
TAB_PR = (f"Tell the user what is missing. For this repository you may now open the draft PR with `gh pr create --draft"
          f" --head {BRANCH}`, each as a plain command: the user is asked before each one. Stop if they deny it.")
NO_PUSH = ("Don't push with git or gh: here neither would ask the user first. Keep the commits local and tell the user"
           " what is missing.")
NO_CONNECTION = ("acme/alpha has no GitHub connection in this project, so Cowork can't push to it. The user can pick one"
                 " in Project settings.")
NO_CONTENTS = ("This project's GitHub connection can't push to acme/alpha. Its account needs write access to the"
               " repository, and its token needs Contents: Read and write, or the repo scope on a classic token.")
NO_PULL_REQUESTS = ("The push landed, but this project's GitHub connection can't open a PR on acme/alpha. Its token needs"
                    " Pull requests: Read and write, or the repo scope on a classic token.")
#: GitHub's own answers to a push over HTTPS.
READ_ONLY = Refusal(status=403, text="Permission to acme/alpha.git denied to octocat.")
ORGANIZATION = Refusal(status=403, text=(
    "Although you appear to have the correct authorization credentials, the `acme` organization has enabled OAuth App"
    " access restrictions, meaning that data access to third-parties is limited."))


def own_git(harness: str) -> str:
    return TAB_PUSH if harness in ASKS_BEFORE_PUSH else NO_PUSH


async def allowed_call(world, scope) -> Refused | draft_prs.DraftPrResult:
    """One call and the window's Allow once, on the tab hook's card or on the call's own."""
    if scope.harness == "claude_code":
        _, wait = permission_request(world, scope, "build-1", 3)
        row, = asks(world)
        await answer(world, row, ALLOW)
        assert (await wait.wait()).body()["hookSpecificOutput"]["decision"]["behavior"] == "allow"
        return await call(world, token(scope, "build-1"))
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), ALLOW)
    return await task


@pytest.mark.parametrize(("names", "code"), [((), "connection_missing"), (("work", "personal"), "connection_ambiguous")])
@pytest.mark.parametrize("harness", ["claude_code", "codex_tab", "codex_engine"])
async def test_a_repository_with_no_connection_is_refused_with_no_ask(world, harness, names, code):
    set_connections(world, *names)
    scope = launch(world, "build-1", harness=harness)
    assert await call(world, token(scope, "build-1")) == Refused(f"{code}: {NO_CONNECTION} {own_git(harness)}")
    assert asks(world) == [] and world.github.pushes == []


async def test_a_tabs_hook_denies_a_call_with_no_connection_and_opens_no_ask(world):
    set_connections(world)
    scope = launch(world, "build-1", harness="claude_code")
    for second in (3, 5):
        stored, wait = permission_request(world, scope, "build-1", second)
        assert stored and (await wait.wait()).body() == {"hookSpecificOutput": {
            "hookEventName": "PermissionRequest",
            "decision": {"behavior": "deny", "message": f"connection_missing: {NO_CONNECTION} {TAB_PUSH}"},
        }}
        await wait.disconnect()
    assert asks(world) == []


async def test_the_hook_leaves_every_other_refusal_to_the_tool(world):
    """Only a missing connection answers the hook. A call the tool would refuse for its arguments still opens the
    tab's ask, with no word about the user's own git."""
    with write_transaction(db_uri=world.db_uri) as db:
        db.exec(select(FactoryWorkItemRepositoryRow).where(
            FactoryWorkItemRepositoryRow.work_item_id == world.item_id, FactoryWorkItemRepositoryRow.resource_id == "alpha",
        )).one().base_branch = "develop"
    set_connections(world)
    scope = launch(world, "build-1", harness="claude_code")
    permission_request(world, scope, "build-1", 3)
    row, = asks(world)
    assert row.kind == "reaches_people"
    assert await call(world, token(scope, "build-1")) == Refused(
        "invalid_argument: base must be acme/alpha's base branch, develop",
    )


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab", "codex_engine"])
async def test_a_read_only_connection_names_the_permission_on_the_ask_and_to_the_agent(
    world, monkeypatch, tmp_path, harness,
):
    monkeypatch.setenv("GIT_SSL_NO_VERIFY", "1")
    with git_https_remote(folder=tmp_path / "remote", refusal=READ_ONLY) as github:
        world.github.push_urls["alpha"] = f"{github.origin}/acme/alpha.git"
        refused = await allowed_call(world, launch(world, "build-1", harness=harness))
        assert github.seen, "the push never reached the remote"
    assert refused == Refused(f"no_write_access: {NO_CONTENTS} {own_git(harness)}")
    assert world.github.posted == []
    ask, = read_answer_history(db_uri=world.db_uri, owner_user_id="owner",
                               query=AnswerHistoryQuery(session_id="build-1")).asks
    assert (ask.state, ask.decision) == ("answered", "allow_once")
    assert ask.draft_pr.failure == DraftPrFailure(missing="contents", reason=NO_CONTENTS)


async def test_an_organization_that_blocks_the_app_is_named(world, monkeypatch, tmp_path):
    monkeypatch.setenv("GIT_SSL_NO_VERIFY", "1")
    with git_https_remote(folder=tmp_path / "remote", refusal=ORGANIZATION) as github:
        world.github.push_urls["alpha"] = f"{github.origin}/acme/alpha.git"
        refused = await allowed_call(world, launch(world, "build-1"))
    assert refused.text.startswith("no_write_access: The acme organization on GitHub hasn't let this project's GitHub")
    row, = asks(world)
    assert row.draft_pr["failure"]["missing"] == "organization"


@pytest.mark.parametrize(("harness", "line"), [("claude_code", TAB_PR), ("codex_engine", NO_PUSH)])
@pytest.mark.parametrize("denied", [
    (403, "Resource not accessible by personal access token"), (404, "Not Found"),
], ids=["fine-grained", "scope"])
async def test_a_connection_that_cant_open_a_pr_is_named_after_the_push_landed(world, harness, line, denied):
    world.github.denied["alpha"] = denied
    refused = await allowed_call(world, launch(world, "build-1", harness=harness))
    assert refused == Refused(f"no_write_access: {NO_PULL_REQUESTS} {line}")
    assert world.github.tip("alpha") is not None
    row, = asks(world)
    assert row.draft_pr["failure"] == {"missing": "pull_requests", "reason": NO_PULL_REQUESTS}


@pytest.mark.parametrize("message", [
    "API rate limit exceeded for user ID 1.", "Repository was archived so is read-only.",
], ids=["rate-limit", "archived"])
async def test_a_refusal_any_connection_gets_names_no_permission_and_frees_no_push(world, message):
    world.github.denied["alpha"] = (403, message)
    refused = await allowed_call(world, launch(world, "build-1", harness="claude_code"))
    assert refused == Refused(f"provider_unavailable: GitHub refused the draft PR: {message}")
    row, = asks(world)
    assert row.draft_pr["failure"] == {"missing": None, "reason": f"GitHub refused the draft PR: {message}"}


async def test_any_other_failed_push_keeps_its_reason_on_the_ask_and_frees_no_push(world):
    remote_hook = world.github.remotes["alpha"] / "hooks" / "pre-receive"
    remote_hook.write_text("#!/bin/sh\necho 'policy: denied' >&2\nexit 1\n", encoding="utf-8", newline="\n")
    remote_hook.chmod(0o755)
    refused = await allowed_call(world, launch(world, "build-1", harness="claude_code"))
    assert refused.text.startswith("push_failed: ") and "gh pr create" not in refused.text
    row, = asks(world)
    assert row.draft_pr["failure"]["missing"] is None and "policy: denied" in row.draft_pr["failure"]["reason"]


async def test_a_deny_and_an_unanswered_ask_free_no_push_and_record_no_failure(world, monkeypatch):
    scope = launch(world, "build-1", harness="codex_tab")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), DENY)
    assert await task == Refused("ask_denied")
    short_deadline(monkeypatch)
    assert await call(world, token(scope, "build-1")) == Refused("no_answer")
    requests = [row for row in asks(world) if row.kind == "reaches_people"]
    assert all("failure" not in row.draft_pr for row in requests) and world.github.pushes == []


async def test_an_opened_pr_records_no_failure(world):
    assert (await allowed_call(world, launch(world, "build-1", harness="claude_code"))).number == 100
    row, = asks(world)
    assert row.draft_pr == {**CALL, "agent": "build"}


@pytest.mark.parametrize(("text", "missing"), [
    ("remote: Permission to acme/alpha.git denied to octocat.\nfatal: unable to access 'https://github.com/acme/alpha.git/':"
     " The requested URL returned error: 403", "contents"),
    ("remote: Write access to repository not granted.\nfatal: unable to access 'https://github.com/acme/alpha.git/': The"
     " requested URL returned error: 403", "contents"),
    ("remote: Repository not found.\nfatal: repository 'https://github.com/acme/alpha.git/' not found", "contents"),
    ("remote: Invalid username or token. Password authentication is not supported for Git operations.\nfatal:"
     " Authentication failed for 'https://github.com/acme/alpha.git/'", "sign_in"),
    ("remote: The `acme' organization has enabled or enforced SAML SSO.\nfatal: unable to access"
     " 'https://github.com/acme/alpha.git/': The requested URL returned error: 403", "organization"),
    (" ! [remote rejected] work -> work (refusing to allow an OAuth App to create or update workflow"
     " `.github/workflows/ci.yml` without `workflow` scope)", "workflow"),
    # None of these is about the connection's access, and the user's own git would meet each one too.
    ("remote: This repository was archived so it is read-only.\nfatal: unable to access"
     " 'https://github.com/acme/alpha.git/': The requested URL returned error: 403", None),
    ("remote: Although you appear to have the correct authorization credentials, the `acme` organization has an IP allow"
     " list enabled, and your IP address is not permitted to access this resource.\nfatal: unable to access"
     " 'https://github.com/acme/alpha.git/': The requested URL returned error: 403", None),
    ("remote: You have exceeded a secondary rate limit.\nfatal: unable to access 'https://github.com/acme/alpha.git/':"
     " The requested URL returned error: 403", None),
    (" ! [remote rejected] main -> main (protected branch hook declined)", None),
    (" ! [rejected] work -> work (non-fast-forward)", None),
    ("fatal: unable to access 'https://github.com/acme/alpha.git/': Could not resolve host: github.com", None),
    ("fatal: unable to access 'https://github.com/acme/alpha.git/': The requested URL returned error: 503", None),
    ("The commit to publish is no longer in the task's repository", None),
])
def test_what_a_failed_push_lacks(text, missing):
    assert push_missing(error=WorkspaceError(text)) == missing


def test_a_connection_that_needs_a_reconnect_lacks_its_sign_in():
    assert push_missing(error=DeveloperConnectionUnusable("Reconnect GitHub before using this project source")) == "sign_in"
