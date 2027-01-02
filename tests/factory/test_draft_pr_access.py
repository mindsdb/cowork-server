"""``pr_create_draft`` when the Project's GitHub connection is missing or can't write: no ask that could never push, a
refusal that names what is missing, the same reason on the answered ask, and the user's own git only on a harness that
asks before each command."""

import asyncio
import json
import logging
from functools import partial

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlmodel import select

from cowork.api.v1.endpoints.connectors import connections as connection_routes
from cowork.coding.integrations import DeveloperAccessRefused, DeveloperConnectionUnusable
from cowork.coding.project_models import RepositoryResource
from cowork.coding.work_discovery import DeveloperItemNotFound
from cowork.coding.workspace import WorkspaceError
from cowork.db import session as db_session
from cowork.factory import draft_prs
from cowork.factory.ask_answers import ReachesPeopleAnswer
from cowork.factory.ask_records import DraftPrFailure
from cowork.factory.credentials import MCP_HOOKS_PATH, MCP_TOKEN_HEADER
from cowork.factory.draft_pr_access import (
    ASKS_BEFORE_PUSH, Lack, OwnGit, connection_gone_reason, connection_host_reason, connection_twice_reason,
    git_summary, missing_reason, not_github_reason, own_git_line, pr_missing, push_missing, reconnect_reason,
)
from cowork.factory.mcp_bridge import NO_DECISION
from cowork.factory.models import FactoryWorkItemRepositoryRow
from cowork.factory.schemas import AnswerHistoryQuery
from cowork.factory.snapshot import read_answer_history
from cowork.factory.write_path import write_transaction
from cowork.models.custom_connector import CustomConnector
from cowork.services.connectors.connections import ConnectionsService
from cowork.services.connectors.developer_validation import validate_developer_connection
from cowork.services.connectors.sealed_vault import SealedRecordError
from tests.factory import draft_pr_world
from tests.factory.draft_pr_world import (
    BRANCH, BRIDGE, CALL, FIXTURES, Refused, answer, asks, call, launch, make_pr_fix, managed_settings, move_repository,
    opened, permission_request, set_connections, short_deadline, token,
)
from tests.support.git_https import Refusal, git_https_remote

world = draft_pr_world.world
ALLOW = ReachesPeopleAnswer(decision="allow_once")
DENY = ReachesPeopleAnswer(decision="deny")
NO_CONNECTION = ("acme/alpha has no GitHub connection in this project, so Cowork can't push to it. The user can pick one"
                 " in Project settings.")
NO_CONTENTS = ("This project's GitHub connection can't push to acme/alpha. Its account needs write access to the"
               " repository, and its token needs Contents: Read and write, or the repo scope on a classic token.")
NO_PULL_REQUESTS = ("The push landed, but this project's GitHub connection can't open a PR on acme/alpha. Its token needs"
                    " Pull requests: Read and write, or the repo scope on a classic token.")
SIGNED_OUT = ("GitHub no longer accepts this project's GitHub connection for acme/alpha. The user can reconnect GitHub in"
              " Connect Apps and Data.")
#: The own-git line a Claude Code tab reads before any push, word for word.
TAB_PUSH = (
    "Tell the user what is missing. You may push with the user's own git: `git push <remote>"
    " work/feature:refs/heads/work/feature`, where `<remote>` is your worktree's remote whose URL is"
    " https://github.com/acme/alpha. If the branch already has an open PR, the push updates it, and you run no gh"
    " command. If it has none yet, write the PR's body to a file outside your worktree and run `gh pr create --draft"
    " --repo acme/alpha --base main --head work/feature --title 'Add retry to the sync job' --body-file <file>`, with"
    " `<file>` that file's path. Use the title and body you gave pr_create_draft. Show the user that body in your reply,"
    " since the command's ask shows only the file's name. A public repository's PR may not name a private repository"
    " of the work item. Run each"
    " command as a plain command. Each command asks the user first or is refused: if the user denies it, or it is"
    " refused with no ask, keep the commits local and tell the user. This holds for acme/alpha and work/feature only,"
    " until the project's GitHub"
    " connection can push, so call pr_create_draft first for each later push. Cowork shows a PR opened with the user's"
    " own gh on the work item only once the project's GitHub connection works, so give the user its URL."
)
NO_PUSH = ("Don't push with git or gh from here. Keep the commits local and tell the user"
           " what is missing.")
MANAGED = ("Don't push with git or gh: the organization's managed Claude Code settings stop Cowork from asking the user"
           " before each push. Keep the commits local and tell the user what is missing. Say that those settings are"
           " why.")
MANAGED_PUSHED = ("Don't push with git or gh: the organization's managed Claude Code settings stop Cowork from"
                  " asking the user before each push. Tell the user what is missing, and that the branch is pushed with"
                  " no PR. Say that those settings are why.")
#: GitHub's own answers to a push over HTTPS.
READ_ONLY = Refusal(status=403, text="Permission to acme/alpha.git denied to octocat.")
ORGANIZATION = Refusal(status=403, text=(
    "Although you appear to have the correct authorization credentials, the `acme` organization has enabled OAuth App"
    " access restrictions, meaning that data access to third-parties is limited."))


def own(harness: str, *, asks_hold: bool = True, prs: tuple[int, ...] = ()) -> OwnGit:
    return OwnGit(harness=harness, asks_hold=asks_hold, repo="acme/alpha", origin="https://github.com", head=BRANCH,
                  base="main", title=CALL["title"], body_tail="", shares_item=True, prs=prs)


def own_git(harness: str, *, pushed: bool = False, prs: tuple[int, ...] = ()) -> str:
    return own_git_line(own=own(harness, prs=prs), pushed=pushed)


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


async def hook_deny(world, scope) -> str | None:
    """The tab hook's deny message for the recorded call, or None when it opened a card."""
    _, wait = permission_request(world, scope, "build-1", 3)
    if asks(world):
        await wait.disconnect()
        return None
    return (await wait.wait()).body()["hookSpecificOutput"]["decision"]["message"]


def failure(world) -> DraftPrFailure:
    ask, = read_answer_history(db_uri=world.db_uri, owner_user_id="owner",
                               query=AnswerHistoryQuery(session_id="build-1")).asks
    assert (ask.state, ask.decision) == ("answered", "allow_once")
    return ask.draft_pr.failure


def test_the_own_git_line_names_each_command_in_full():
    assert own_git("claude_code") == TAB_PUSH
    assert own_git("codex_engine") == NO_PUSH
    # A Codex tab's sandbox has no network.
    assert own_git("codex_tab") == TAB_PUSH.replace(
        " Run each command", " Request escalated permissions for each command, since your sandbox has no network. Run"
        " each command",
    )


def test_the_own_git_line_quotes_what_the_shell_would_read_and_names_the_host():
    line = own_git_line(own=OwnGit(
        harness="claude_code", asks_hold=True, repo="acme/alpha", origin="https://github.acme.com:8443",
        head="fix/it's", base="release/1.2", title='Fix "$(rm -rf ~)" `now`',
        body_tail="\n\nDepends-On: https://github.acme.com:8443/acme/beta/pull/3", shares_item=False,
    ), pushed=False)
    assert "`git push <remote> 'fix/it'\"'\"'s:refs/heads/fix/it'\"'\"'s'`" in line
    assert ("`` gh pr create --draft --repo github.acme.com:8443/acme/alpha --base release/1.2 --head"
            " 'fix/it'\"'\"'s' --title 'Fix \"$(rm -rf ~)\" `now`' --body-file <file> ``") in line
    assert ("end the body with a blank line and `Depends-On: https://github.acme.com:8443/acme/beta/pull/3`, each on a"
            " line of its own") in line
    assert "private repository" not in line


def test_after_a_push_that_landed_the_line_names_only_the_pr_step():
    line = own_git("claude_code", pushed=True)
    assert "git push" not in line and line.count("gh pr create") == 1
    assert line.startswith("Tell the user what is missing. Cowork's push of work/feature landed. If the branch"
                           " already has an open PR, that PR has the push, and you run nothing. If it has none yet,"
                           " you may open it with the user's own gh: ")
    assert "if the user denies it, or it is refused with no ask, stop and tell the user." in line
    assert own_git("codex_engine", pushed=True) == (
        "Don't push with git or gh from here. Tell the user what is missing, and that the"
        " branch is pushed with no PR.")


def test_a_branch_whose_open_pr_cowork_knows_names_that_pr_and_only_the_push():
    line = own_git("claude_code", prs=(100,))
    assert "gh pr create" not in line and "private repository" not in line and "own gh" not in line
    assert line.startswith(
        "Tell the user what is missing. You may push with the user's own git: `git push <remote>"
        " work/feature:refs/heads/work/feature`, where `<remote>` is your worktree's remote whose URL is"
        " https://github.com/acme/alpha. The push updates acme/alpha#100, so run no gh command. Run each command as a"
        " plain command. Each command asks the user first or is refused: ")
    assert own_git("claude_code", pushed=True, prs=(100,)) == (
        "Tell the user what is missing. Cowork's push of work/feature landed on acme/alpha#100, so nothing more needs to"
        " run.")
    assert own_git("codex_engine", pushed=True, prs=(100,)) == (
        "Don't push with git or gh from here. Tell the user what is missing, and that the"
        " push landed on acme/alpha#100.")


@pytest.mark.parametrize(("names", "code"), [((), "connection_missing"), (("work", "personal"), "connection_ambiguous")])
@pytest.mark.parametrize("harness", ["claude_code", "codex_tab", "codex_engine"])
async def test_a_repository_with_no_connection_is_refused_with_no_ask(world, harness, names, code):
    set_connections(world, *names)
    scope = launch(world, "build-1", harness=harness)
    assert await call(world, token(scope, "build-1")) == Refused(f"{code}: {NO_CONNECTION} {own_git(harness)}")
    assert asks(world) == [] and world.github.pushes == []


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab", "codex_engine"])
async def test_a_repository_the_project_holds_twice_is_refused_with_no_ask(
    world, add_work_item_project_resources, harness,
):
    add_work_item_project_resources(RepositoryResource(
        id="alpha-personal", name="alpha-personal", source_url="git@github.com:acme/alpha.git",
        default_branch="main", connector_name="personal",
    ))
    set_connections(world, "work", "personal", alpha="work")
    scope = launch(world, "build-1", harness=harness)
    assert await call(world, token(scope, "build-1")) == Refused(
        f"connection_ambiguous: {connection_twice_reason(repo='acme/alpha')} {own_git(harness)}",
    )
    assert connection_twice_reason(repo="acme/alpha") == (
        "acme/alpha is in this project more than once, with different GitHub hosts or accounts, so Cowork can't tell"
        " which one to push with. The user can keep one in Project settings.")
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


async def test_an_invalid_base_cannot_skip_the_hook_check_and_a_late_change_stays_on_the_card(world):
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3)
    row, = asks(world)
    assert row.kind == "reaches_people"
    with write_transaction(db_uri=world.db_uri) as db:
        db.exec(select(FactoryWorkItemRepositoryRow).where(
            FactoryWorkItemRepositoryRow.work_item_id == world.item_id, FactoryWorkItemRepositoryRow.resource_id == "alpha",
        )).one().base_branch = "develop"
    set_connections(world)
    await answer(world, row, ALLOW)
    assert (await wait.wait()).body()["hookSpecificOutput"]["decision"]["behavior"] == "allow"
    assert await call(world, token(scope, "build-1")) == Refused(
        "invalid_argument: base must be acme/alpha's base branch, develop",
    )
    # The tool refused after the card's Allow once, and the card keeps why.
    assert failure(world) == DraftPrFailure(reason=(
        "The agent asked for a PR into main, but acme/alpha's base branch is develop, so Cowork pushed nothing."
    ))

    _, retry = permission_request(world, scope, "build-1", 4)
    decision = (await retry.wait()).body()["hookSpecificOutput"]["decision"]
    assert decision == {"behavior": "deny", "message": "invalid_argument: base must be acme/alpha's base branch, develop"}
    assert [ask.ask_id for ask in asks(world)] == [row.ask_id]


async def test_the_hook_leaves_a_call_from_an_agent_the_tool_refuses_to_the_tool(world):
    set_connections(world)
    scope = launch(world, "plan-1", flow_agent="start_work", harness="claude_code")
    _, wait = permission_request(world, scope, "plan-1", 3)
    # A deny would have opened no ask.
    assert len(asks(world)) == 1
    if wait is not None:
        await wait.disconnect()


async def test_an_agent_that_holds_no_worktree_is_never_told_it_may_push(world):
    set_connections(world)
    scope = launch(world, "build-1", harness="codex_tab", hold=False)
    assert await call(world, token(scope, "build-1")) == Refused(
        f"invalid_argument: you hold no worktree of acme/alpha on {BRANCH}",
    )


@pytest.mark.parametrize(("stored", "code", "reason"), [
    (None, "connection_missing", connection_gone_reason(repo="acme/alpha")),
    ({"access_token": "work-fixture", "status": "needs_reconnect"}, "no_write_access", reconnect_reason(repo="acme/alpha")),
    ({"access_token": "work-fixture", "base_url": "https://github.acme.com"}, "connection_missing",
     connection_host_reason(repo="acme/alpha", connection_host="github.acme.com", repository_host="github.com")),
], ids=["deleted", "needs-reconnect", "other-host"])
@pytest.mark.parametrize("harness", ["claude_code", "codex_tab", "codex_engine"])
async def test_a_connection_cowork_already_knows_is_unusable_is_refused_with_no_ask(world, harness, stored, code,
                                                                                    reason):
    world.github.stored["work"] = stored
    scope = launch(world, "build-1", harness=harness)
    expected = f"{code}: {reason} {own_git(harness)}"
    if harness == "claude_code":
        assert await hook_deny(world, scope) == expected
    assert await call(world, token(scope, "build-1")) == Refused(expected)
    assert asks(world) == [] and world.github.pushes == [] and world.github.requests == []


def test_each_unusable_connection_says_where_the_user_fixes_it():
    assert connection_gone_reason(repo="acme/alpha") == (
        "The GitHub connection this project uses for acme/alpha is no longer in Connect Apps and Data, so Cowork can't"
        " push to it. The user can pick another one in Project settings.")
    assert reconnect_reason(repo="acme/alpha") == (
        "This project's GitHub connection for acme/alpha needs a reconnect, so Cowork can't push to it. The user can"
        " reconnect GitHub in Connect Apps and Data.")
    assert connection_host_reason(repo="acme/alpha", connection_host="github.acme.com", repository_host="github.com") == (
        "This project's GitHub connection for acme/alpha signs in to github.acme.com, not github.com, so Cowork can't"
        " push to it. The user can pick a connection for github.com in Project settings.")


@pytest.mark.parametrize(("source_url", "host", "provider"), [
    ("https://git.acme.com/acme/alpha.git", "git.acme.com", "git"),
    ("https://gitlab.com/acme/alpha.git", "gitlab.com", "gitlab"),
    ("git@bitbucket.org:acme/alpha.git", "bitbucket.org", "bitbucket"),
], ids=["self-hosted", "gitlab", "bitbucket"])
@pytest.mark.parametrize("harness", ["claude_code", "codex_tab", "codex_engine"])
async def test_a_repository_on_a_host_that_isnt_github_frees_nothing(world, harness, source_url, host, provider):
    move_repository(world, "alpha", source_url)
    # Only a host Cowork doesn't know reads the user's GitHub connections, since it may be a GitHub Enterprise Server.
    world.github.accounts = ["work"] if provider == "git" else None
    scope = launch(world, "build-1", harness=harness)
    reason = not_github_reason(repo="acme/alpha", host=host, provider=provider)
    expected = f"out_of_scope: {reason} Keep the commits local and tell the user; don't push them with git or gh."
    if harness == "claude_code":
        assert await hook_deny(world, scope) == expected
    assert await call(world, token(scope, "build-1")) == Refused(expected)
    assert asks(world) == [] and world.github.pushes == []


def test_only_a_host_cowork_doesnt_know_may_be_a_github_enterprise_server():
    assert not_github_reason(repo="acme/alpha", host="git.acme.com", provider="git") == (
        "acme/alpha is on git.acme.com, and none of the user's GitHub connections signs in there. Cowork opens draft PRs"
        " only on GitHub, so if git.acme.com is a GitHub Enterprise Server, the user can connect GitHub for it in"
        " Connect Apps and Data.")
    assert not_github_reason(repo="acme/alpha", host="gitlab.com", provider="gitlab") == (
        "acme/alpha is on gitlab.com, and Cowork opens draft PRs only on GitHub.")


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
async def test_an_unreadable_saved_connection_stops_the_hook_before_a_card(world, monkeypatch, caplog, harness):
    """The tab cannot ask for approval of a request whose outgoing commits Cowork cannot check."""
    def integrations(scope):
        service = world.github.integrations(scope)

        def unopenable(provider, name):
            raise SealedRecordError(connection=f"{provider}/{name}", cause="its access_token field isn't sealed")
        service.connections.runtime_fields = unopenable
        return service
    monkeypatch.setattr(draft_prs, "DeveloperIntegrationService", integrations)
    scope = launch(world, "build-1", harness=harness, harness_version="0.173.0" if harness == "codex_tab" else None)
    with caplog.at_level(logging.ERROR, logger="cowork.factory.draft_prs"):
        if harness == "claude_code":
            assert await hook_deny(world, scope) == draft_prs._SCAN_FAILED
        else:
            result = await codex_hook(world, scope)
            assert json.loads(result["content"][0]["text"])["hookSpecificOutput"]["decision"] == {
                "behavior": "deny", "message": draft_prs._SCAN_FAILED,
            }
    assert asks(world) == [] and world.github.pushes == []
    logged = [(record.levelno, record.getMessage()) for record in caplog.records
              if record.name == "cowork.factory.draft_prs"]
    assert logged == [(logging.ERROR, "Couldn't check a draft PR call before its ask")]


async def test_a_saved_connection_that_cant_be_opened_spends_the_cards_allow_once(world, monkeypatch):
    """The window's Allow once on the hook's card comes before the call's checks. An error there that Cowork didn't plan
    for closes that card with a general reason, so the Allow once can't stay open for a retry to push on."""
    def integrations(scope):
        service = world.github.integrations(scope)

        def unopenable(provider, name):
            raise SealedRecordError(connection=f"{provider}/{name}", cause="its access_token field isn't sealed")
        service.connections.runtime_fields = unopenable
        return service
    scope = launch(world, "build-1", harness="claude_code")
    _, wait = permission_request(world, scope, "build-1", 3)
    row, = asks(world)
    await answer(world, row, ALLOW)
    assert (await wait.wait()).body()["hookSpecificOutput"]["decision"]["behavior"] == "allow"
    monkeypatch.setattr(draft_prs, "DeveloperIntegrationService", integrations)
    with pytest.raises(SealedRecordError):
        await call(world, token(scope, "build-1"))
    assert failure(world) == DraftPrFailure(reason=draft_prs._UNEXPECTED)
    assert [row.state for row in asks(world)] == ["answered"] and world.github.pushes == []


async def test_a_repository_on_the_host_of_one_of_the_users_github_connections_still_asks(world):
    """GitHub Enterprise Server: the user's connection for that host could serve it, so the hook opens the card."""
    # As in test_connector_reads, a public IP literal keeps the mock Enterprise read independent of DNS.
    origin = "https://93.184.216.34:8443"
    move_repository(world, "alpha", f"{origin}/acme/alpha.git")
    world.github.api_base = f"{origin}/api/v3"
    world.github.accounts = ["work"]
    world.github.stored["work"] = {"access_token": "work-fixture", "base_url": origin}
    scope = launch(world, "build-1", harness="claude_code")
    assert await hook_deny(world, scope) is None
    row, = asks(world)
    assert row.kind == "reaches_people"


@pytest.mark.parametrize("harness", ["codex_tab", "codex_engine"])
async def test_a_repository_read_that_says_the_account_cant_push_is_refused_before_the_ask(world, harness):
    world.github.can_push["alpha"] = False
    scope = launch(world, "build-1", harness=harness)
    assert await call(world, token(scope, "build-1")) == Refused(f"no_write_access: {NO_CONTENTS} {own_git(harness)}")
    assert asks(world) == [] and world.github.pushes == []


async def test_in_a_claude_code_tab_the_card_the_hook_opened_keeps_that_refusal(world):
    """The hook checks privacy. The tool checks push access and records its refusal on the allowed card."""
    world.github.can_push["alpha"] = False
    refused = await allowed_call(world, launch(world, "build-1", harness="claude_code"))
    assert refused == Refused(f"no_write_access: {NO_CONTENTS} {own_git('claude_code')}")
    assert world.github.pushes == []
    assert failure(world) == DraftPrFailure(missing="contents", reason=NO_CONTENTS)


@pytest.mark.parametrize("can_push", [True, None], ids=["push", "no-field"])
async def test_a_repository_read_that_allows_the_push_or_says_nothing_still_asks(world, can_push):
    if can_push is not None:
        world.github.can_push["alpha"] = can_push
    assert (await allowed_call(world, launch(world, "build-1", harness="codex_tab"))).number == 100


async def test_a_repository_read_that_github_answers_401_names_the_sign_in_before_the_ask(world):
    world.github.repository_refused["alpha"] = (401, "Bad credentials")
    scope = launch(world, "build-1", harness="codex_tab")
    assert await call(world, token(scope, "build-1")) == Refused(f"no_write_access: {SIGNED_OUT} {own_git('codex_tab')}")
    assert asks(world) == [] and world.github.pushes == []


@pytest.mark.parametrize("refusal", ["connection", "read-says-no-push", "read-401", "read-only-push", "pr-denied"])
@pytest.mark.parametrize("report", [
    {"settings": {"allowManagedPermissionRulesOnly": True}},
    {"settings": {}, "truncated": True},
], ids=["rules-only", "truncated"])
async def test_managed_settings_that_drop_the_ask_rules_keep_the_commits_local(world, monkeypatch, tmp_path, report,
                                                                              refusal):
    """Each refusal that would free the user's own git in a Claude Code tab: the hook's deny before any card, the
    repository read's two refusals after the card's Allow once, and GitHub's refusal of the push and of the PR."""
    scope = launch(world, "build-1", harness="claude_code")
    managed_settings(world, scope, "build-1", **report)
    if refusal == "connection":
        set_connections(world)
        expected = Refused(f"connection_missing: {NO_CONNECTION} {MANAGED}")
        assert await hook_deny(world, scope) == expected.text
        assert await call(world, token(scope, "build-1")) == expected
        assert asks(world) == []
        return
    if refusal == "read-only-push":
        monkeypatch.setenv("GIT_SSL_NO_VERIFY", "1")
        with git_https_remote(folder=tmp_path / "remote", refusal=READ_ONLY) as github:
            world.github.push_urls["alpha"] = f"{github.origin}/acme/alpha.git"
            refused = await allowed_call(world, scope)
            assert github.seen, "the push never reached the remote"
    else:
        if refusal == "read-says-no-push":
            world.github.can_push["alpha"] = False
        elif refusal == "read-401":
            world.github.repository_refused["alpha"] = (401, "Bad credentials")
        else:
            world.github.denied["alpha"] = (403, "Resource not accessible by personal access token")
        refused = await allowed_call(world, scope)
    missing, reason, line = {
        "read-says-no-push": ("contents", NO_CONTENTS, MANAGED),
        "read-401": ("sign_in", SIGNED_OUT, MANAGED),
        "read-only-push": ("contents", NO_CONTENTS, MANAGED),
        "pr-denied": ("pull_requests", NO_PULL_REQUESTS, MANAGED_PUSHED),
    }[refusal]
    assert refused == Refused(f"no_write_access: {reason} {line}")
    assert failure(world) == DraftPrFailure(missing=missing, reason=reason)
    assert world.github.posted == []


@pytest.mark.parametrize("report", [{}, {"allowManagedPermissionRulesOnly": False}], ids=["absent", "off"])
async def test_managed_settings_that_keep_the_ask_rules_free_the_push(world, report):
    set_connections(world)
    scope = launch(world, "build-1", harness="claude_code")
    managed_settings(world, scope, "build-1", settings=report)
    assert await call(world, token(scope, "build-1")) == Refused(f"connection_missing: {NO_CONNECTION} {TAB_PUSH}")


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
    assert failure(world) == DraftPrFailure(missing="contents", reason=NO_CONTENTS)


async def test_a_repository_whose_name_holds_archived_still_names_the_permission(world, monkeypatch, tmp_path):
    monkeypatch.setenv("GIT_SSL_NO_VERIFY", "1")
    with git_https_remote(folder=tmp_path / "remote", refusal=Refusal(status=403)) as github:
        world.github.push_urls["alpha"] = f"{github.origin}/acme/archived-docs.git"
        refused = await allowed_call(world, launch(world, "build-1", harness="codex_engine"))
    assert refused == Refused(f"no_write_access: {NO_CONTENTS} {NO_PUSH}")


async def test_an_organization_that_blocks_the_app_is_named(world, monkeypatch, tmp_path):
    monkeypatch.setenv("GIT_SSL_NO_VERIFY", "1")
    with git_https_remote(folder=tmp_path / "remote", refusal=ORGANIZATION) as github:
        world.github.push_urls["alpha"] = f"{github.origin}/acme/alpha.git"
        refused = await allowed_call(world, launch(world, "build-1"))
    reason = missing_reason(missing="organization", repo="acme/alpha")
    assert reason == (
        "The acme organization on GitHub hasn't let this project's GitHub connection in. An owner of acme can approve"
        " Cowork's GitHub app under Third-party access, or the user can authorize the token for the organization's"
        " single sign-on.")
    assert refused == Refused(f"no_write_access: {reason} {NO_PUSH}")
    assert failure(world) == DraftPrFailure(missing="organization", reason=reason)


@pytest.mark.parametrize(("harness", "pushed_line"), [
    ("claude_code", own_git("claude_code", pushed=True)), ("codex_engine", own_git("codex_engine", pushed=True)),
])
@pytest.mark.parametrize("denied", [
    (403, "Resource not accessible by personal access token"), (404, "Not Found"),
], ids=["fine-grained", "scope"])
@pytest.mark.parametrize("step", ["open", "read"])
async def test_a_connection_that_cant_open_or_read_a_pr_is_named_after_the_push_landed(
    world, harness, pushed_line, denied, step,
):
    (world.github.denied if step == "open" else world.github.denied_reads)["alpha"] = denied
    refused = await allowed_call(world, launch(world, "build-1", harness=harness))
    assert refused == Refused(f"no_write_access: {NO_PULL_REQUESTS} {pushed_line}")
    assert world.github.tip("alpha") is not None
    assert failure(world) == DraftPrFailure(missing="pull_requests", reason=NO_PULL_REQUESTS)


@pytest.mark.parametrize("step", ["open", "read"])
@pytest.mark.parametrize(("metadata", "token_field"), [
    ({"_method": "fine-grained-pat"}, "access_token"), ({}, "personal_access_token"),
], ids=["fine-grained-pat", "legacy"])
async def test_a_fine_grained_pr_refusal_marks_the_credential_used_for_that_request(
    world, monkeypatch, step, metadata, token_field,
):
    set_connections(world, "personal", "work", alpha="work")
    world.github.api_token = "github_pat_work_fixture"
    world.github.stored["work"] = {**metadata, token_field: world.github.api_token}
    (world.github.denied if step == "open" else world.github.denied_reads)["alpha"] = (
        403, "Resource not accessible by personal access token",
    )
    respond = world.github.respond

    def rotate_during_request(request):
        response = respond(request)
        # The read before the ask can be refused too, but only a refusal after the push marks the credential.
        if response.status_code == 403 and world.github.pushes:
            world.github.stored["work"] = {"_method": "fine-grained-pat", "access_token": "github_pat_replacement_fixture"}
        return response

    marked = []

    def mark(self, name, *, token):
        marked.append((name, token))

    monkeypatch.setattr(world.github, "respond", rotate_during_request)
    monkeypatch.setattr(ConnectionsService, "mark_github_pr_permission_refusal", mark)
    await allowed_call(world, launch(world, "build-1"))
    assert marked == [("work", world.github.api_token)]
    assert failure(world) == DraftPrFailure(missing="pull_requests", reason=NO_PULL_REQUESTS)


async def test_draft_pr_refusal_survives_reopening_the_vault_and_clears_on_token_replacement(
    world, monkeypatch, tmp_path,
):
    monkeypatch.setenv("COWORK_VAULT_DIR", str(tmp_path / "connections"))
    monkeypatch.setattr(db_session.settings.database, "uri", world.db_uri)
    CustomConnector.__table__.create(db_session.get_engine(world.db_uri), checkfirst=True)
    set_connections(world, "personal", "work", alpha="work")
    world.github.api_token = "github_pat_work_fixture"

    def integrations(scope):
        service = world.github.integrations(scope)
        # Keep the fixture's GitHub transport and local push remote, but load credentials from disk.
        service.connections = ConnectionsService(scope)
        return service

    monkeypatch.setattr(draft_prs, "DeveloperIntegrationService", integrations)

    def identity(request):
        assert request.url == "https://api.github.com/user"
        return httpx.Response(200, json={"login": "octocat"})

    monkeypatch.setattr(connection_routes, "validate_developer_connection", partial(
        validate_developer_connection, transport=httpx.MockTransport(identity),
    ))
    base = "/api/v1/connectors/connections"

    def client():
        app = FastAPI()
        app.include_router(connection_routes.router, prefix=base)
        return TestClient(app, base_url="http://127.0.0.1:26866", client=("127.0.0.1", 54321))

    def save(api, name, value, *, replace=False):
        response = api.post(f"{base}/validate-and-save", json={
            "connector_id": "github", "method": "fine-grained-pat", "name": name, "replace_existing": replace,
            "values": {"access_token": value},
        })
        assert response.status_code == 200 and response.json()["name"] == name

    def warnings(api):
        response = api.get(f"{base}/")
        assert response.status_code == 200
        return {row["name"]: row.get("github_pr_permission_refused") is True for row in response.json()}

    with client() as initial:
        save(initial, "personal", "github_pat_personal_fixture")
        save(initial, "work", world.github.api_token)
        assert warnings(initial) == {"personal": False, "work": False}
        world.github.denied["alpha"] = (403, "Resource not accessible by personal access token")
        await allowed_call(world, launch(world, "build-1"))
        assert failure(world) == DraftPrFailure(missing="pull_requests", reason=NO_PULL_REQUESTS)

    with client() as reopened:
        assert warnings(reopened) == {"personal": False, "work": True}
        save(reopened, "work", "github_pat_replacement_fixture", replace=True)
        assert warnings(reopened) == {"personal": False, "work": False}


@pytest.mark.parametrize(("method", "credential", "denied"), [
    ("fine-grained-pat", "github_pat_work_fixture", (403, "This organization has banned tokens without an expiry.")),
    ("fine-grained-pat", "github_pat_work_fixture", (404, "Not Found")),
    ("fine-grained-pat", "github_pat_work_fixture", (401, "Resource not accessible by personal access token")),
    ("fine-grained-pat", "github_pat_work_fixture", (403, "Resource not accessible by integration")),
    ("classic-pat", "ghp_work_fixture", (403, "Resource not accessible by personal access token")),
    ("browser_oauth_builtin", "gho_work_fixture", (403, "Resource not accessible by personal access token")),
    ("fine-grained-pat", "ghp_work_fixture", (403, "Resource not accessible by personal access token")),
    ("fine-grained-pat", "github_pat_work_fixture", None),
])
async def test_other_pr_outcomes_leave_the_connection_unmarked(world, monkeypatch, method, credential, denied):
    world.github.api_token = credential
    world.github.stored["work"] = {"_method": method, "access_token": credential}
    if denied:
        world.github.denied["alpha"] = denied
    marked = []
    monkeypatch.setattr(ConnectionsService, "mark_github_pr_permission_refusal",
                        lambda self, name, *, token: marked.append(name))
    result = await allowed_call(world, launch(world, "build-1"))
    assert isinstance(result, Refused) == (denied is not None)
    assert marked == []


async def test_a_warning_write_that_fails_preserves_the_refusal_without_logging_credentials(world, monkeypatch, caplog):
    world.github.api_token = "github_pat_work_fixture"
    world.github.stored["work"] = {"_method": "fine-grained-pat", "access_token": world.github.api_token}
    world.github.denied["alpha"] = (403, "Resource not accessible by personal access token")

    def failed_write(self, name, *, token):
        raise OSError(token)

    monkeypatch.setattr(ConnectionsService, "mark_github_pr_permission_refusal", failed_write)
    refused = await allowed_call(world, launch(world, "build-1"))
    assert refused == Refused(f"no_write_access: {NO_PULL_REQUESTS} {own_git('codex_engine', pushed=True)}")
    assert failure(world) == DraftPrFailure(missing="pull_requests", reason=NO_PULL_REQUESTS)
    logged = [record for record in caplog.records if record.name == "cowork.coding.integrations"]
    assert [(record.getMessage(), record.exc_info) for record in logged] == [
        ("Couldn't save the GitHub connection's draft PR warning", None),
    ]


async def test_a_403_in_words_cowork_doesnt_know_keeps_the_guess_and_quotes_github(world):
    world.github.denied["alpha"] = (403, "This organization has banned fine-grained tokens without an expiry.")
    refused = await allowed_call(world, launch(world, "build-1"))
    reason = (f'{NO_PULL_REQUESTS} GitHub said: "This organization has banned fine-grained tokens without an expiry."')
    assert refused == Refused(f"no_write_access: {reason} {own_git('codex_engine', pushed=True)}")
    assert failure(world) == DraftPrFailure(missing="pull_requests", reason=reason)


@pytest.mark.parametrize("message", [
    "API rate limit exceeded for user ID 1.", "Repository was archived so is read-only.",
], ids=["rate-limit", "archived"])
async def test_a_refusal_any_connection_gets_names_no_permission_and_frees_no_push(world, message):
    world.github.denied["alpha"] = (403, message)
    refused = await allowed_call(world, launch(world, "build-1", harness="claude_code"))
    assert refused == Refused(f"provider_unavailable: GitHub refused the draft PR: {message}")
    assert failure(world) == DraftPrFailure(
        reason=f'The push landed, but GitHub refused the draft PR on acme/alpha. GitHub said: "{message}"',
    )


async def test_a_refused_read_of_the_branchs_prs_names_the_read_not_a_draft_pr(world):
    """Cowork asks for no PR until its list of the branch's PRs answers, so a refusal of that list words the read."""
    message = "API rate limit exceeded for user ID 1."
    world.github.denied_reads["alpha"] = (403, message)
    refused = await allowed_call(world, launch(world, "build-1", harness="claude_code"))
    assert refused == Refused(
        "provider_unavailable: the push of work/feature landed, but GitHub refused the read of the branch's PRs, so no"
        f" PR opened: {message}",
    )
    assert world.github.tip("alpha") is not None and world.github.posted == []
    assert failure(world) == DraftPrFailure(
        reason=f"The push landed, but GitHub refused Cowork's read of acme/alpha's PRs, so it opened none. GitHub said:"
               f' "{message}"',
    )


@pytest.mark.parametrize(("step", "text", "reason"), [
    ("read", "provider_unavailable: the push of work/feature landed, but GitHub didn't answer the read of the branch's"
     " PRs, so no PR opened",
     "The push landed, but Cowork couldn't read acme/alpha's PRs on GitHub, so it opened none."),
    ("open", "provider_unavailable: the push of work/feature landed, but GitHub didn't answer the request for the draft"
     " PR, so the PR may be open: The connected developer tool returned HTTP 502",
     "The push landed, but GitHub didn't answer when Cowork opened the draft PR on acme/alpha, so the PR may be open"
     " there."),
])
async def test_a_pr_call_github_doesnt_answer_tells_the_agent_the_push_landed(world, step, text, reason):
    (world.github.denied_reads if step == "read" else world.github.denied)["alpha"] = (502, "Bad Gateway")
    refused = await allowed_call(world, launch(world, "build-1", harness="codex_tab"))
    assert refused == Refused(text)
    assert world.github.tip("alpha") is not None
    assert failure(world) == DraftPrFailure(reason=reason)


async def test_any_other_failed_push_keeps_its_first_line_on_the_ask_and_frees_no_push(world):
    remote_hook = world.github.remotes["alpha"] / "hooks" / "pre-receive"
    remote_hook.write_text("#!/bin/sh\necho 'policy: denied' >&2\necho 'see the wiki' >&2\nexit 1\n",
                           encoding="utf-8", newline="\n")
    remote_hook.chmod(0o755)
    refused = await allowed_call(world, launch(world, "build-1", harness="claude_code"))
    assert refused.text.startswith("push_failed: ") and "gh pr create" not in refused.text
    assert "see the wiki" in refused.text
    assert failure(world) == DraftPrFailure(
        reason='The push of work/feature to acme/alpha failed, so no PR opened. Git said: "policy: denied"',
    )


async def test_a_pr_cowork_couldnt_link_is_named_as_open(world, monkeypatch):
    monkeypatch.setattr(draft_prs, "_link", lambda **_: None)
    refused = await allowed_call(world, launch(world, "build-1", harness="codex_tab"))
    assert refused == Refused(
        "pr_unlinked: the push landed and acme/alpha#100 is open, but Cowork couldn't link it to the work item",
    )
    assert failure(world) == DraftPrFailure(reason=(
        "The push landed and acme/alpha#100 is open on GitHub, but Cowork couldn't link it to this work item. Another"
        " work item may already list it."
    ))


async def test_a_reason_that_cant_be_saved_still_leaves_the_agent_its_refusal(world, monkeypatch):
    def fail(self, **_):
        raise RuntimeError("database is locked")
    monkeypatch.setattr(draft_prs.DraftPrCalls, "_record_failure", fail)
    world.github.denied["alpha"] = (404, "Not Found")
    refused = await allowed_call(world, launch(world, "build-1", harness="codex_engine"))
    assert refused == Refused(f"no_write_access: {NO_PULL_REQUESTS} {own_git('codex_engine', pushed=True)}")


async def test_a_tab_card_whose_close_fails_still_leaves_the_agent_its_refusal(world, monkeypatch, caplog):
    def fail(self, **_):
        raise RuntimeError("database is locked")
    monkeypatch.setattr(draft_prs.DraftPrCalls, "_close_answered_hook_asks", fail)
    world.github.can_push["alpha"] = False
    with caplog.at_level(logging.ERROR, logger="cowork.factory.draft_prs"):
        refused = await allowed_call(world, launch(world, "build-1", harness="claude_code"))
    assert refused == Refused(f"no_write_access: {NO_CONTENTS} {own_git('claude_code')}")
    assert [record.getMessage() for record in caplog.records if record.name == "cowork.factory.draft_prs"] == [
        "Couldn't close a refused draft PR call's answered asks"]


async def test_an_error_cowork_didnt_plan_for_after_the_allow_records_a_general_reason(world, monkeypatch):
    def fail(**_):
        raise RuntimeError("disk full")
    monkeypatch.setattr(draft_prs, "_link", fail)
    with pytest.raises(RuntimeError, match="disk full"):
        await allowed_call(world, launch(world, "build-1", harness="codex_tab"))
    assert failure(world) == DraftPrFailure(
        reason="Cowork hit an unexpected error after the Allow once and couldn't confirm the push or the PR.",
    )


@pytest.mark.parametrize("step", ["contents", "pull_requests"])
async def test_the_own_git_line_carries_the_depends_on_lines_the_call_would_add(world, step):
    scope = launch(world, "build-1", harness="codex_tab")
    mcp = token(scope, "build-1")
    first = asyncio.create_task(call(world, mcp))
    await answer(world, await opened(world), ALLOW)
    assert (await first).number == 100
    if step == "contents":
        world.github.can_push["beta"] = False
        refused = await call(world, mcp, repo="acme/beta", merge_after=["acme/alpha#100"])
    else:
        world.github.denied["beta"] = (403, "Resource not accessible by personal access token")
        second = asyncio.create_task(call(world, mcp, repo="acme/beta", merge_after=["acme/alpha#100"]))
        await answer(world, await opened(world), ALLOW)
        refused = await second
    assert refused.text.startswith("no_write_access: ")
    assert ("Use the title and body you gave pr_create_draft and end the body with a blank line and `Depends-On:"
            " https://github.com/acme/alpha/pull/100`, each on a line of its own.") in refused.text


async def test_a_fix_my_pr_items_open_pr_gets_only_the_push(world, monkeypatch, tmp_path):
    """A refused push for Fix my PR, whose PR is open on GitHub: the push updates that PR, so no gh step follows."""
    make_pr_fix(world)
    world.github.open(repo="alpha", draft=False)
    monkeypatch.setenv("GIT_SSL_NO_VERIFY", "1")
    with git_https_remote(folder=tmp_path / "remote", refusal=READ_ONLY) as github:
        world.github.push_urls["alpha"] = f"{github.origin}/acme/alpha.git"
        scope = launch(world, "review-1", flow_agent="review", harness="claude_code")
        _, wait = permission_request(world, scope, "review-1", 3)
        row, = asks(world)
        await answer(world, row, ALLOW)
        assert (await wait.wait()).body()["hookSpecificOutput"]["decision"]["behavior"] == "allow"
        refused = await call(world, token(scope, "review-1"))
    assert refused == Refused(f"no_write_access: {NO_CONTENTS} {own_git('claude_code', prs=(100,))}")
    assert "gh pr create" not in refused.text and "The push updates acme/alpha#100" in refused.text


@pytest.mark.parametrize(("closed", "prs"), [(False, (100,)), (True, ())], ids=["open", "closed-on-github"])
async def test_after_the_push_a_pr_github_still_lists_needs_nothing_more(world, closed, prs):
    """The work item links acme/alpha#100. GitHub refuses the next PR read, so the PR the records know has the push.
    When GitHub's list shows it closed and the new PR is refused, the records no longer count, and the gh step stays."""
    scope = launch(world, "build-1", harness="claude_code")
    first = await allowed_call(world, scope)
    assert first.number == 100
    if closed:
        world.github.close("alpha", 100)
        world.github.denied["alpha"] = (403, "Resource not accessible by personal access token")
    else:
        world.github.denied_reads["alpha"] = (403, "Resource not accessible by personal access token")
    task = asyncio.create_task(call(world, token(scope, "build-1")))
    await answer(world, await opened(world), ALLOW)
    refused = await task
    assert refused == Refused(f"no_write_access: {NO_PULL_REQUESTS} {own_git('claude_code', pushed=True, prs=prs)}")
    assert ("gh pr create" in refused.text) is closed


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


async def codex_hook(world, scope, tool_input: dict = CALL) -> dict:
    """A Codex tab's ``permission_request`` call for ``tool_input``, the recorded call unless it names another, as Codex
    0.173.0 relays it."""
    recorded = [json.loads(line) for line in (FIXTURES / "codex_0_173_permission_mcp_tools.jsonl")
                .read_text().splitlines()]
    hook_call = next(message for message in recorded if message["method"] == "tools/call")
    hook_call["params"]["arguments"].update(tool_name="mcp__cowork__pr_create_draft", tool_input=tool_input)
    response = await world.client.post(MCP_HOOKS_PATH, json=hook_call, headers={
        MCP_TOKEN_HEADER: token(scope, "build-1"), "X-Cowork-MCP-Client": BRIDGE,
    })
    assert response.status_code == 200, response.text
    return response.json()["result"]


async def test_a_codex_tabs_hook_denies_a_call_with_no_connection_before_codex_prompts(world):
    set_connections(world)
    scope = launch(world, "build-1", harness="codex_tab", harness_version="0.173.0")
    result = await codex_hook(world, scope)
    assert json.loads(result["content"][0]["text"]) == {"hookSpecificOutput": {
        "hookEventName": "PermissionRequest",
        "decision": {"behavior": "deny", "message": f"connection_missing: {NO_CONNECTION} {own_git('codex_tab')}"},
    }}
    assert asks(world) == []


async def test_a_codex_tabs_hook_denies_a_misnamed_field_before_codex_prompts(world):
    scope = launch(world, "build-1", harness="codex_tab", harness_version="0.173.0")
    misnamed = {**{name: value for name, value in CALL.items() if name != "head"}, "branch": CALL["head"]}
    result = await codex_hook(world, scope, misnamed)
    assert json.loads(result["content"][0]["text"]) == {"hookSpecificOutput": {
        "hookEventName": "PermissionRequest",
        "decision": {"behavior": "deny", "message": (
            f"invalid_argument: head is missing; no field branch (use head).{draft_pr_world.TAKES}"
        )},
    }}
    assert asks(world) == []


@pytest.mark.parametrize("version", [None, "0.172.0"])
async def test_a_codex_tab_the_inbox_doesnt_answer_keeps_codexs_own_prompt(world, version):
    set_connections(world)
    scope = launch(world, "build-1", harness="codex_tab", harness_version=version)
    assert await codex_hook(world, scope) == NO_DECISION


async def test_a_codex_tabs_hook_leaves_a_call_that_can_push_to_its_own_ask(world):
    scope = launch(world, "build-1", harness="codex_tab", harness_version="0.173.0")
    assert await codex_hook(world, scope) == NO_DECISION
    assert asks(world) == []


@pytest.mark.parametrize(("text", "lack"), [
    ("remote: Permission to acme/alpha.git denied to octocat.\nfatal: unable to access 'https://github.com/acme/alpha.git/':"
     " The requested URL returned error: 403", Lack("contents")),
    ("remote: Write access to repository not granted.\nfatal: unable to access 'https://github.com/acme/alpha.git/': The"
     " requested URL returned error: 403", Lack("contents")),
    ("remote: Repository not found.\nfatal: repository 'https://github.com/acme/alpha.git/' not found", Lack("contents")),
    ("remote: Invalid username or token. Password authentication is not supported for Git operations.\nfatal:"
     " Authentication failed for 'https://github.com/acme/alpha.git/'", Lack("sign_in")),
    ("fatal: unable to access 'https://github.com/acme/alpha.git/': The requested URL returned error: 401",
     Lack("sign_in")),
    ("remote: The `acme' organization has enabled or enforced SAML SSO.\nfatal: unable to access"
     " 'https://github.com/acme/alpha.git/': The requested URL returned error: 403", Lack("organization")),
    (" ! [remote rejected] work -> work (refusing to allow an OAuth App to create or update workflow"
     " `.github/workflows/ci.yml` without `workflow` scope)", Lack("workflow")),
    # A repository's name is no sign of GitHub's archived repository.
    ("fatal: unable to access 'https://github.com/acme/archived-docs.git/': The requested URL returned error: 403",
     Lack("contents")),
    # A 403 in words Cowork doesn't know keeps the likely permission and GitHub's own words.
    ("remote: Your organization has banned classic personal access tokens.\nfatal: unable to access"
     " 'https://github.com/acme/alpha.git/': The requested URL returned error: 403",
     Lack("contents", said="Your organization has banned classic personal access tokens.")),
    # None of these is about the connection's access, and the user's own git would meet each one too.
    ("remote: This repository was archived so it is read-only.\nfatal: unable to access"
     " 'https://github.com/acme/alpha.git/': The requested URL returned error: 403", None),
    ("remote: Although you appear to have the correct authorization credentials, the `acme` organization has an IP allow"
     " list enabled, and your IP address is not permitted to access this resource.\nfatal: unable to access"
     " 'https://github.com/acme/alpha.git/': The requested URL returned error: 403", None),
    ("remote: You have exceeded a secondary rate limit.\nfatal: unable to access 'https://github.com/acme/alpha.git/':"
     " The requested URL returned error: 403", None),
    (" ! [remote rejected] main -> main (protected branch hook declined)", None),
    # A server hook's words after the credential was taken name no permission, whatever they say.
    ("remote: policy check: returned error: 403\nremote: Permission to acme/alpha.git denied by policy.\n"
     " ! [remote rejected] work -> work (pre-receive hook declined)", None),
    (" ! [rejected] work -> work (non-fast-forward)", None),
    ("fatal: unable to access 'https://github.com/acme/alpha.git/': Could not resolve host: github.com", None),
    ("fatal: unable to access 'https://github.com/acme/alpha.git/': The requested URL returned error: 503", None),
    ("The commit to publish is no longer in the task's repository", None),
])
def test_what_a_failed_push_lacks(text, lack):
    assert push_missing(error=WorkspaceError(text)) == lack


def test_a_connection_that_needs_a_reconnect_lacks_its_sign_in():
    assert push_missing(error=DeveloperConnectionUnusable("Reconnect GitHub before using this project source")) == Lack(
        "sign_in",
    )


def refused(status: int, message: str) -> DeveloperAccessRefused:
    return DeveloperAccessRefused("refused", response=httpx.Response(status, json={"message": message}))


@pytest.mark.parametrize(("error", "lack"), [
    (refused(401, "Bad credentials"), Lack("sign_in")),
    (refused(403, "Resource not accessible by integration"), Lack("pull_requests")),
    (refused(403, "Organization policy forbids it."), Lack("pull_requests", said="Organization policy forbids it.")),
    (refused(403, "Although you appear to have the correct authorization credentials, the `acme` organization has"
                  " enabled OAuth App access restrictions"), Lack("organization")),
    (refused(403, "API rate limit exceeded for user ID 1."), None),
    (DeveloperItemNotFound("Not Found"), Lack("pull_requests")),
    (DeveloperConnectionUnusable("The GitHub connection is unavailable"), Lack("sign_in")),
    (WorkspaceError("timed out"), None),
])
def test_what_a_refused_pr_lacks(error, lack):
    assert pr_missing(error=error) == lack


@pytest.mark.parametrize(("text", "summary"), [
    ("remote: Resolving deltas: 100% (2/2), completed with 2 local objects.\nremote: error: GH013: Repository rule"
     " violations found for refs/heads/work.\nremote: - Cannot update this protected ref.\n ! [remote rejected] work ->"
     " work (push declined due to repository rule violations)", "error: GH013: Repository rule violations found for"
     " refs/heads/work."),
    ("To /tmp/remote.git\n ! [rejected]        work -> work (non-fast-forward)\nerror: failed to push some refs",
     "[rejected] work -> work (non-fast-forward)"),
    ("fatal: unable to access 'https://github.com/acme/alpha.git/': Could not resolve host: github.com",
     "unable to access 'https://github.com/acme/alpha.git/': Could not resolve host: github.com"),
    ("The commit to publish is no longer in the task's repository",
     "The commit to publish is no longer in the task's repository"),
    ("remote: " + "x" * 400, "x" * 299 + "…"),
    ("remote: warning: File big.bin is 60.00 MB; this is larger than GitHub's recommended maximum file size of 50.00"
     " MB\nremote: error: GH001: Large files detected. You may want to try Git Large File Storage.\n ! [remote"
     " rejected] work -> work (pre-receive hook declined)", "error: GH001: Large files detected. You may want to try"
     " Git Large File Storage."),
    ("remote: warning: See https://gh.io/lfs for more.\nerror: failed to push some refs",
     "warning: See https://gh.io/lfs for more."),
])
def test_the_window_keeps_one_short_line_of_a_failed_push(text, summary):
    assert git_summary(text=text) == summary


def test_a_workflow_file_names_the_token_a_browser_sign_in_cant_get():
    assert missing_reason(missing="workflow", repo="acme/alpha") == (
        "This project's GitHub connection can't push a change to a GitHub Actions workflow file in acme/alpha. Its"
        " token needs Workflows: Read and write, or the workflow scope on a classic token. A connection made with"
        " GitHub's sign-in in the browser can't get that permission, so the user can connect GitHub with a personal"
        " access token that has it.")


@pytest.mark.parametrize("missing", ["sign_in", "organization"])
def test_a_refusal_after_the_push_landed_says_so(missing):
    assert missing_reason(missing=missing, repo="acme/alpha", pushed=True).startswith("The push landed, but ")


def test_the_harnesses_that_ask_before_each_push():
    assert ASKS_BEFORE_PUSH == {"claude_code", "codex_tab"}
