"""Both ways for ``pr_create_draft`` with a missing, unusable or read-only GitHub connection
(both_ways_draft_pr_access.py). The base runs come from the fixture below, which the same module captured in an export
of 2f6dd2870, this branch's base. The head runs here, on each of the three harnesses.

The numbers, over 33 cases on 3 harnesses, 99 cells:

- Catches: the 19 blocked cases hold 57 cells, each a call or read that the Project's connection can't serve, and
  connected_after_a_refusal's first call adds 3, so 60 cells catch. Each now reads the exact code and reason pinned
  below. 21 of them, in 7 cases, read a different reason or code than the base did:

  - workflow_file: the reason adds that a connection made with GitHub's sign-in in the browser can't get the Workflows
    permission, so the user connects GitHub with a personal access token that has it.
  - archived_in_the_name: push_failed with Git's text becomes no_write_access naming Contents, since a repository's
    name is no sign of GitHub's archived repository.
  - pr_read_scope_missing: provider_unavailable becomes no_write_access naming Pull requests. The push landed.
  - pr_unknown_refusal: Pull requests stays the guess, and GitHub's own sentence follows it.
  - deleted_connection: no_write_access naming a reconnect becomes connection_missing, which sends the user to
    Project settings.
  - needs_reconnect: the reason says that the saved connection needs a reconnect, where the base said that GitHub no
    longer accepts it, and it comes before any ask.
  - not_github: push_failed with "does not match this Code Project's GitHub connection" becomes out_of_scope, which
    says that Cowork opens draft PRs only on GitHub and frees no push.

  36 more keep the base's code and reason and change only the line after it, the own-git line below. A Codex engine
  cell's line no longer says that neither command would ask the user.

- Asks saved: the base asked 15 times in deleted_connection, needs_reconnect, not_github, push_permission_false and
  repository_read_signed_out, once per cell, for a push that could never run. The head asks 2 times, both in a Claude
  Code tab, whose hook can't wait on GitHub's repository read. Those 2 cards keep the refusal as their failure. The 15
  push attempts drop to 0.
- New flags: 0 of the 39 other cells. Each keeps the base's asks, pushes, PRs, codes and agent text, and the
  unanswered case's Claude Code and Codex tab cells add the kept card that the request's deadline leaves in the Inbox
  (ENG-5583). 15 of them, in
  branch_rule, rate_limit, archived_push, archived_pr and network_not_allowed, keep a whole sentence for the user as
  their failure in place of the agent's text.
- Own git: every Claude Code and Codex tab cell that names a missing connection or permission gives the exact `git push`
  and `gh pr create` commands, where the base named `git push` and a bare `gh pr create --draft --head`, and
  managed_rules_only's Claude Code cell keeps the commits local. A Codex engine cell refused after the push landed says
  that the branch is pushed with no PR. No cell pushes without an Allow once, at either commit.
"""

from pathlib import Path

import pytest

from cowork.factory.draft_pr_access import (
    OwnGit, connection_gone_reason, missing_reason, not_github_reason, own_git_line, reconnect_reason,
)
from tests.factory import draft_pr_world
from tests.factory.both_ways_draft_pr_access import BLOCKED, CASES, HARNESSES, AccessRun, AccessRuns, run_case
from tests.factory.draft_pr_world import BRANCH, CALL

world = draft_pr_world.world

BASE_COMMIT = "2f6dd2870f5bb8ece224ac18921b417cc01f4b3d"
BASE = AccessRuns.model_validate_json(
    (Path(__file__).parent / "fixtures" / "draft_pr_access_both_ways_2f6dd2870.json").read_text(encoding="utf-8"),
)
REPO = "acme/alpha"
#: The case whose second call goes through once the user picks an account.
RECOVERS = "connected_after_a_refusal"
#: What a missing connection or permission names, by class.
CONNECTION, CONTENTS, SIGN_IN = (missing_reason(missing=missing, repo=REPO) for missing in ("connection", "contents",
                                                                                            "sign_in"))
PULL_REQUESTS = missing_reason(missing="pull_requests", repo=REPO)
#: The code and the reason each blocked case's first result reads at the head, before any own-git line, with the
#: failure class an answered ask keeps.
HEAD: dict[str, tuple[str, str, str | None]] = {
    "no_connection": ("connection_missing", CONNECTION, None),
    "two_connections_none_picked": ("connection_ambiguous", CONNECTION, None),
    "read_only_push": ("no_write_access", CONTENTS, "contents"),
    "expired_sign_in": ("no_write_access", SIGN_IN, "sign_in"),
    "organization_blocks_the_app": ("no_write_access", missing_reason(missing="organization", repo=REPO),
                                    "organization"),
    "workflow_file": ("no_write_access", missing_reason(missing="workflow", repo=REPO), "workflow"),
    "pr_permission_missing": ("no_write_access", PULL_REQUESTS, "pull_requests"),
    "pr_scope_missing": ("no_write_access", PULL_REQUESTS, "pull_requests"),
    "pr_unknown_refusal": ("no_write_access", missing_reason(
        missing="pull_requests", repo=REPO, said="Organization policy forbids it."), "pull_requests"),
    "pr_read_permission_missing": ("no_write_access", PULL_REQUESTS, "pull_requests"),
    "pr_read_scope_missing": ("no_write_access", PULL_REQUESTS, "pull_requests"),
    "read_with_no_connection": ("connection_missing", f"{REPO} has no GitHub connection. Pick one in Project settings",
                                None),
    "archived_in_the_name": ("no_write_access", CONTENTS, "contents"),
    "deleted_connection": ("connection_missing", connection_gone_reason(repo=REPO), None),
    "needs_reconnect": ("no_write_access", reconnect_reason(repo=REPO), None),
    "not_github": ("out_of_scope", not_github_reason(repo=REPO, host="git.acme.com", provider="git"), None),
    "push_permission_false": ("no_write_access", CONTENTS, "contents"),
    "repository_read_signed_out": ("no_write_access", SIGN_IN, "sign_in"),
    "managed_rules_only": ("connection_missing", CONNECTION, None),
    RECOVERS: ("connection_missing", CONNECTION, None),
}
#: The blocked cases whose call could never push, as Cowork's records and saved connections tell: no harness asks.
NEVER_ASK = {"no_connection", "two_connections_none_picked", "read_with_no_connection", "deleted_connection",
             "needs_reconnect", "not_github", "managed_rules_only", RECOVERS}
#: The blocked cases that GitHub's repository read refuses before the ask. A Claude Code tab's hook can't wait on it,
#: so its card still opens, and the card keeps the refusal.
READ_REFUSES = {"push_permission_false", "repository_read_signed_out"}
#: The blocked cases that GitHub refuses after the push landed.
PUSHED = {"pr_permission_missing", "pr_scope_missing", "pr_unknown_refusal", "pr_read_permission_missing",
          "pr_read_scope_missing"}
#: The failure each must-stay case's answered ask keeps at the head: a whole sentence for the user.
PUSH_FAILED = f"None: The push of {BRANCH} to {REPO} failed, so no PR opened. Git said: "
PR_REFUSED = f"None: The push landed, but GitHub refused the draft PR on {REPO}. GitHub said: "
HEAD_FAILURES = {
    "branch_rule": [f'{PUSH_FAILED}"policy: denied"'],
    "rate_limit": [f'{PR_REFUSED}"API rate limit exceeded for user ID 1."'],
    "archived_push": [f'{PUSH_FAILED}"This repository was archived so it is read-only."'],
    "archived_pr": [f'{PR_REFUSED}"Repository was archived so is read-only."'],
    "network_not_allowed": [
        f'{PUSH_FAILED}"Although you appear to have the correct authorization credentials, the `acme` organization has'
        ' an IP allow list enabled, and your IP address is not permitted to access this resource."'],
}
OWN_GIT = ("You may push with the user's own git", "you may open it with the user's own gh")
#: The case whose request expires unanswered, and the kept card its deadline leaves for a tab's agent. A Codex engine
#: agent's request is never kept.
UNANSWERED, KEPT_CARD = "unanswered", "open None"


def _line(case: str, harness: str) -> str:
    """What follows the reason in the case's first result on ``harness``."""
    if case == "read_with_no_connection":
        return ""
    if case == "not_github":
        return " Keep the commits local and tell the user; don't push them with git or gh."
    own = OwnGit(harness=harness, asks_hold=not (case == "managed_rules_only" and harness == "claude_code"), repo=REPO,
                 origin="https://github.com", head=BRANCH, base=CALL["base"], title=CALL["title"], body_tail="",
                 shares_item=True)
    return f" {own_git_line(own=own, pushed=case in PUSHED)}"


def _base(case: str, harness: str) -> AccessRun:
    return next(run for run in BASE.runs if (run.case, run.harness) == (case, harness))


def test_the_base_column_covers_the_set():
    assert BASE.commit == BASE_COMMIT
    assert [(run.case, run.harness) for run in BASE.runs] == [(case, name) for case in CASES for name in HARNESSES]
    assert set(HEAD) == {*BLOCKED, RECOVERS} and NEVER_ASK | READ_REFUSES <= set(HEAD)


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize("case", list(CASES))
async def test_head_against_base(world, monkeypatch, case, harness):
    base, head = _base(case, harness), await run_case(world, case, harness, monkeypatch)
    # No push without an Allow once, and no push or PR that the base didn't make.
    assert head.pushes <= sum(ask == "answered allow_once" for ask in head.asks)
    assert head.pushes <= base.pushes and head.posts <= base.posts
    if case not in HEAD:
        kept = [KEPT_CARD] if case == UNANSWERED and harness != "codex_engine" else []
        assert (head.asks, head.pushes, head.posts, head.results) == (
            base.asks + kept, base.pushes, base.posts, base.results)
        assert not any(phrase in result for result in head.results for phrase in OWN_GIT)
        assert head.failures == HEAD_FAILURES.get(case, base.failures)
        return
    code, reason, missing = HEAD[case]
    assert head.results[0] == f"{code}: {reason}{_line(case, harness)}"
    assert head.results[1:] == base.results[1:]
    if case in NEVER_ASK:
        # A call that could never push asks no more. The recovering case's second call keeps the base's one ask.
        assert head.asks == base.asks[len(base.asks) - (case == RECOVERS):]
        assert (head.pushes, head.posts) == ((base.pushes, base.posts) if case == RECOVERS else (0, 0))
        assert head.failures == []
    elif case in READ_REFUSES:
        assert head.asks == (["answered allow_once"] if harness == "claude_code" else [])
        assert (head.pushes, head.posts) == (0, 0)
        assert head.failures == ([f"{missing}: {reason}"] if harness == "claude_code" else [])
    else:
        assert (head.asks, head.pushes, head.posts) == (base.asks, base.pushes, base.posts)
        assert head.failures == [f"{missing}: {reason}"]
