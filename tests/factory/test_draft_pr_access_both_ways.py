"""Both ways for ``pr_create_draft`` with a missing or read-only GitHub connection (both_ways_draft_pr_access.py). The
base runs come from the fixture below, which the same module captured in an export of 5c8ba0577, this branch's merge
base. The head runs here, on each of the three harnesses.

The numbers, over 23 cases on 3 harnesses, 69 cells:

- Catches: 30 cells hold a call or read that the Project's connection can't serve. At the base none says what the
  connection lacks in words the user can act on: out_of_scope, Git's own text, or "expired or lacks permission". At
  the head all 30 name it. In the 9 cells whose Project has no account to push with, the base asked the user
  3 times, always in a Claude Code tab, for a push that could never run. The head asks 0 times.
- New flags: 0 per 100 cells. The other 39 cells keep the base's asks, pushes, PRs and refusal codes.
- No cell pushes without an Allow once, at either commit. Only the Claude Code and Codex tab cells that name a missing
  connection or permission let the agent push for itself.
- Changed cases:

  - no_connection, connected_after_a_refusal: out_of_scope becomes connection_missing, with no ask. The second call of
    connected_after_a_refusal opens its PR at both commits.
  - two_connections_none_picked: the same code, with no ask in a Claude Code tab.
  - read_only_push, expired_sign_in, organization_blocks_the_app, workflow_file: push_failed becomes no_write_access.
  - pr_permission_missing, pr_scope_missing: provider_unavailable becomes no_write_access. The push landed.
  - read_with_no_connection: github_pr_status answers connection_missing in place of out_of_scope.
"""

from pathlib import Path

import pytest

from tests.factory import draft_pr_world
from tests.factory.both_ways_draft_pr_access import BLOCKED, CASES, HARNESSES, AccessRun, AccessRuns, run_case

world = draft_pr_world.world

BASE_COMMIT = "5c8ba05776ffe584d7aeb3c9f3e552c4d0f1f54d"
BASE = AccessRuns.model_validate_json(
    (Path(__file__).parent / "fixtures" / "draft_pr_access_both_ways_5c8ba0577.json").read_text(encoding="utf-8"),
)
#: The refusal each blocked case reads at the head, as its first result.
HEAD_CODES = {
    "no_connection": "connection_missing", "two_connections_none_picked": "connection_ambiguous",
    "read_with_no_connection": "connection_missing",
}
#: The case whose second call goes through once the user picks an account.
RECOVERS = "connected_after_a_refusal"
OWN_GIT = "you may now"


def _code(result: str) -> str:
    return result.partition(":")[0]


def _base(case: str, harness: str) -> AccessRun:
    return next(run for run in BASE.runs if (run.case, run.harness) == (case, harness))


def test_the_base_column_covers_the_set():
    assert BASE.commit == BASE_COMMIT
    assert [(run.case, run.harness) for run in BASE.runs] == [(case, name) for case in CASES for name in HARNESSES]


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize("case", list(CASES))
async def test_head_against_base(world, monkeypatch, case, harness):
    base, head = _base(case, harness), await run_case(world, case, harness, monkeypatch)
    # No push without an Allow once, and no push or PR that the base didn't make.
    assert head.pushes <= sum(ask == "answered allow_once" for ask in head.asks)
    assert (head.pushes, head.posts) == (base.pushes, base.posts)
    if case in BLOCKED or case == RECOVERS:
        refusal = head.results[0]
        code = HEAD_CODES.get(case, "connection_missing" if case == RECOVERS else "no_write_access")
        assert _code(refusal) == code and "acme" in refusal
        if case != "read_with_no_connection":
            assert (OWN_GIT in refusal) == (harness != "codex_engine")
        assert head.results[1:] == base.results[1:]
        # A call that could never push no longer asks. Any other ask is the base's.
        asks_for_nothing = case in ("no_connection", "two_connections_none_picked", RECOVERS) and harness == "claude_code"
        assert head.asks == (base.asks[1:] if asks_for_nothing else base.asks)
    else:
        assert head.asks == base.asks
        assert [_code(result) for result in head.results] == [_code(result) for result in base.results]
        assert not any(OWN_GIT in result for result in head.results)
