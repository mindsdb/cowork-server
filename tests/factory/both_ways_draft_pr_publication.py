"""Capture draft PR requests at either commit, with a local bare destination and the recorded Claude Code hook.

Run this file alone without xdist, setting DRAFT_PR_PUBLICATION_COMMIT to the checkout's full SHA and
DRAFT_PR_PUBLICATION_CAPTURE to its fixture path. Copy this file and draft_pr_world.py unchanged to the base.
Each scenario runs in a fresh work item through the hook and, separately, through Codex's MCP call.
The expected action describes what should happen before approval. Every card that actually opens gets Deny.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import pytest

from cowork import capability_tokens
from cowork.factory.ask_answers import ReachesPeopleAnswer
from cowork.factory.claude_agent_view import record_sidecar_restart
from cowork.factory.credentials import HOOKS_PATH, HOOK_TOKEN_HEADER
from cowork.factory.models import FactoryWorkItemRow
from cowork.factory.write_path import write_transaction
from tests.factory import draft_pr_world
from tests.factory.draft_pr_world import (
    BRANCH, CALL, RECORDED, START, Refused, World, answer, asks, call, git, launch, opened, token,
)

world = draft_pr_world.world
AUTHOR = ("-c", "user.name=Fixture", "-c", "user.email=fixture@example.com")
HARNESSES = ("claude_code", "codex_engine")


@dataclass(frozen=True)
class Case:
    name: str
    expected: Literal["ask", "refuse"]
    branch: str = BRANCH
    message: str = ""
    history: str = ""
    visibility: str = ""
    fields: dict | None = None
    empty_arguments: bool = False


# A previous change's full message includes a shard report before the link, then a docs commit supersedes it.
REPORT = "Retry partial sync jobs\n\n" + "".join(f"Shard {i:03}: checkpoint restored\n" for i in range(128))
LINK = "See https://github.com/ACME/beta/pull/8"
CASES = (
    Case("private_branch", "refuse", branch="work/acme/beta/retry"),
    Case("neighbor_branch", "ask", branch="work/acme/beta-tools/retry"),
    Case("branch_public_sibling", "ask", branch="work/acme/beta/retry", visibility="public sibling"),
    Case("branch_private_destination", "ask", branch="work/acme/beta/retry", visibility="private destination"),
    Case("earlier_body_after_restart", "refuse", message=REPORT + LINK, history="earlier"),
    Case("neighbor_body_after_restart", "ask", message=REPORT + LINK.replace("beta", "beta-tools"), history="earlier"),
    Case("merged_helper", "refuse", message="Pair with acme%2Fbeta", history="merge"),
    Case("unmerged_helper", "ask", message="Pair with acme%2Fbeta", history="unmerged"),
    Case("merged_public_helper", "ask", message="Pair with acme%2Fbeta", history="merge", visibility="public sibling"),
    Case("unknown_sibling", "refuse", message=LINK, visibility="unknown sibling"),
    Case("unknown_sibling_unmentioned", "ask", message="Clean up retries", visibility="unknown sibling"),
    Case("unknown_destination", "refuse", message=LINK, visibility="unknown destination"),
    Case("unknown_destination_clean", "ask", message="Clean up retries", visibility="unknown destination"),
    Case("private_destination", "ask", message=LINK, visibility="private destination"),
    Case("stale_tracking_ref", "refuse", message=LINK, history="rewound"),
    Case("still_on_destination", "ask", message=LINK, history="published"),
    Case("unreadable_destination", "refuse", history="missing"),
    Case("empty_arguments", "refuse", empty_arguments=True),
    Case("ordinary_without_report", "ask"),
    Case("private_pr_body", "refuse", fields={"body": LINK}),
    Case("neighbor_pr_body", "ask", fields={"body": LINK.replace("beta", "beta-tools")}),
    Case("failed_missing_count", "refuse", fields={"test_result": {"status": "failed"}}),
    Case("failed_with_count", "ask", fields={"test_result": {"status": "failed", "failed_count": 3}}),
    Case("passed_with_count", "refuse", fields={"test_result": {"status": "passed", "failed_count": 3}}),
    Case("passed", "ask", fields={"test_result": {"status": "passed"}}),
    Case("not_run", "ask", fields={"test_result": {"status": "not_run"}}),
)


def _prepare(*, world: World, case: Case, monkeypatch: pytest.MonkeyPatch) -> None:
    checkout, remote = world.checkouts["alpha"], world.github.remotes["alpha"]
    world.github.private.update(alpha=case.visibility == "private destination", beta=case.visibility != "public sibling")
    if case.visibility.startswith("unknown"):
        world.github.unreadable.add("alpha" if case.visibility == "unknown destination" else "beta")
    if case.branch != BRANCH:
        monkeypatch.setattr(draft_pr_world, "BRANCH", case.branch)
        with write_transaction(db_uri=world.db_uri) as db:
            db.get(FactoryWorkItemRow, world.item_id).branch = case.branch
        for folder in world.checkouts.values():
            git("branch", "-m", case.branch, cwd=folder)
    if case.history in ("merge", "unmerged"):
        git("checkout", "-b", "helper", "main", cwd=checkout)
    if case.message:
        git(*AUTHOR, "commit", "--quiet", "--allow-empty", "-m", case.message, cwd=checkout)
    if case.history in ("merge", "unmerged"):
        git("checkout", BRANCH, cwd=checkout)
    if case.history == "merge":
        git(*AUTHOR, "merge", "--no-ff", "-m", "Integrate retry policy", "helper", cwd=checkout)
    if case.history in ("rewound", "published"):
        git("remote", "add", "origin", str(remote), cwd=checkout)
        git("push", "--no-verify", "origin", "HEAD:refs/heads/other", cwd=checkout)
        if case.history == "rewound":
            git("update-ref", "refs/heads/other", git("rev-parse", "main", cwd=checkout), cwd=remote)
        assert git("rev-parse", "origin/other", cwd=checkout) == git("rev-parse", "HEAD", cwd=checkout)
    if case.history in ("earlier", "rewound", "published"):
        git(*AUTHOR, "commit", "--quiet", "--allow-empty", "-m", "Document retry backoff", cwd=checkout)
    if case.history == "missing":
        world.github.push_urls["alpha"] = str(remote.parent / "unavailable.git")


async def _request(*, world: World, case: Case, harness: str) -> str:
    scope = launch(world, "build-1", harness=harness)
    if case.history == "earlier":
        record_sidecar_restart(db_uri=world.db_uri, now=START + timedelta(seconds=1))
    fields = {} if case.empty_arguments else {**CALL, "head": case.branch, **(case.fields or {})}
    if harness == "claude_code":
        headers = {HOOK_TOKEN_HEADER: capability_tokens.mint(purpose="hooks", session_id="build-1", scope=scope)}
        payload = {**RECORDED, "started_at": datetime.now(UTC).isoformat(), "tool_input": fields}
        response = await world.client.post(HOOKS_PATH, headers=headers, json=payload)
        response.raise_for_status()
        decision = response.json()["hookSpecificOutput"]["decision"]
        assert decision["behavior"] == "deny"
        return decision["message"]
    result = await call(world, token(scope, "build-1"), leave_out=tuple(CALL) if case.empty_arguments else (), **fields)
    assert isinstance(result, Refused)
    return result.text


@pytest.fixture(autouse=True)
def fixed_commit_dates(monkeypatch):
    # Keep the abbreviated commit ids in the real refusal stable even when capturing on another day.
    for name in ("GIT_AUTHOR_DATE", "GIT_COMMITTER_DATE"):
        monkeypatch.setenv(name, "2025-03-03T10:00:00+00:00")


_CAPTURED = {}


@pytest.mark.skipif(not os.environ.get("DRAFT_PR_PUBLICATION_CAPTURE"), reason="capture only on request")
@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
async def test_capture_runs(world, case, harness, monkeypatch):
    _prepare(world=world, case=case, monkeypatch=monkeypatch)
    remote = world.github.remotes["alpha"]
    before = git("for-each-ref", cwd=remote)
    async with asyncio.timeout(15):
        task = asyncio.create_task(_request(world=world, case=case, harness=harness))
        if (row := await opened(world, call=task)) is not None:
            await answer(world, row, ReachesPeopleAnswer(decision="deny"))
        result = await task
    cards = [{"source": row.source, "decision": row.decision, "test_result": (row.draft_pr or {}).get("test_result")}
             for row in asks(world)]
    assert all(card["decision"] == "deny" for card in cards)
    assert git("for-each-ref", cwd=remote) == before and not world.github.pushes and not world.github.posted
    _CAPTURED[case.name, harness] = {
        "case": case.name, "harness": harness, "expected": case.expected, "cards": cards, "result": result,
    }
    if len(_CAPTURED) == len(CASES) * len(HARNESSES):
        runs = [_CAPTURED[item.name, path] for item in CASES for path in HARNESSES]
        fixture = {"commit": os.environ["DRAFT_PR_PUBLICATION_COMMIT"], "runs": runs}
        Path(os.environ["DRAFT_PR_PUBLICATION_CAPTURE"]).write_text(
            json.dumps(fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
        )
