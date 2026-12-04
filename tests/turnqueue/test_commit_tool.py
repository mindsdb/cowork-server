"""The commit_artifacts host tool: a remote turn's anton saves what it staged mid-turn."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from uuid import uuid4

import fakeredis.aioredis
import pytest

from cowork.db.scoped import TenantScope
from cowork.services.artifact_commit import CommitUnavailable, SlugCommit, StagingTurn
from cowork.services.artifact_staging_apply import PathLists
from cowork.turnqueue import commit_tool
from cowork.turnqueue.commit_tool import MID_TURN_SLOT_WAIT_S, parse_commit_input, start_commit_tool
from cowork.turnqueue.redis_client import answer_queue_key

CORR = "corr-1"
CALL = "htool:" + "cd" * 16
TURN = StagingTurn(
    scope=TenantScope(org_mode=True, org_id="org-1", user_id="u1"), conversation_id=uuid4(), project_id="p1",
    project_path=Path("/efs/p1"), artifacts_base=Path("/efs/p1/.anton/artifacts"), user_id="u1",
)


@pytest.fixture
def redis():
    return fakeredis.aioredis.FakeRedis(decode_responses=True)


def _step(payload):
    return {"step": "host_tool_call", "call_id": CALL, "tool": "commit_artifacts", "input": payload}


async def _answer(redis, runner) -> dict:
    await asyncio.gather(*runner.pending_tasks(), return_exceptions=True)
    [entry] = [json.loads(e) for e in await redis.lrange(answer_queue_key(CORR), 0, -1)]
    return entry


@pytest.mark.parametrize("raw,expected", [
    ({"artifacts": [{"slug": "a", "changed": ["x.html"], "deleted": ["y.css"]}]},
     {"a": PathLists(changed=("x.html",), deleted=("y.css",))}),
    ({"artifacts": [{"slug": "a", "changed": None, "deleted": []}]}, {"a": None}),
    ({"artifacts": [{"slug": "a", "changed": ["x"]}]}, {"a": PathLists(changed=("x",), deleted=())}),
])
def test_valid_input_is_parsed(raw, expected):
    assert parse_commit_input(raw) == expected


@pytest.mark.parametrize("raw", [
    {}, {"artifacts": []}, {"artifacts": "a"}, {"artifacts": [{"slug": "../x", "changed": []}]},
    {"artifacts": [{"slug": ".manifest", "changed": []}]}, {"artifacts": [{"slug": "a", "changed": [1]}]},
    {"artifacts": [{"slug": f"s{i}", "changed": None} for i in range(51)]},
])
def test_bad_input_is_refused(raw):
    assert isinstance(parse_commit_input(raw), str)


async def test_a_call_commits_by_list_without_waiting_and_answers_per_slug(redis, monkeypatch):
    asked = {}

    async def fake_commit(turn, **kwargs):
        asked.update(kwargs, turn=turn)
        return [
            SlugCommit("a", "saved", skipped=("latest.csv",)),
            SlugCommit("b", "refused", reason="not_owner", owner_id="u2", name="B"),
        ]

    async def fake_names(*, bearer_token, owner_ids):
        assert bearer_token == "bearer"
        return {owner: "Ann" for owner in owner_ids}

    monkeypatch.setattr(commit_tool, "commit_staged", fake_commit)
    monkeypatch.setattr(commit_tool, "owner_names", fake_names)
    tool = start_commit_tool(turn=TURN, correlation_id=CORR, writes_allowed=lambda: True, bearer_token="bearer", r=redis)
    runner = tool.runner

    runner.start(_step({"artifacts": [{"slug": "a", "changed": ["x"], "deleted": []}, {"slug": "b", "changed": None}]}))
    entry = await _answer(redis, runner)

    assert tool.told == {"a": ("saved", None, ("latest.csv",)), "b": ("refused", "not_owner", ())}

    assert entry["ok"] is True
    assert json.loads(entry["text"]) == {"results": [
        {"slug": "a", "status": "saved", "reason": None, "owner": None, "detail": None, "skipped": ["latest.csv"]},
        {"slug": "b", "status": "refused", "reason": "not_owner", "owner": "Ann", "detail": None, "skipped": []},
    ]}
    assert asked["turn"] is TURN
    assert asked["requests"] == {"a": PathLists(changed=("x",), deleted=()), "b": None}
    assert (asked["lock_wait_s"], asked["slot_wait_s"]) == (0, MID_TURN_SLOT_WAIT_S)


async def test_a_turn_that_may_not_write_is_refused(redis, monkeypatch):
    async def fake_commit(turn, **kwargs):
        raise AssertionError("committed")

    monkeypatch.setattr(commit_tool, "commit_staged", fake_commit)
    runner = start_commit_tool(turn=TURN, correlation_id=CORR, writes_allowed=lambda: False, bearer_token="", r=redis).runner

    runner.start(_step({"artifacts": [{"slug": "a", "changed": ["x"]}]}))
    entry = await _answer(redis, runner)

    assert entry["ok"] is False
    assert "cannot change files" in entry["text"]


async def test_an_unreadable_staging_fails_every_slug(redis, monkeypatch):
    async def fake_commit(turn, **kwargs):
        raise CommitUnavailable("FilesystemBusy")

    monkeypatch.setattr(commit_tool, "commit_staged", fake_commit)
    runner = start_commit_tool(turn=TURN, correlation_id=CORR, writes_allowed=lambda: True, bearer_token="", r=redis).runner

    runner.start(_step({"artifacts": [{"slug": "a", "changed": ["x"]}, {"slug": "b", "changed": ["y"]}]}))
    entry = await _answer(redis, runner)

    assert [result["status"] for result in json.loads(entry["text"])["results"]] == ["failed", "failed"]
