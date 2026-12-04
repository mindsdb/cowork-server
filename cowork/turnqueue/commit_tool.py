"""The commit_artifacts host tool.

A remote turn that stages its artifacts asks this server to commit them in
the middle of the turn, so the person sees each change in the preview while
the turn runs. anton's own code calls it after its artifact tools and after
each scratchpad cell; the model never sees the tool. The call names each
slug with the paths anton saw change, or null for a whole comparison. A
commit here never waits: a busy lock or a full file store answers `failed`,
and the turn's end commits whatever is left.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import redis.asyncio as aioredis
from anton.core.artifacts import staging_contract as sc

from cowork.services.artifact_commit import CommitUnavailable, SlugCommit, StagingTurn, commit_staged
from cowork.services.artifact_staging_apply import PathLists
from cowork.services.artifact_staging_messages import owner_names
from cowork.services.artifact_staging_read import is_staged_slug
from cowork.turnqueue.host_tools import EmitStep, HostCall, HostToolOutcome, HostToolRunner

MID_TURN_SLOT_WAIT_S = 0.5
_NOT_ALLOWED = "Refused (not_allowed): this turn cannot change files."
_BAD_INPUT = "Refused (bad_input): {}"


def _strings(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def parse_commit_input(raw: Mapping) -> dict[str, PathLists | None] | str:
    """slug -> PathLists, or None for a whole comparison; a refusal text for
    input anton never sends."""
    items = raw.get("artifacts") if isinstance(raw, Mapping) else None
    if not isinstance(items, list) or not items:
        return _BAD_INPUT.format("name at least one artifact.")
    if len(items) > sc.COMMIT_MAX_SLUGS:
        return _BAD_INPUT.format(f"at most {sc.COMMIT_MAX_SLUGS} artifacts per call.")
    parsed: dict[str, PathLists | None] = {}
    for item in items:
        if not isinstance(item, Mapping) or not is_staged_slug(item.get("slug")):
            return _BAD_INPUT.format("each entry needs a slug.")
        changed, deleted = item.get("changed"), item.get("deleted", [])
        if changed is None:
            parsed[item["slug"]] = None
            continue
        if not _strings(changed) or not _strings(deleted):
            return _BAD_INPUT.format("changed and deleted are lists of paths.")
        parsed[item["slug"]] = PathLists(changed=tuple(changed), deleted=tuple(deleted))
    return parsed


@dataclass(frozen=True)
class CommitTool:
    """A turn's commit_artifacts runner, and what each call last told the model
    about each slug: (status, reason, skipped paths)."""

    runner: HostToolRunner
    told: dict[str, tuple[str, str | None, tuple[str, ...]]]


def start_commit_tool(
    *, turn: StagingTurn, correlation_id: str, writes_allowed: Callable[[], bool], bearer_token: str,
    r: aioredis.Redis | None = None,
) -> CommitTool:
    """The runner that answers this turn's commit_artifacts calls.
    ``writes_allowed`` is read at each call: the controller can downgrade the
    turn to an ephemeral workspace after it was queued."""
    told: dict[str, tuple[str, str | None, tuple[str, ...]]] = {}

    async def execute(call: HostCall, emit_step: EmitStep) -> HostToolOutcome:
        if not writes_allowed():
            return HostToolOutcome(_NOT_ALLOWED, ok=False)
        requests = parse_commit_input(call.input)
        if isinstance(requests, str):
            return HostToolOutcome(requests, ok=False)
        try:
            results = await commit_staged(
                turn, requests=requests, lock_wait_s=0, slot_wait_s=MID_TURN_SLOT_WAIT_S,
            )
        except CommitUnavailable:
            results = [SlugCommit(slug, "failed") for slug in requests]
        names = await owner_names(
            bearer_token=bearer_token,
            owner_ids={result.owner_id for result in results if result.reason == "not_owner" and result.owner_id},
        )
        answer = {"results": [result.wire(names.get(result.owner_id or "")) for result in results]}
        for result in results:
            told[result.slug] = (result.status, result.reason, result.skipped)
        return HostToolOutcome(json.dumps(answer, ensure_ascii=False), ok=True)

    runner = HostToolRunner(
        correlation_id=correlation_id,
        timeouts={sc.COMMIT_TOOL_NAME: int(sc.COMMIT_TIMEOUT_S)},
        execute=execute,
        r=r,
    )
    return CommitTool(runner=runner, told=told)
