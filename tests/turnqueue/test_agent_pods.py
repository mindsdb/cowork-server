"""The jobs that start and stop an agent's pod and delete a branch volume.

``Controller`` answers them on a fake Redis, and checks each job against a copy of the contract first, as strictly as
the controller does: it refuses a field it doesn't know. When the contract changes, change the copy with it.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Annotated, Literal

import fakeredis.aioredis
import pytest
from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError
from redis.exceptions import ConnectionError as RedisConnectionError

from cowork.streaming import cancellation
from cowork.turnqueue import agent_pods
from cowork.turnqueue.agent_pod_contract import (
    AgentPodIds,
    AgentPodParams,
    BranchVolumeMount,
    BranchVolumeRef,
    ExtraFolderMount,
    PodJobReason,
)
from cowork.turnqueue.redis_client import cancel_flag_key
from tests._logging_assertions import assert_log_fields

AGENT, ORGANIZATION, PERSON, PROJECT, ITEM, VOLUME_ID = (
    f"{number}a000000-0000-4000-8000-00000000000a" for number in range(1, 7)
)
IDS = AgentPodIds(agent_id=AGENT, organization_id=ORGANIZATION, user_id=PERSON, project_id=PROJECT)
VOLUME = "bv-" + "0123456789" * 4
REF = BranchVolumeRef(name=VOLUME, work_item_id=ITEM, branch="feat/eng-1")
MOUNT = BranchVolumeMount(**REF.model_dump(), may_create=True)
DIGEST = "sha256:" + "ab" * 32
PLAIN = AgentPodParams(pod_kind="cli", image_digest=DIGEST)
WITH_VOLUME = AgentPodParams(
    pod_kind="runtime", image_digest=DIGEST, branch_volume=MOUNT,
    extra_folders=(ExtraFolderMount(name="notes-3f9a1c2b", mount_path="/Users/ana/notes"),),
)
QUEUES = "scratchpad:requests:queues"

# --- A copy of the contract --------------------------------------------------------

_Uuid = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$")]
_Name = Annotated[str, StringConstraints(pattern=r"^bv-[0-9a-f]{40}$")]
_Branch = Annotated[str, StringConstraints(min_length=1, max_length=255, pattern=r"^[^\x00-\x1f\x7f]+$")]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _DeleteParams(_Strict):
    name: _Name
    work_item_id: _Uuid
    branch: _Branch


class _Volume(_DeleteParams):
    may_create: bool


class _Folder(_Strict):
    name: str
    mount_path: str


class _StartParams(_Strict):
    pod_kind: Literal["runtime", "cli"]
    image_digest: Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]
    extra_folders: list[_Folder] = []
    branch_volume: _Volume | None = None


class _NoParams(_Strict):
    pass


class _Job(_Strict):
    op: Literal["start", "stop", "delete_volume"]
    conversation_id: _Uuid
    correlation_id: _Uuid
    reply_stream: str
    organization_id: _Uuid
    user_id: _Uuid
    project_id: _Uuid | None
    deadline_ms: None
    params: dict


_PARAMS = {"start": _StartParams, "stop": _NoParams, "delete_volume": _DeleteParams}

CELL = {"stdout": "", "stderr": "", "error": None, "logs": ""}
STARTED = {**CELL, "result": "created", "pod_name": "sp-agent-1", "pod_kind": "runtime", "image_digest": DIGEST,
           "branch_volume": {"name": VOLUME, "result": "created", "zone": "us-east-1a"}}


@pytest.mark.parametrize("folders", [
    [("notes", "/Users/ana/notes"), ("specs", "/Volumes/Work Disk/specs"), ("other", "/folders/other")],
    [("a", "/Users/ana/note"), ("b", "/Users/ana/notes")],  # one name begins the other, neither holds it
    [(f"f{n}", f"/Users/ana/f{n}") for n in range(17)],  # a project's 16 folders and its Library folder
])
def test_a_launchs_folders_fit_a_start(folders):
    mounts = [ExtraFolderMount(name=name, mount_path=path) for name, path in folders]
    assert len(AgentPodParams(pod_kind="cli", image_digest=DIGEST, extra_folders=mounts).extra_folders) == len(folders)


@pytest.mark.parametrize("folders", [
    [("a/b", "/Users/ana/n")], [("..", "/Users/ana/n")], [("", "/Users/ana/n")], [("n" * 256, "/Users/ana/n")],
    [("n", "/home/agent/n")], [("n", "/branch/n")], [("n", "/Users")], [("n", "/Users/../etc/n")], [("n", "/Users/ana/")],
    [("n", "//Users/ana")], [("n", "Users/ana/n")], [("n", "/Users/ana/a:b")], [("n", "/Users" + ("/" + "a" * 200) * 6)],
    [("same", "/Users/ana/a"), ("same", "/Users/ana/b")],
    [("a", "/Users/ana/n"), ("b", "/Users/ana/n-old"), ("c", "/Users/ana/n/sub")],
    [(f"f{n}", f"/Users/ana/f{n}") for n in range(18)],
])
def test_folders_the_controller_would_refuse_never_reach_a_job(folders):
    """A hand-off stops the holder's pod before it sends the start, so a start that can't work must fail sooner."""
    with pytest.raises(ValidationError):
        AgentPodParams(pod_kind="cli", image_digest=DIGEST, extra_folders=[
            {"name": name, "mount_path": path} for name, path in folders])


class Controller:
    """Takes each job off its queue, holds it to the contract, and sends ``replies``, each a kind and its data."""

    def __init__(self, r) -> None:
        self.r, self.jobs = r, []

    async def answer(self, *replies: tuple[str, dict]) -> None:
        while not (queues := await self.r.smembers(QUEUES)):
            await asyncio.sleep(0)
        (queue,) = queues
        while not (entries := await self.r.xrange(f"scratchpad:requests:{queue}")):
            await asyncio.sleep(0)
        raw = entries[-1][1]["payload"]
        job = _Job.model_validate_json(raw)
        _PARAMS[job.op].model_validate_json(json.dumps(json.loads(raw)["params"]))
        assert (job.conversation_id, job.reply_stream) == (queue, f"scratchpad:reply:{queue}")
        self.jobs.append(json.loads(raw))
        # Another job's answer on the same stream, and a kind this build doesn't know.
        await self.send(job, "cell", {"pod_deleted": "another job's"}, correlation_id="another-job")
        await self.send(job, "a_later_kind", {})
        await self.send(job, "progress", {"phase": "pod"})
        for kind, data in replies:
            await self.send(job, kind, data)

    async def send(self, job: _Job, kind: str, data: dict, *, correlation_id: str | None = None) -> None:
        payload = {"correlation_id": correlation_id or job.correlation_id, "kind": kind, "data": data, "n": None}
        await self.r.xadd(job.reply_stream, {"payload": json.dumps(payload)})


@pytest.fixture
def redis(monkeypatch):
    r = fakeredis.aioredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(agent_pods, "get_redis", lambda: r)
    monkeypatch.setattr(cancellation, "get_redis", lambda: r)
    return r


async def _answered(redis, call, *replies):
    """What ``call`` returns when the controller sends ``replies``, and the job it took."""
    controller = Controller(redis)
    answer, _ = await asyncio.wait_for(asyncio.gather(call, controller.answer(*replies), return_exceptions=True), 10)
    (job,) = controller.jobs
    if isinstance(answer, Exception):
        raise answer
    return answer, job


def _delete():
    return agent_pods.delete_branch_volume(
        volume_id=VOLUME_ID, organization_id=ORGANIZATION, user_id=PERSON, project_id=PROJECT, volume=REF)


# --- Each job, and its answer ----------------------------------------------------------


async def test_a_start_sends_the_volume_and_returns_what_was_mounted(redis):
    started, job = await _answered(redis, agent_pods.start_agent_pod(ids=IDS, params=WITH_VOLUME), ("cell", STARTED))

    assert job["op"] == "start" and job["conversation_id"] == AGENT
    assert (job["organization_id"], job["user_id"], job["project_id"]) == (ORGANIZATION, PERSON, PROJECT)
    assert job["params"] == {
        "pod_kind": "runtime", "image_digest": DIGEST,
        "extra_folders": [{"name": "notes-3f9a1c2b", "mount_path": "/Users/ana/notes"}],
        "branch_volume": {"name": VOLUME, "work_item_id": ITEM, "branch": "feat/eng-1", "may_create": True},
    }
    assert (started.result, started.branch_volume.result, started.branch_volume.zone) == ("created", "created", "us-east-1a")


async def test_a_start_with_no_volume_sends_no_field_for_one(redis):
    """An older controller refuses a field it doesn't know, whatever its value."""
    started, job = await _answered(
        redis, agent_pods.start_agent_pod(ids=IDS, params=PLAIN),
        ("cell", {**{key: value for key, value in STARTED.items() if key != "branch_volume"}, "pod_kind": "cli"}),
    )

    assert "branch_volume" not in job["params"]
    assert started.branch_volume is None


@pytest.mark.parametrize("deleted", [True, False])
async def test_a_stop_names_the_pod_by_its_ids_alone(redis, deleted):
    stopped, job = await _answered(redis, agent_pods.stop_agent_pod(ids=IDS), ("cell", {**CELL, "pod_deleted": deleted}))

    assert (job["op"], job["conversation_id"], job["params"]) == ("stop", AGENT, {})
    assert stopped.pod_deleted is deleted


@pytest.mark.parametrize("deleted", [True, False])
async def test_a_delete_waits_in_the_volumes_own_queue(redis, deleted):
    answer, job = await _answered(redis, _delete(), ("cell", {**CELL, "volume_deleted": deleted}))

    assert (job["op"], job["conversation_id"]) == ("delete_volume", VOLUME_ID)
    assert job["params"] == {"name": VOLUME, "work_item_id": ITEM, "branch": "feat/eng-1"}
    assert answer.volume_deleted is deleted


@pytest.mark.parametrize("name", [ORGANIZATION, "bv-" + "A" * 40, "bv-" + "a" * 39, f"{VOLUME}\n"])
def test_no_job_can_name_anything_but_a_branch_volume(name):
    """An organization's shared storage is named by the organization's bare id."""
    with pytest.raises(ValidationError):
        BranchVolumeRef(name=name, work_item_id=ITEM, branch="main")


@pytest.mark.parametrize("ids", [{"user_id": PERSON.upper()}, {"project_id": ""}, {"agent_id": "coordinator"}])
def test_an_id_in_another_form_never_leaves(ids):
    with pytest.raises(ValidationError):
        AgentPodIds(**{**IDS.model_dump(), **ids})


# --- Failures ------------------------------------------------------------------------------


@pytest.mark.parametrize("reason", [*PodJobReason, "a_later_reason", None])
async def test_a_refusal_carries_its_reason(redis, reason, owned_logger):
    logged = owned_logger(agent_pods.logger.name, level=logging.WARNING)
    data = {"error": "it says why"} if reason is None else {"error": "it says why", "reason": reason}
    with pytest.raises(agent_pods.PodJobRefused) as refused:
        await _answered(redis, agent_pods.start_agent_pod(ids=IDS, params=WITH_VOLUME), ("error", data))

    assert (refused.value.op, refused.value.reason, refused.value.detail) == ("start", reason, "it says why")
    assert_log_fields(logged.output(), event="agent_pod_job_failed", operation="start", reason=reason,
                      request_id=refused.value.correlation_id)


@pytest.mark.parametrize("cell", [
    CELL,  # a controller older than agent pods made another pod
    {**STARTED, "branch_volume": None},
    {**STARTED, "branch_volume": {"name": "bv-" + "f" * 40, "result": "found", "zone": None}},
], ids=["no-result", "no-volume", "another-volume"])
async def test_a_pod_without_the_branchs_volume_is_no_start(redis, cell):
    with pytest.raises(agent_pods.PodJobUnanswered) as failed:
        await _answered(redis, agent_pods.start_agent_pod(ids=IDS, params=WITH_VOLUME), ("cell", cell))

    assert failed.value.reason == "unexpected_reply"


@pytest.mark.parametrize("call", [lambda: agent_pods.stop_agent_pod(ids=IDS), _delete], ids=["stop", "delete"])
async def test_an_older_controllers_cell_confirms_no_stop_and_no_delete(redis, call):
    with pytest.raises(agent_pods.PodJobUnanswered) as failed:
        await _answered(redis, call(), ("cell", CELL))

    assert failed.value.reason == "unexpected_reply"


def test_each_wait_is_the_contracts():
    assert agent_pods.WAIT_SECONDS == {"start": 200, "stop": 60, "delete_volume": 180}


@pytest.mark.parametrize(("op", "call", "canceled"), [
    ("start", lambda: agent_pods.start_agent_pod(ids=IDS, params=PLAIN), True),
    # A canceled stop or delete could leave what it was sent to remove.
    ("stop", lambda: agent_pods.stop_agent_pod(ids=IDS), False),
    ("delete_volume", _delete, False),
])
async def test_a_wait_ends_and_only_a_start_is_canceled(redis, monkeypatch, op, call, canceled):
    monkeypatch.setitem(agent_pods.WAIT_SECONDS, op, 0.2)

    with pytest.raises(agent_pods.PodJobUnanswered) as failed:
        # Sooner than one whole blocking read, which would run past the wait.
        await asyncio.wait_for(call(), 1.5)

    assert (failed.value.op, failed.value.reason) == (op, "no_reply")
    assert await redis.exists(cancel_flag_key(failed.value.correlation_id)) == canceled


async def test_an_earlier_jobs_answer_is_never_read(redis):
    """The stream keeps the last job's answer for a while."""
    await _answered(redis, agent_pods.stop_agent_pod(ids=IDS), ("cell", {**CELL, "pod_deleted": True}))
    await redis.delete(QUEUES, f"scratchpad:requests:{AGENT}")

    again, _ = await _answered(redis, agent_pods.stop_agent_pod(ids=IDS), ("cell", {**CELL, "pod_deleted": False}))

    assert again.pod_deleted is False


async def test_a_job_that_never_reached_the_queue_is_reported(redis, monkeypatch):
    async def lost(*_args, **_kwargs):
        raise RedisConnectionError("Connection closed by server.")

    monkeypatch.setattr(redis, "xadd", lost)
    with pytest.raises(agent_pods.PodJobUnanswered) as failed:
        await agent_pods.stop_agent_pod(ids=IDS)

    assert failed.value.reason == "send_unconfirmed"


async def test_a_lost_redis_ends_the_wait_with_its_own_reason(redis, monkeypatch):
    async def lost(*_args, **_kwargs):
        raise RedisConnectionError("Connection closed by server.")

    monkeypatch.setattr(redis, "xread", lost)
    with pytest.raises(agent_pods.PodJobUnanswered) as failed:
        await agent_pods.start_agent_pod(ids=IDS, params=PLAIN)

    assert failed.value.reason == "redis_error"
    # The start is queued and may run, so its flag ends it before the stop that follows.
    assert await redis.exists(cancel_flag_key(failed.value.correlation_id))
