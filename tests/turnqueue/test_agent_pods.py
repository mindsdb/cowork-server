"""The jobs that start and stop an agent's pod and delete a branch volume.

``agent_pod_jobs.json`` is the contract with the controller, whose repository keeps the same file. Each side checks it
with its own models, so change both copies together. ``Controller`` answers the jobs on a fake Redis.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import fakeredis.aioredis
import pytest
from pydantic import ValidationError
from redis.exceptions import ConnectionError as RedisConnectionError

from cowork.streaming import cancellation
from cowork.turnqueue import agent_pods, producer
from cowork.turnqueue.agent_pod_contract import (
    AgentPodIds,
    AgentPodParams,
    AgentPodStop,
    BranchVolumeMount,
    BranchVolumeRef,
    ExtraFolderMount,
    PodJobReason,
)
from cowork.turnqueue.models import TurnJob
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
CONTRACT = json.loads((Path(__file__).parent / "agent_pod_jobs.json").read_text())

CELL = {"stdout": "", "stderr": "", "error": None, "logs": ""}
STARTED = CONTRACT["answers"]["start"]

# --- The contract ------------------------------------------------------------------


@pytest.mark.parametrize(("op", "params"), [(op, params) for op, refused in CONTRACT["refused_params"].items() for params in refused])
def test_params_the_controller_refuses_never_reach_a_job(op, params):
    """A hand-off stops the holder's pod before it sends the start, so a start that can't work must fail sooner."""
    model = {"start": AgentPodParams, "stop": AgentPodStop, "delete_volume": BranchVolumeRef}[op]
    with pytest.raises(ValidationError):
        model.model_validate(params)


def test_the_controllers_reasons_are_the_ones_callers_know():
    assert sorted(PodJobReason) == sorted(CONTRACT["reasons"])


def test_each_wait_leaves_a_job_30_seconds_in_the_queue():
    answered = CONTRACT["answered_within_seconds"]
    assert {op: agent_pods.WAIT_SECONDS[op] - seconds for op, seconds in answered.items()} == {"start": 30, "delete_volume": 30}


@pytest.mark.parametrize("folders", [
    [("notes", "/Users/ana/notes"), ("specs", "/Volumes/Work Disk/specs"), ("other", "/folders/other")],
    [("a", "/Users/ana/note"), ("b", "/Users/ana/notes")],  # one name begins the other, neither holds it
    [(f"f{n}", f"/Users/ana/f{n}") for n in range(16)],
])
def test_the_folders_a_project_saves_fit_a_start(folders):
    mounts = [ExtraFolderMount(name=name, mount_path=path) for name, path in folders]
    assert len(AgentPodParams(pod_kind="cli", image_digest=DIGEST, extra_folders=mounts).extra_folders) == len(folders)


class Controller:
    """Takes each job off its queue and sends ``replies``, each a kind and its data."""

    def __init__(self, r) -> None:
        self.r, self.jobs = r, []

    async def answer(self, *replies: tuple[str, dict]) -> None:
        while not (queues := await self.r.smembers(QUEUES)):
            await asyncio.sleep(0)
        (queue,) = queues
        while not (entries := await self.r.xrange(f"scratchpad:requests:{queue}")):
            await asyncio.sleep(0)
        raw = entries[-1][1]["payload"]
        job = TurnJob.model_validate_json(raw)
        assert (job.conversation_id, job.reply_stream) == (queue, f"scratchpad:reply:{queue}")
        self.jobs.append(json.loads(raw))
        # Another job's answer on the same stream, and a kind this build doesn't know.
        await self.send(job, "cell", {"pod_deleted": "another job's"}, correlation_id="another-job")
        await self.send(job, "a_later_kind", {})
        await self.send(job, "progress", {"phase": "pod"})
        for kind, data in replies:
            await self.send(job, kind, data)

    async def send(self, job: TurnJob, kind: str, data: dict, *, correlation_id: str | None = None) -> None:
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


@pytest.mark.parametrize(("sample", "call", "answered"), [
    ("start", lambda: agent_pods.start_agent_pod(ids=IDS, params=WITH_VOLUME),
     {"result": "created", "branch_volume": {"name": VOLUME, "result": "created", "zone": "us-east-1a"}}),
    # No field for the volume: an older controller refuses one it doesn't know, whatever its value.
    ("start_without_a_volume", lambda: agent_pods.start_agent_pod(ids=IDS, params=PLAIN), {"result": "reused", "branch_volume": None}),
    ("stop", lambda: agent_pods.stop_agent_pod(ids=IDS, volume_name=VOLUME), {"pod_deleted": True}),
    # In the volume's own queue, where it holds up no agent.
    ("delete_volume", lambda: _delete(), {"volume_deleted": True}),
])
async def test_each_job_and_its_answer_are_the_contracts(redis, sample, call, answered):
    expected = CONTRACT["jobs"][sample]
    answer, job = await _answered(redis, call(), ("cell", CONTRACT["answers"].get(sample) or CONTRACT["answers"][expected["op"]]))

    assert {**job, "correlation_id": None} == {**expected, "correlation_id": None}
    assert answer.model_dump().items() >= answered.items()


@pytest.mark.parametrize("call", [lambda: agent_pods.stop_agent_pod(ids=IDS, volume_name=VOLUME), lambda: _delete()], ids=["stop", "delete"])
async def test_what_was_gone_already_is_no_failure(redis, call):
    answer, _ = await _answered(redis, call(), ("cell", {**CELL, "pod_deleted": False, "volume_deleted": False}))
    assert list(answer.model_dump().values()) == [False]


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


@pytest.mark.parametrize("call", [lambda: agent_pods.stop_agent_pod(ids=IDS, volume_name=VOLUME), _delete], ids=["stop", "delete"])
async def test_an_older_controllers_cell_confirms_no_stop_and_no_delete(redis, call):
    with pytest.raises(agent_pods.PodJobUnanswered) as failed:
        await _answered(redis, call(), ("cell", CELL))

    assert failed.value.reason == "unexpected_reply"


@pytest.mark.parametrize(("op", "call", "canceled"), [
    ("start", lambda: agent_pods.start_agent_pod(ids=IDS, params=PLAIN), True),
    # A canceled stop or delete could leave what it was sent to remove.
    ("stop", lambda: agent_pods.stop_agent_pod(ids=IDS, volume_name=VOLUME), False),
    ("delete_volume", _delete, False),
])
async def test_a_wait_ends_and_only_a_start_is_canceled(redis, monkeypatch, op, call, canceled):
    monkeypatch.setitem(agent_pods.WAIT_SECONDS, op, 0.2)

    with pytest.raises(agent_pods.PodJobUnanswered) as failed:
        # Sooner than one whole blocking read, which would run past the wait.
        await asyncio.wait_for(call(), 1.5)

    assert (failed.value.op, failed.value.reason) == (op, "no_reply")
    assert await redis.exists(cancel_flag_key(failed.value.correlation_id)) == canceled


async def test_a_canceled_start_ends_before_the_stop_that_follows_it(redis):
    """The controller runs an agent's jobs one at a time, so without the flag the stop waits for the whole start."""
    starting = asyncio.create_task(agent_pods.start_agent_pod(ids=IDS, params=WITH_VOLUME))
    while not (entries := await redis.xrange(f"scratchpad:requests:{AGENT}")):
        await asyncio.sleep(0)
    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting

    assert await redis.exists(cancel_flag_key(json.loads(entries[0][1]["payload"])["correlation_id"]))


async def test_an_earlier_jobs_answer_is_never_read(redis):
    """The stream keeps the last job's answer for a while."""
    await _answered(redis, agent_pods.stop_agent_pod(ids=IDS, volume_name=VOLUME), ("cell", {**CELL, "pod_deleted": True}))
    await redis.delete(QUEUES, f"scratchpad:requests:{AGENT}")

    again, _ = await _answered(redis, agent_pods.stop_agent_pod(ids=IDS, volume_name=VOLUME), ("cell", {**CELL, "pod_deleted": False}))

    assert again.pod_deleted is False


@pytest.mark.parametrize(("op", "call", "canceled"), [
    ("start", lambda: agent_pods.start_agent_pod(ids=IDS, params=PLAIN), True),
    ("stop", lambda: agent_pods.stop_agent_pod(ids=IDS, volume_name=VOLUME), False),
    ("delete_volume", lambda: _delete(), False),
])
async def test_a_job_whose_send_is_unconfirmed_is_reported_as_what_it_is(redis, monkeypatch, owned_logger, op, call, canceled):
    """It may still be queued. A canceled stop or delete could leave what it was sent to remove."""
    async def lost(*_args, **_kwargs):
        raise RedisConnectionError("Connection closed by server.")

    logged = owned_logger(producer.logger.name, level=logging.WARNING)
    monkeypatch.setattr(redis, "xadd", lost)
    with pytest.raises(agent_pods.PodJobUnanswered) as failed:
        await call()

    assert failed.value.reason == "send_unconfirmed"
    assert await redis.exists(cancel_flag_key(failed.value.correlation_id)) == canceled
    assert_log_fields(logged.output(), event="remote_job_send_unconfirmed", operation=op, outcome="unconfirmed")


async def test_a_lost_redis_ends_the_wait_with_its_own_reason(redis, monkeypatch):
    async def lost(*_args, **_kwargs):
        raise RedisConnectionError("Connection closed by server.")

    monkeypatch.setattr(redis, "xread", lost)
    with pytest.raises(agent_pods.PodJobUnanswered) as failed:
        await agent_pods.start_agent_pod(ids=IDS, params=PLAIN)

    assert failed.value.reason == "redis_error"
    # The start is queued and may run, so its flag ends it before the stop that follows.
    assert await redis.exists(cancel_flag_key(failed.value.correlation_id))
