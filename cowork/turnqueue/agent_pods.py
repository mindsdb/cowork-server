"""Start and stop an agent's pod, and delete its branch volume, through the controller.

Each function queues one job, waits for its answer and returns it typed. They take no session, and a caller holds no
database transaction across a call: a wait can last minutes, and one Factory transaction holds up every other write.

- ``PodJobRefused`` means the controller answered with an ``error``, whose ``reason`` it carries.
- ``PodJobUnanswered`` means nobody knows what the job did.

After either one from ``start_agent_pod``, the pod may exist: send ``stop_agent_pod`` with the same ids before
another agent starts on the volume. A stop and a delete can be sent again after either.
"""

from __future__ import annotations

import logging
import time
from typing import Literal, TypeVar
from uuid import uuid4

from pydantic import BaseModel, ValidationError
from redis.exceptions import RedisError

from cowork.common.settings.app_settings import TurnQueueSettings
from cowork.streaming.cancellation import stop_controller_turn
from cowork.turnqueue.agent_pod_contract import (
    AgentPodIds,
    AgentPodParams,
    AgentPodStarted,
    AgentPodStop,
    AgentPodStopped,
    BranchVolumeDeleted,
    BranchVolumeRef,
    PodJobFailure,
)
from cowork.turnqueue.models import TurnJob, TurnReply, TurnReplyHeader
from cowork.turnqueue.producer import enqueue_job
from cowork.turnqueue.redis_client import (
    REDIS_BLOCK_MS,
    get_redis,
    redis_deadline,
    reply_stream_key,
    xread_blocking,
)

logger = logging.getLogger(__name__)

Answer = TypeVar("Answer", bound=BaseModel)
PodJobOp = Literal["start", "stop", "delete_volume"]

#: How long each job's answer may take. The controller answers a start within 200 s of taking it and a delete within
#: 180 s, and each gets 30 s more for its time in the queue.
WAIT_SECONDS: dict[PodJobOp, float] = {"start": 230.0, "stop": 60.0, "delete_volume": 210.0}


class PodJobError(Exception):
    """A job that didn't succeed."""

    def __init__(self, *, op: PodJobOp, correlation_id: str, reason: str | None, detail: str) -> None:
        super().__init__(f"{op} failed ({reason or 'no reason'}): {detail}")
        self.op, self.correlation_id, self.reason, self.detail = op, correlation_id, reason, detail


class PodJobRefused(PodJobError):
    """The controller answered with an error. ``reason`` is a ``PodJobReason``, a reason this build doesn't know, or
    None when the job ended early or the controller doesn't know the job."""


class PodJobUnanswered(PodJobError):
    """No usable answer came. ``reason`` is ``send_unconfirmed``, ``redis_error``, ``no_reply`` or
    ``unexpected_reply``."""


async def start_agent_pod(*, ids: AgentPodIds, params: AgentPodParams) -> AgentPodStarted:
    """Start the agent's pod, or reuse the ready one that matches ``params``. Send it only while the agent is idle,
    since a start with other params replaces the pod."""
    job = _job(op="start", ids=ids, params=params)
    try:
        started = await _answer(job=job, op="start", model=AgentPodStarted)
    except PodJobRefused:
        raise
    except BaseException:
        # Nobody read the answer, as when the caller was canceled. The start may still run, and the stop that follows
        # would wait behind it.
        await stop_controller_turn(job.correlation_id, turn_id=job.conversation_id, reason="agent_pod_start_unanswered")
        raise
    asked = params.branch_volume.name if params.branch_volume else None
    mounted = started.branch_volume.name if started.branch_volume else None
    if mounted != asked:
        # The agent would work on the pod's own disk, or on another branch.
        raise _failed(PodJobUnanswered, job=job, op="start", reason="unexpected_reply",
                      detail=f"asked for volume {asked}, got {mounted}")
    return started


async def stop_agent_pod(*, ids: AgentPodIds, volume_name: str) -> AgentPodStopped:
    """Delete the agent's pod if it mounts ``volume_name``. Pass the ids it was started with, as recorded then, never the
    current ones."""
    job = _job(op="stop", ids=ids, params=AgentPodStop(volume_name=volume_name))
    return await _answer(job=job, op="stop", model=AgentPodStopped)


async def delete_branch_volume(
    *, volume_id: str, organization_id: str, user_id: str, project_id: str, volume: BranchVolumeRef,
) -> BranchVolumeDeleted:
    """Delete the volume and everything on it. ``volume_id`` is its row's id, whose queue keeps repeated deletes in
    order and holds up no agent. Commit the row's ``deleting`` state first (``branch_volumes.begin_delete``)."""
    # The volume's row takes the agent's place in the ids, and they are held to the same form.
    ids = AgentPodIds(agent_id=volume_id, organization_id=organization_id, user_id=user_id, project_id=project_id)
    return await _answer(job=_job(op="delete_volume", ids=ids, params=volume), op="delete_volume", model=BranchVolumeDeleted)


def _job(*, op: PodJobOp, ids: AgentPodIds, params: BaseModel) -> TurnJob:
    return TurnJob(
        op=op, conversation_id=ids.agent_id, correlation_id=str(uuid4()), reply_stream=reply_stream_key(ids.agent_id),
        organization_id=ids.organization_id, user_id=ids.user_id, project_id=ids.project_id,
        # Without the fields that are None: an older controller refuses one it doesn't know, whatever its value.
        params=params.model_dump(mode="json", exclude_none=True),
    )


async def _answer(*, job: TurnJob, op: PodJobOp, model: type[Answer]) -> Answer:
    """Queue ``job`` and return its ``cell`` as ``model``."""
    reply = await _last_reply(job=job, op=op)
    try:
        if reply.kind == "error":
            failure = PodJobFailure.model_validate(reply.data)
            raise _failed(PodJobRefused, job=job, op=op, reason=failure.reason, detail=failure.error)
        return model.model_validate(reply.data)
    except ValidationError as error:
        # A controller older than the job answers a cell without its fields.
        fields = ", ".join(".".join(map(str, problem["loc"])) for problem in error.errors())
        raise _failed(PodJobUnanswered, job=job, op=op, reason="unexpected_reply",
                      detail=f"the {reply.kind} reply is wrong or incomplete in: {fields}") from None


async def _last_reply(*, job: TurnJob, op: PodJobOp) -> TurnReply:
    """Queue ``job`` and return the ``cell`` or ``error`` that ends it."""
    r = get_redis()
    wait = WAIT_SECONDS[op]
    with redis_deadline(budget_s=wait) as deadline:
        try:
            last_id = await enqueue_job(
                r=r, job=job, jobs_stream=TurnQueueSettings().jobs_stream, turn_id=None,
            )
        except RedisError as error:
            raise _failed(PodJobUnanswered, job=job, op=op, reason="send_unconfirmed", detail=type(error).__name__) from error
        while (left := deadline - time.monotonic()) > 0:
            try:
                streams = await xread_blocking(
                    r=r, streams={job.reply_stream: last_id}, count=100,
                    # Never 0, which blocks for good.
                    block_ms=max(1, min(REDIS_BLOCK_MS, int(left * 1000))),
                )
            except RedisError as error:
                if time.monotonic() >= deadline:
                    break
                raise _failed(PodJobUnanswered, job=job, op=op, reason="redis_error", detail=type(error).__name__) from error
            for _stream, entries in streams or ():
                for last_id, fields in entries:
                    # Another job's reply is skipped before its kind is read, as the turn's relay does.
                    if TurnReplyHeader.model_validate_json(fields["payload"]).correlation_id != job.correlation_id:
                        continue
                    try:
                        reply = TurnReply.model_validate_json(fields["payload"])
                    except ValidationError:
                        continue  # a kind a later controller sends on the way, since both answers are known here
                    if reply.kind in ("cell", "error"):
                        return reply
    raise _failed(PodJobUnanswered, job=job, op=op, reason="no_reply", detail=f"no answer within {wait:.0f} s")


def _failed(kind: type[PodJobError], *, job: TurnJob, op: PodJobOp, reason: str | None, detail: str) -> PodJobError:
    logger.warning(
        "An agent pod's job failed",
        extra={"event": "agent_pod_job_failed", "operation": op, "reason": reason, "outcome": kind.__name__,
               "conversation_id": job.conversation_id, "request_id": job.correlation_id},
    )
    return kind(op=op, correlation_id=job.correlation_id, reason=reason, detail=detail)
