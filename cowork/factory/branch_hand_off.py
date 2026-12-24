"""Give a branch's cloud volume to an agent: stop the pod that has it, start the agent's pod with it, and record each
step (``branch_volumes``).

These run on the event loop, for the organization of the bound settings scope. Each write is a short transaction on a
worker thread, and nothing is held while a job runs. A server that dies on the way leaves the volume in a phase, which
keeps every other agent off it, and ``branch_volume_tasks`` calls ``free_stale`` on it.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from sqlmodel import Session

from cowork.factory.branch_volumes import (
    Phase, StaleHandOff, begin_hand_off, begin_stop, claim_stale, mount_of, pod_ids, record_start, release, take_over,
    volume_for_branch,
)
from cowork.factory.branch_worktrees import Holder, WorktreeHeld, _held, agents_as_holder, stop_idle_holder
from cowork.factory.models import FactoryBranchVolume, FactorySessionRow
from cowork.factory.session_state import AgentHarness
from cowork.factory.write_path import write_transaction
from cowork.turnqueue.agent_pod_contract import AgentPodIds, AgentPodParams, AgentPodStarted
from cowork.turnqueue.agent_pods import WAIT_SECONDS, PodJobError, start_agent_pod, stop_agent_pod

logger = logging.getLogger(__name__)

#: The states between turns, in which an agent can lose its volume. An ended agent stays on the row until then.
_TRANSFERABLE = frozenset({"idle", "stopped", "interrupted", "failed", "done"})
#: How long the writes beside a job, and the difference between two servers' clocks, can add to a phase.
_MARGIN_SECONDS = 60.0
#: How long a server that is alive can be in each phase. A failed start's stop comes in ``starting`` too.
STALE_AFTER: dict[Phase, timedelta] = {
    "stopping": timedelta(seconds=WAIT_SECONDS["stop"] + _MARGIN_SECONDS),
    "starting": timedelta(seconds=WAIT_SECONDS["start"] + WAIT_SECONDS["stop"] + _MARGIN_SECONDS),
}


class AntonHasNoVolume(ValueError):
    """An Anton agent works in a folder of its own and mounts no branch volume. So it can neither take a branch's
    uncommitted files over from another agent nor pass its own on."""

    def __init__(self) -> None:
        super().__init__(
            "An Anton agent can't take over a branch's uncommitted files, or hand its own to another agent. "
            "Commit and push the work first, or use a Claude Code or Codex agent.")


async def start_on_branch(
    *, db_uri: str, work_item_id: str, branch: str, agent: AgentPodIds, harness: AgentHarness, params: AgentPodParams,
) -> AgentPodStarted:
    """Start ``agent``'s pod with its branch's volume, which this records at the first start. The agent is new on the
    branch, or it has the volume and its pod went.

    Send it for the agent that has the volume only while it is idle or its pod is known to be gone: a start that fails
    stops the pod, and a running turn with it. This can't check that, since an agent whose pod died mid-turn also reads
    as working.

    Raises ``WorktreeHeld`` when another agent has the volume (``hand_off``), ``AntonHasNoVolume``, what
    ``volume_for_branch`` and ``begin_hand_off`` raise, and ``PodJobError`` when a job failed. After a failed start
    nobody has the volume, and the start can be sent again."""
    return await _move(db_uri=db_uri, work_item_id=work_item_id, branch=branch, holder_id=None, agent=agent,
                       harness=harness, params=params)


async def hand_off(
    *, db_uri: str, work_item_id: str, branch: str, from_agent_id: str, agent: AgentPodIds, harness: AgentHarness,
    params: AgentPodParams,
) -> AgentPodStarted:
    """Stop the pod of ``from_agent_id``, which has the branch's volume and is between turns, and start ``agent``'s
    pod with the same volume. Raises as ``start_on_branch`` does, also when that agent is busy or isn't the holder."""
    return await _move(db_uri=db_uri, work_item_id=work_item_id, branch=branch, holder_id=from_agent_id, agent=agent,
                       harness=harness, params=params)


async def stop_holder(*, db_uri: str, volume_id: str, holder: AgentPodIds) -> bool:
    """Stop ``holder``'s pod and leave nobody with the volume, which stays. False when ``holder`` doesn't have it, or a
    hand-off is under way. Raises ``PodJobError`` when the stop failed; the pass then tries it again."""
    return await free(db_uri=db_uri, claim=lambda session: begin_stop(
        session=session, volume_id=volume_id, holder=holder, now=datetime.now(UTC)))


async def free_stale(*, db_uri: str, stale: StaleHandOff) -> bool:
    """Finish a hand-off or a stop whose server died: stop the recorded holder's pod and leave nobody with the volume.
    The row doesn't hold what the incoming agent's start needs, so the person starts that agent again. False when
    another server took it first."""
    return await free(db_uri=db_uri, claim=lambda session: claim_stale(
        session=session, volume_id=stale.volume_id, since=stale.since, now=datetime.now(UTC)))


async def free(*, db_uri: str, claim: Callable[[Session], FactoryBranchVolume | None]) -> bool:
    """Stop the holder's pod of the volume that ``claim`` takes for this server, and release the volume."""
    claimed = await write(db_uri=db_uri, change=claim)
    return claimed is not None and await _stop_and_release(db_uri=db_uri, volume=claimed)


async def write[T](*, db_uri: str, change: Callable[[Session], T]) -> T:
    """Run ``change`` in one write transaction on a worker thread."""
    def run() -> T:
        with write_transaction(db_uri=db_uri) as session:
            return change(session)

    return await asyncio.to_thread(run)


async def stop_recorded(*, ids: AgentPodIds) -> None:
    """Stop the pod a volume's row names."""
    stopped = await stop_agent_pod(ids=ids)
    if not stopped.pod_deleted:
        # Normal: the pod never started, or it is gone already.
        logger.info("A branch volume's recorded pod was already gone",
                    extra={"event": "branch_volume_pod_gone", "session_id": ids.agent_id})


async def _move(
    *, db_uri: str, work_item_id: str, branch: str, holder_id: str | None, agent: AgentPodIds, harness: AgentHarness,
    params: AgentPodParams,
) -> AgentPodStarted:
    if harness == "anton":
        raise AntonHasNoVolume
    begun = await write(db_uri=db_uri, change=lambda session: _claim(
        session=session, work_item_id=work_item_id, branch=branch, holder_id=holder_id, agent=agent))
    holder = pod_ids(volume=begun, slot="holder")
    # The agent's own start replaces its pod or reuses it.
    if holder is not None and holder != agent:
        await stop_recorded(ids=holder)
    taken = await write(db_uri=db_uri, change=lambda session: take_over(
        session=session, volume_id=begun.id, incoming=agent, since=begun.handoff_started_at, now=datetime.now(UTC)))
    if taken is None:
        raise WorktreeHeld("holder_changed")
    try:
        started = await start_agent_pod(
            ids=agent, params=params.model_copy(update={"branch_volume": mount_of(volume=taken)}))
    except PodJobError:
        # The pod may exist all the same, and no other agent may start before it is stopped.
        try:
            await _stop_and_release(db_uri=db_uri, volume=taken)
        except PodJobError:
            logger.warning("A failed start's pod couldn't be stopped; the next pass over the volumes tries again",
                           extra={"event": "branch_volume_stop_failed", "session_id": agent.agent_id})
        raise
    zone = started.branch_volume.zone if started.branch_volume else None
    ready = await write(db_uri=db_uri, change=lambda session: record_start(
        session=session, volume_id=taken.id, holder=agent, zone=zone, since=taken.handoff_started_at, now=datetime.now(UTC)))
    if ready is None:
        # Another server took this start for dead, and stops the pod itself.
        raise WorktreeHeld("holder_changed")
    return started


def _claim(
    *, session: Session, work_item_id: str, branch: str, holder_id: str | None, agent: AgentPodIds,
) -> FactoryBranchVolume:
    """Promise the branch's volume to ``agent``, if ``holder_id`` or nobody else has it and may lose it now."""
    volume = volume_for_branch(
        session=session, owner_user_id=agent.user_id, work_item_id=work_item_id, branch=branch, now=datetime.now(UTC))
    if holder_id is not None and _is_anton(session=session, agent_id=holder_id):
        raise AntonHasNoVolume
    holder, incoming = pod_ids(volume=volume, slot="holder"), pod_ids(volume=volume, slot="incoming")
    if volume.handoff_phase is not None:
        mover = incoming or holder
        named = agents_as_holder(session=session, db_uri=None, ids=[mover.agent_id] if mover else [])
        raise WorktreeHeld("worktree_held", named.model_copy(update={"holder_busy": True}))
    # An agent that has the volume keeps it, as when its hand-off is sent twice.
    if holder != agent:
        other = _holder(session=session, holder=holder)
        if other.holder_busy or other.holder_session_id != holder_id:
            raise _held(other, "holder_changed")
        stop_idle_holder(session=session, holder=other)
    begun = begin_hand_off(session=session, volume_id=volume.id, holder=holder, incoming=agent, now=datetime.now(UTC))
    if begun is None:
        raise WorktreeHeld("holder_changed")
    return begun


def _holder(*, session: Session, holder: AgentPodIds | None) -> Holder:
    return agents_as_holder(session=session, db_uri=None, ids=[holder.agent_id] if holder else [], transferable=_TRANSFERABLE)


def _is_anton(*, session: Session, agent_id: str) -> bool:
    row = session.get(FactorySessionRow, agent_id)
    return row is not None and row.projection["harness"] == "anton"


async def _stop_and_release(*, db_uri: str, volume: FactoryBranchVolume) -> bool:
    """Stop the pod of the holder of ``volume``, whose phase this server began, and leave nobody with the volume."""
    holder = pod_ids(volume=volume, slot="holder")
    if holder is not None:
        await stop_recorded(ids=holder)
    released = await write(db_uri=db_uri, change=lambda session: release(
        session=session, volume_id=volume.id, since=volume.handoff_started_at, now=datetime.now(UTC)))
    return released is not None
