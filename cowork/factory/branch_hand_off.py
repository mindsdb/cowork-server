"""Give a branch's cloud volume to an agent: stop the pod that has it, start the agent's pod with it, and record each
step (``branch_volumes``).

These run on the event loop, for the caller bound now (``cowork.factory.caller``). Each write is a short transaction on
one of the Factory's limited threads, and nothing is held while a job runs. A move that fails or is canceled frees the
volume again, in a task of its own. A server that dies on the way leaves the volume in a phase, which keeps every other
agent off it, and ``branch_volume_tasks`` calls ``free_stale`` on it.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from sqlmodel import Session

from cowork.factory.branch_volumes import (
    Phase, StaleHandOff, begin_hand_off, begin_stop, claim_stale, give_up, has_another, mount_of, moves_elsewhere,
    pod_ids, record_start, release, take_over, volume_for_branch,
)
from cowork.factory.branch_worktrees import Holder, WorktreeHeld, _held, agents_as_holder, stop_idle_holder
from cowork.factory.cloud import run_factory_write
from cowork.factory.models import FactoryBranchVolume, FactorySessionRow
from cowork.factory.notifier import notifier_for
from cowork.factory.session_state import AgentHarness
from cowork.factory.write_path import write_transaction
from cowork.turnqueue.agent_pod_contract import AgentPodIds, AgentPodParams, AgentPodStarted, PodJobReason
from cowork.turnqueue.agent_pods import WAIT_SECONDS, PodJobRefused, start_agent_pod, stop_agent_pod

logger = logging.getLogger(__name__)

#: The states between turns, in which an agent can lose its volume. An ended agent stays on the row until then.
TRANSFERABLE = frozenset({"idle", "stopped", "interrupted", "failed", "done"})
#: The states in which an agent's pod may start, since a start can replace the pod it has. A new agent reads Starting.
_STARTABLE = TRANSFERABLE | {"starting"}
#: How long the writes beside a job, and the difference between two servers' clocks, can add to a phase.
_MARGIN_SECONDS = 60.0
#: How long a server that is alive can be in each phase. A cleanup claims the row again first, which starts it anew.
STALE_AFTER: dict[Phase, timedelta] = {
    "stopping": timedelta(seconds=WAIT_SECONDS["stop"] + _MARGIN_SECONDS),
    "starting": timedelta(seconds=WAIT_SECONDS["start"] + _MARGIN_SECONDS),
}

#: The cleanups under way. The event loop itself keeps only a weak reference to a task.
_cleanups: set[asyncio.Task[None]] = set()


class AntonHasNoVolume(ValueError):
    """An Anton agent works in a folder of its own and mounts no branch volume. So it can neither take a branch's
    uncommitted files over from another agent nor pass its own on."""

    def __init__(self) -> None:
        super().__init__(
            "An Anton agent can't take over a branch's uncommitted files, or hand its own to another agent. "
            "Commit and push the work first, or use a Claude Code or Codex agent.")


class _HasItAlready(Exception):
    """The agent a hand-off names has the volume."""


async def start_on_branch(
    *, db_uri: str, work_item_id: str, branch: str, agent: AgentPodIds, harness: AgentHarness, params: AgentPodParams,
    pod_gone: bool = False, replace_lost: bool = False,
) -> AgentPodStarted:
    """Start ``agent``'s pod with its branch's volume, which this records at the first start. The agent is new on the
    branch, or it has the volume and its pod went.

    An agent in a turn is refused, since the start can replace its pod, and a failed start stops it. Pass ``pod_gone``
    when its pod is known to be gone: an agent whose pod died mid-turn also reads as working.

    ``replace_lost`` gives the branch a new, empty volume when the controller finds the old one's disk gone
    (``volume_missing``). Pass it only once the person agreed to that, since it ends the hope of the old files.

    Raises ``WorktreeHeld`` when another agent has the volume (``hand_off``), when this one is in a turn, and with
    ``hand_off_under_way`` while the volume or the agent is on its way elsewhere; ``AntonHasNoVolume``; what
    ``volume_for_branch``, ``begin_hand_off`` and ``take_over`` raise; and ``PodJobError`` when a job failed. After a
    failed start nobody has the volume, and the start can be sent again."""
    claimed = ""

    def claim(session: Session) -> FactoryBranchVolume:
        nonlocal claimed
        volume = _claim(session=session, work_item_id=work_item_id, branch=branch, holder_id=None, agent=agent,
                        harness=harness, pod_gone=pod_gone)
        claimed = volume.id
        return volume

    try:
        return await _move(db_uri=db_uri, claim=claim, agent=agent, params=params)
    except PodJobRefused as refused:
        if not replace_lost or refused.reason != PodJobReason.VOLUME_MISSING:
            raise
    # Only the volume that was refused goes. Another request may have given the branch a new one since, with files on it.
    await write(db_uri=db_uri, change=lambda session: give_up(session=session, volume_id=claimed, now=datetime.now(UTC)))
    return await _move(db_uri=db_uri, claim=claim, agent=agent, params=params)


async def hand_off(
    *, db_uri: str, work_item_id: str, branch: str, from_agent_id: str, agent: AgentPodIds, harness: AgentHarness,
    params: AgentPodParams,
) -> AgentPodStarted | None:
    """Stop the pod of ``from_agent_id``, which has the branch's volume and is between turns, and start ``agent``'s
    pod with the same volume. None when ``agent`` has the volume already, as when the same hand-off is sent twice:
    nothing is sent then, since its pod may be in a turn.

    Raises as ``start_on_branch`` does, also when ``from_agent_id`` is busy or isn't the holder. After a failed start
    nobody is, so the retry is ``start_on_branch``."""
    def claim(session: Session) -> FactoryBranchVolume:
        return _claim(session=session, work_item_id=work_item_id, branch=branch, holder_id=from_agent_id, agent=agent,
                      harness=harness)

    try:
        return await _move(db_uri=db_uri, claim=claim, agent=agent, params=params)
    except _HasItAlready:
        return None


async def stop_holder(*, db_uri: str, volume_id: str, holder: AgentPodIds) -> bool:
    """Stop ``holder``'s pod and leave nobody with the volume, which stays. False when ``holder`` doesn't have it, or a
    hand-off is under way. Raises ``PodJobError`` when the stop failed; the pass then tries it again."""
    return await free(db_uri=db_uri, claim=lambda session: begin_stop(
        session=session, volume_id=volume_id, holder=holder, now=datetime.now(UTC)))


async def free_stale(*, db_uri: str, stale: StaleHandOff) -> bool:
    """Finish a hand-off or a stop that failed or whose server died: stop the recorded holder's pod and leave nobody
    with the volume. The row doesn't hold what the incoming agent's start needs, so the person starts that agent again.
    False when another server took it first, whose pod this leaves alone."""
    return await free(db_uri=db_uri, claim=lambda session: claim_stale(
        session=session, volume_id=stale.volume_id, since=stale.since, now=datetime.now(UTC)))


async def free(*, db_uri: str, claim: Callable[[Session], FactoryBranchVolume | None]) -> bool:
    """Stop the holder's pod of the volume that ``claim`` takes for this server, and release the volume."""
    def take(session: Session) -> FactoryBranchVolume | None:
        volume = claim(session)
        if volume is not None:
            _record_stop(session=session, volume=volume)
        return volume

    claimed = await write(db_uri=db_uri, change=take)
    if claimed is None:
        return False
    notifier_for(db_uri=db_uri).publish()
    holder = pod_ids(volume=claimed, slot="holder")
    if holder is not None:
        await _stop_pod(ids=holder, volume=claimed)
    released = await write(db_uri=db_uri, change=lambda session: release(
        session=session, volume_id=claimed.id, since=claimed.handoff_started_at, now=datetime.now(UTC)))
    return released is not None


async def write[T](*, db_uri: str, change: Callable[[Session], T]) -> T:
    """Run ``change`` in one write transaction on one of the Factory's write threads (``run_factory_write``)."""
    def run() -> T:
        with write_transaction(db_uri=db_uri) as session:
            return change(session)

    return await run_factory_write(run)


def _record_stop(*, session: Session, volume: FactoryBranchVolume) -> None:
    """Record the Stop of an idle holder whose pod stops now, so it takes no more work. One that another volume's row
    names may have its pod there."""
    holder = pod_ids(volume=volume, slot="holder")
    if holder is None or has_another(session=session, volume_id=volume.id, agent=holder):
        return
    # An agent can read Idle in a turn whose records were deleted. That refuses the record, and its pod stops all the same.
    with contextlib.suppress(WorktreeHeld), session.begin_nested():
        stop_idle_holder(session=session, holder=Holder(holder_session_id=holder.agent_id))


async def _stop_pod(*, ids: AgentPodIds, volume: FactoryBranchVolume) -> None:
    """Stop the pod that the row of ``volume`` names, if it still mounts that volume. The agent may work on another
    branch since, in the one pod it has."""
    stopped = await stop_agent_pod(ids=ids, volume_name=volume.name)
    if not stopped.pod_deleted:
        logger.info("A branch volume's recorded pod was gone already, or works on another branch",
                    extra={"event": "branch_volume_pod_gone", "session_id": ids.agent_id})


async def _move(
    *, db_uri: str, claim: Callable[[Session], FactoryBranchVolume], agent: AgentPodIds, params: AgentPodParams,
) -> AgentPodStarted:
    """Take the volume with ``claim``, stop its last holder's pod, start ``agent``'s with it and record that."""
    steps: list[StaleHandOff] = []

    async def step(change: Callable[[Session], FactoryBranchVolume | None]) -> FactoryBranchVolume:
        def run(session: Session) -> FactoryBranchVolume | None:
            changed = change(session)
            # Kept before the commit. A cancel waits for the write and loses its answer, and a connection lost at the
            # commit doesn't say whether the row changed.
            if changed is not None and changed.handoff_started_at is not None:
                steps.append(StaleHandOff(volume_id=changed.id, since=changed.handoff_started_at))
            return changed

        changed = await write(db_uri=db_uri, change=run)
        if changed is None:
            # Another server took this move for dead, and frees the volume itself.
            raise WorktreeHeld("holder_changed")
        return changed

    try:
        begun = await step(claim)
        holder = pod_ids(volume=begun, slot="holder")
        # The agent's own start replaces its pod or reuses it.
        if holder is not None and holder != agent:
            notifier_for(db_uri=db_uri).publish()
            await _stop_pod(ids=holder, volume=begun)
        taken = await step(lambda session: take_over(
            session=session, volume_id=begun.id, incoming=agent, since=begun.handoff_started_at, now=datetime.now(UTC)))
        started = await start_agent_pod(
            ids=agent, params=params.model_copy(update={"branch_volume": mount_of(volume=taken)}))
        zone = started.branch_volume.zone if started.branch_volume else None
        await step(lambda session: record_start(
            session=session, volume_id=taken.id, holder=agent, zone=zone, since=taken.handoff_started_at, now=datetime.now(UTC)))
        return started
    except asyncio.CancelledError:
        # Whoever canceled this wants it to end now, so nothing waits for the cleanup.
        _clean_up(db_uri=db_uri, steps=steps)
        raise
    except Exception:
        await asyncio.shield(_clean_up(db_uri=db_uri, steps=steps))
        raise


def _clean_up(*, db_uri: str, steps: list[StaleHandOff]) -> asyncio.Task[None]:
    """Free the volume of a move that failed after ``steps``. The agent's pod may exist all the same, and no other agent
    may start before it is stopped."""
    task = asyncio.create_task(_free_failed(db_uri=db_uri, steps=steps))
    _cleanups.add(task)
    task.add_done_callback(_cleanups.discard)
    return task


async def _free_failed(*, db_uri: str, steps: list[StaleHandOff]) -> None:
    # The row still stands at one of the steps, usually the last, unless another server freed it.
    for stale in reversed(steps):
        try:
            if await free_stale(db_uri=db_uri, stale=stale):
                return
        except Exception as error:
            logger.warning("A failed hand-off's volume couldn't be freed; a later pass over the volumes tries again", extra={
                "event": "branch_volume_stop_failed", "conversation_id": stale.volume_id, "reason": type(error).__name__})
            return


def _claim(
    *, session: Session, work_item_id: str, branch: str, holder_id: str | None, agent: AgentPodIds, harness: AgentHarness,
    pod_gone: bool = False,
) -> FactoryBranchVolume:
    """Promise the branch's volume to ``agent``, if ``holder_id`` or nobody else has it and may lose it now."""
    if harness == "anton" or (holder_id is not None and _is_anton(session=session, agent_id=holder_id)):
        raise AntonHasNoVolume
    volume = volume_for_branch(
        session=session, owner_user_id=agent.user_id, work_item_id=work_item_id, branch=branch, now=datetime.now(UTC))
    holder, incoming = pod_ids(volume=volume, slot="holder"), pod_ids(volume=volume, slot="incoming")
    if volume.handoff_phase is not None:
        raise _under_way(session=session, mover=incoming or holder)
    if moves_elsewhere(session=session, volume_id=volume.id, agent=agent):
        raise _under_way(session=session, mover=agent)
    if holder == agent and holder_id is not None:
        raise _HasItAlready
    known = session.get(FactorySessionRow, agent.agent_id) is not None
    taker = agents_as_holder(session=session, db_uri=None, ids=[agent.agent_id] if known else [], transferable=_STARTABLE)
    if taker.holder_busy and not pod_gone:
        raise WorktreeHeld("worktree_held", taker)
    if holder != agent:
        other = agents_as_holder(session=session, db_uri=None, ids=[holder.agent_id] if holder else [], transferable=TRANSFERABLE)
        if other.holder_busy or other.holder_session_id != holder_id:
            raise _held(other, "holder_changed")
        stop_idle_holder(session=session, holder=other)
    begun = begin_hand_off(session=session, volume_id=volume.id, holder=holder, incoming=agent, now=datetime.now(UTC))
    if begun is None:
        raise WorktreeHeld("holder_changed")
    return begun


def _under_way(*, session: Session, mover: AgentPodIds | None) -> WorktreeHeld:
    """The refusal while a hand-off or a stop runs, which names the agent it is for."""
    named = agents_as_holder(session=session, db_uri=None, ids=[mover.agent_id] if mover else [])
    return WorktreeHeld("hand_off_under_way", named.model_copy(update={"holder_busy": True}))


def _is_anton(*, session: Session, agent_id: str) -> bool:
    row = session.get(FactorySessionRow, agent_id)
    return row is not None and row.projection["harness"] == "anton"
