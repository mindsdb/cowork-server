"""Moving a branch's cloud volume between agents, and the tasks that keep the volumes right with no person there.

The rows and their writes are real, on a real PostgreSQL. ``Pods`` stands in for the controller: it keeps which pod
mounts which volume, and refuses what the cluster refuses. A server that dies is an exception no code here catches,
raised after any one of a hand-off's jobs or writes.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta

import pytest
from sqlmodel import Session, select

from cowork.db import session as db_session
from cowork.db.scoped import SYSTEM_SCOPE, ScopedSession, TenantScope
from cowork.factory import branch_hand_off as moves
from cowork.factory import branch_volume_tasks as tasks
from cowork.factory import branch_volumes as volumes
from cowork.factory.branch_worktrees import WorktreeHeld
from cowork.factory.caller import working_as
from cowork.factory.lifecycle_contracts import Confirmation
from cowork.factory.models import (
    FactoryBranchVolume, FactoryEventRow, FactorySessionRow, FactoryWorkItemMember, FactoryWorkItemRow,
)
from cowork.factory.session_state import SessionProjection
from cowork.factory.work_item_lifecycle import transition, undo_group
from cowork.factory.work_items import WorkItemClosed, WorkItemNotFound, create_work_item, patch_work_item
from cowork.factory.work_item_contracts import WorkItemCreate, WorkItemPatch
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.services import artifact_heal_sweep
from cowork.turnqueue.agent_pod_contract import (
    AgentPodIds, AgentPodParams, AgentPodStarted, AgentPodStopped, BranchVolumeDeleted, BranchVolumeMounted,
)
from cowork.turnqueue.agent_pods import PodJobRefused, PodJobUnanswered
from tests._logging_assertions import assert_log_fields
from tests.factory import test_branch_volumes as records
from tests.factory import test_factory_cloud_organizations as organizations
from tests.factory.test_branch_volumes import BRANCH, BUILD, REVIEW, Branch
from tests.factory.test_factory_cloud_organizations import ACME, ANA, BEN, GLOBEX

factory_cloud = organizations.factory_cloud
branch = records.branch

DIGEST = "sha256:" + "a" * 64
PARAMS = AgentPodParams(pod_kind="cli", image_digest=DIGEST)
LONG_AGO = timedelta(days=8)


class ServerDied(BaseException):
    """The process is gone, so nothing after it runs."""


class Pods:
    """The controller and the cluster: the pods by their ids, and the volume each one mounts."""

    def __init__(self) -> None:
        self.pods: dict[AgentPodIds, str] = {}
        self.volumes: set[str] = set()
        self.jobs: list[tuple[str, str]] = []
        #: Runs once a job of the named kind did its work and before its answer arrives.
        self.after: dict[str, Callable[[], Awaitable[None]]] = {}
        #: The errors the next jobs of a kind answer, each raised before the job does anything.
        self.refuse: dict[str, list[Exception]] = {}

    async def _job(self, op: str, name: str) -> None:
        self.jobs.append((op, name))
        await asyncio.sleep(0)
        if self.refuse.get(op):
            raise self.refuse[op].pop(0)

    async def _done(self, op: str) -> None:
        if op in self.after:
            await self.after[op]()

    async def start(self, *, ids: AgentPodIds, params: AgentPodParams) -> AgentPodStarted:
        mount = params.branch_volume
        await self._job("start", ids.agent_id)
        if mount.name in [name for pod, name in self.pods.items() if pod != ids]:
            raise error(PodJobRefused, "start", "volume_held")
        if mount.name not in self.volumes and not mount.may_create:
            raise error(PodJobRefused, "start", "volume_missing")
        result = "found" if mount.name in self.volumes else "created"
        self.volumes.add(mount.name)
        self.pods[ids] = mount.name
        await self._done("start")
        return AgentPodStarted(result="created", pod_name="p", pod_kind=params.pod_kind, image_digest=params.image_digest,
                               branch_volume=BranchVolumeMounted(name=mount.name, result=result, zone="us-east-1a"))

    async def stop(self, *, ids: AgentPodIds, volume_name: str) -> AgentPodStopped:
        await self._job("stop", ids.agent_id)
        # An agent has one pod, and only one that mounts the named volume goes.
        deleted = self.pods.get(ids) == volume_name
        if deleted:
            del self.pods[ids]
        await self._done("stop")
        return AgentPodStopped(pod_deleted=deleted)

    async def delete(self, *, volume_id, organization_id, user_id, project_id, volume) -> BranchVolumeDeleted:
        await self._job("delete_volume", volume.name)
        if volume.name in self.pods.values():
            raise error(PodJobRefused, "delete_volume", "in_use")
        deleted = volume.name in self.volumes
        self.volumes.discard(volume.name)
        await self._done("delete_volume")
        return BranchVolumeDeleted(volume_deleted=deleted)


def error(kind, op: str, reason: str) -> Exception:
    return kind(op=op, correlation_id="c", reason=reason, detail="as the test asked")


@pytest.fixture
def pods(monkeypatch) -> Pods:
    pods = Pods()
    monkeypatch.setattr(moves, "start_agent_pod", pods.start)
    monkeypatch.setattr(moves, "stop_agent_pod", pods.stop)
    monkeypatch.setattr(tasks, "delete_branch_volume", pods.delete)
    return pods


def agent_state(branch: Branch, agent: str, state: str, *, harness: str = "claude_code", launch_seq: int = 1,
                ago: timedelta = timedelta()) -> None:
    """Record ``agent``, a member of the work item, in ``state``, which it entered ``ago``."""
    now = datetime.now(UTC) - ago
    projection = SessionProjection(
        session_id=agent, project_id=branch.project_id, work_item_id=branch.item_id, name=f"Agent {agent[-1]}",
        harness=harness, flow_agent="build", pick={"harness": harness, "mode": "manual"}, launch_seq=launch_seq, state=state,
        state_since=now, last_signal_at=now, watch_level="full", launched_at=now, line_code="stopping_now" if state == "stopping" else state,
    ).model_dump(mode="json")
    with branch.write() as session:
        row = session.get(FactorySessionRow, agent)
        if row is None:
            session.add(FactorySessionRow(
                session_id=agent, user_id=str(ANA), project_id=branch.project_id, projection=projection))
            session.add(FactoryWorkItemMember(work_item_id=branch.item_id, session_id=agent))
        else:
            row.projection = projection


def scope(branch: Branch):
    return working_as(TenantScope(org_mode=True, org_id=str(branch.organization), user_id=str(ANA)))


async def start(branch: Branch, agent: str = BUILD, *, name: str = BRANCH, harness: str = "claude_code",
                pod_gone: bool = False, replace_lost: bool = False, **pod):
    with scope(branch):
        return await moves.start_on_branch(
            db_uri=branch.cloud.db_uri, work_item_id=branch.item_id, branch=name, agent=branch.pod(agent, **pod),
            harness=harness, params=PARAMS, pod_gone=pod_gone, replace_lost=replace_lost)


async def hand_off(branch: Branch, *, giver: str = BUILD, taker: str = REVIEW, harness: str = "claude_code", **pod):
    with scope(branch):
        return await moves.hand_off(db_uri=branch.cloud.db_uri, work_item_id=branch.item_id, branch=BRANCH,
                                    from_agent_id=giver, agent=branch.pod(taker, **pod), harness=harness, params=PARAMS)


async def started(branch: Branch, *, state: str = "idle") -> FactoryBranchVolume:
    """The branch's volume once Build works on it, in ``state``."""
    await start(branch)
    agent_state(branch, BUILD, state)
    return row(branch)


def row(branch: Branch, *, generation: int = 1) -> FactoryBranchVolume:
    with scope(branch), read_transaction(db_uri=branch.cloud.db_uri) as session:
        return session.exec(select(FactoryBranchVolume).where(
            FactoryBranchVolume.work_item_id == branch.item_id, FactoryBranchVolume.branch == BRANCH,
            FactoryBranchVolume.generation == generation)).one()


def holder(branch: Branch) -> str | None:
    return row(branch).holder_agent_id


def age(branch: Branch, column: str, by: timedelta) -> None:
    branch.set("factory_branch_volumes", f"{column} = {column} - interval '{int(by.total_seconds())} seconds'")


def change_state(branch: Branch, action: str, **choice):
    with scope(branch):
        return transition(db_uri=branch.cloud.db_uri, owner=str(ANA), ids=[branch.item_id], action=action,
                          choice=Confirmation(**choice))


async def run_pass(*served: Branch) -> tasks.PassCounts:
    return await tasks.run_volume_pass(organizations=[str(one.organization) for one in served])


async def run_delete(*branches: Branch, served: bool = True) -> tasks.DeleteCounts:
    organizations = [str(one.organization) for one in branches]
    return await tasks.run_daily_delete(organizations=organizations, served=organizations if served else [])


# --- A start and a hand-off ----------------------------------------------------------


@pytest.mark.postgres_service
async def test_an_agent_starts_hands_its_volume_over_and_the_next_one_finds_it(branch, pods):
    first = await start(branch)
    agent_state(branch, BUILD, "idle")
    second = await hand_off(branch)

    volume = row(branch)
    assert (first.branch_volume.result, second.branch_volume.result) == ("created", "found")
    assert pods.jobs == [("start", BUILD), ("stop", BUILD), ("start", REVIEW)]
    assert pods.pods == {branch.pod(REVIEW): volume.name}
    assert (volume.holder_agent_id, volume.incoming_agent_id, volume.handoff_phase, volume.zone) == (
        REVIEW, None, None, "us-east-1a")
    # The agent that lost the branch takes no more work.
    with scope(branch), read_transaction(db_uri=branch.cloud.db_uri) as session:
        assert session.get(FactorySessionRow, BUILD).projection["state"] == "stopped"
        assert session.exec(select(FactoryEventRow.kind).where(FactoryEventRow.session_id == BUILD)).all()


@pytest.mark.postgres_service
async def test_an_agent_whose_pod_went_starts_again_with_its_volume(branch, pods):
    await started(branch)
    pods.pods.clear()

    again = await start(branch)

    assert again.branch_volume.result == "found"
    assert pods.jobs == [("start", BUILD), ("start", BUILD)]


@pytest.mark.postgres_service
async def test_an_agent_keeps_its_other_branch_until_its_pod_leaves_it(branch, pods):
    """A hand-off that ends before the incoming agent's start leaves its old pod running, on the volume it had."""
    other = "feat/other"
    await start(branch, REVIEW)
    await start(branch, BUILD, name=other)
    for agent in (BUILD, REVIEW):
        agent_state(branch, agent, "idle")
    pods.refuse["stop"] = [error(PodJobUnanswered, "stop", "no_reply")]
    with pytest.raises(PodJobUnanswered):
        await hand_off(branch, giver=REVIEW, taker=BUILD)
    assert holder(branch) is None

    # So the next agent on the other branch can still take it over from Build.
    agent_state(branch, REVIEW, "idle")
    assert [pod.agent_id for pod in pods.pods] == [BUILD]
    with scope(branch):
        await moves.hand_off(db_uri=branch.cloud.db_uri, work_item_id=branch.item_id, branch=other, from_agent_id=BUILD,
                             agent=branch.pod(REVIEW), harness="claude_code", params=PARAMS)
    assert [pod.agent_id for pod in pods.pods] == [REVIEW]

    # Once Review moves on, its last volume names nobody.
    await start(branch, REVIEW)
    held = branch.cloud.everything(f"SELECT holder_agent_id FROM factory_branch_volumes WHERE branch = '{other}'")
    assert [tuple(one) for one in held] == [(None,)]


@pytest.mark.postgres_service
async def test_no_write_waits_for_a_job(branch, pods):
    """Another organization writes while each of a hand-off's jobs runs."""
    await started(branch)
    wrote = []

    async def write_elsewhere():
        def write():
            with working_as(TenantScope(org_mode=True, org_id=str(GLOBEX))), write_transaction(db_uri=branch.cloud.db_uri):
                wrote.append(True)
        await asyncio.wait_for(asyncio.to_thread(write), 3)

    pods.after = {"stop": write_elsewhere, "start": write_elsewhere}
    await hand_off(branch)

    assert wrote == [True, True]


@pytest.mark.postgres_service
@pytest.mark.parametrize("state", ["working", "needs_you", "starting", "stopping"])
async def test_a_busy_agent_keeps_its_volume(branch, pods, state):
    before = await started(branch, state=state)
    jobs = list(pods.jobs)

    with pytest.raises(WorktreeHeld) as refused:
        await hand_off(branch)

    assert (refused.value.code, refused.value.holder.held_by, refused.value.holder.holder_busy) == ("worktree_held", "Agent 1", True)
    assert pods.jobs == jobs and row(branch) == before


@pytest.mark.postgres_service
@pytest.mark.parametrize("state", ["idle", "stopped", "interrupted", "failed", "done"])
async def test_an_agent_between_turns_or_ended_gives_its_volume_up(branch, pods, state):
    await started(branch, state=state)

    await hand_off(branch)

    assert holder(branch) == REVIEW


@pytest.mark.postgres_service
async def test_a_start_takes_no_other_agents_volume_and_a_hand_off_only_from_the_agent_it_names(branch, pods):
    before = await started(branch)
    jobs = list(pods.jobs)

    with pytest.raises(WorktreeHeld) as refused:
        await start(branch, REVIEW)
    assert (refused.value.code, refused.value.holder.holder_session_id) == ("worktree_held", BUILD)
    with pytest.raises(WorktreeHeld):
        await hand_off(branch, giver="1a000000-0000-4000-8000-000000000003")
    assert pods.jobs == jobs and row(branch) == before


@pytest.mark.postgres_service
async def test_an_anton_agent_neither_takes_nor_passes_on_a_volume(branch, pods):
    before = await started(branch)
    anton = "1a000000-0000-4000-8000-000000000009"
    agent_state(branch, anton, "idle", harness="anton")
    jobs = list(pods.jobs)

    for call in (hand_off(branch, harness="anton"), start(branch, REVIEW, harness="anton"), hand_off(branch, giver=anton)):
        with pytest.raises(moves.AntonHasNoVolume, match="uncommitted files"):
            await call
    assert pods.jobs == jobs and row(branch) == before


@pytest.mark.postgres_service
async def test_only_the_authors_agents_get_the_volume(branch, pods):
    before = await started(branch)
    jobs = list(pods.jobs)

    with pytest.raises(WorkItemNotFound):
        await hand_off(branch, user=BEN)
    with pytest.raises(volumes.VolumeNotForAgent):
        await hand_off(branch, organization=GLOBEX)
    assert pods.jobs == jobs and row(branch) == before


@pytest.mark.postgres_service
async def test_one_of_two_hand_offs_at_once_gets_the_volume(branch, pods):
    await started(branch)
    other = "1a000000-0000-4000-8000-000000000003"

    answers = await asyncio.gather(hand_off(branch), hand_off(branch, taker=other), return_exceptions=True)

    (won,) = [answer for answer in answers if isinstance(answer, AgentPodStarted)]
    (lost,) = [answer for answer in answers if answer is not won]
    assert isinstance(lost, WorktreeHeld) and lost.code == "hand_off_under_way" and lost.holder.holder_busy
    assert list(pods.pods) == [branch.pod(holder(branch))]


@pytest.mark.postgres_service
@pytest.mark.parametrize("failure", [
    error(PodJobRefused, "start", "timeout"), error(PodJobUnanswered, "start", "no_reply"),
], ids=["refused", "unanswered"])
async def test_a_failed_start_is_stopped_before_anyone_else_starts(branch, pods, failure):
    await started(branch)
    pods.refuse["start"] = [failure]

    with pytest.raises(type(failure)) as raised:
        await hand_off(branch)

    assert raised.value is failure
    assert pods.jobs[-2:] == [("start", REVIEW), ("stop", REVIEW)]
    assert (holder(branch), row(branch).handoff_phase) == (None, None)
    assert (await start(branch, REVIEW)).branch_volume.result == "found"


@pytest.mark.postgres_service
async def test_a_failed_start_whose_stop_fails_keeps_everyone_off_until_the_pass_stops_it(branch, pods, monkeypatch):
    await started(branch)
    pods.after["start"] = lambda: _raise(error(PodJobUnanswered, "start", "no_reply"))
    real_stop, answers = pods.stop, iter([None, error(PodJobUnanswered, "stop", "no_reply")])

    async def stop(**arguments):
        if (failure := next(answers, None)) is not None:
            raise failure
        return await real_stop(**arguments)

    monkeypatch.setattr(moves, "stop_agent_pod", stop)
    with pytest.raises(PodJobUnanswered) as raised:
        await hand_off(branch)
    assert raised.value.op == "start"
    pods.after.clear()

    with pytest.raises(WorktreeHeld) as refused:
        await start(branch, BUILD)
    assert (refused.value.code, refused.value.holder.holder_session_id) == ("hand_off_under_way", REVIEW)
    assert await run_pass(branch) == tasks.PassCounts()  # it could still be a slow server
    age(branch, "handoff_started_at", moves.STALE_AFTER["starting"])
    assert await run_pass(branch) == tasks.PassCounts(freed=1)
    assert pods.pods == {}
    await start(branch, BUILD)


async def _raise(failure: BaseException) -> None:
    raise failure


# --- A server that dies on the way -------------------------------------------------------


@pytest.mark.postgres_service
@pytest.mark.parametrize(("first", "step"), [
    # A first start stops no pod.
    *((True, step) for step in ("claimed", "taken", "started", "recorded")),
    *((False, step) for step in ("claimed", "stopped", "taken", "started", "recorded")),
])
async def test_a_hand_off_whose_server_died_is_freed_and_the_next_start_works(branch, pods, monkeypatch, first, step):
    if not first:
        await started(branch)
    writes = {"claimed": 1, "taken": 2, "recorded": 3}.get(step)
    real, count = moves.write, 0

    async def write(**arguments):
        nonlocal count
        answer, count = await real(**arguments), count + 1
        if count == writes:
            raise ServerDied
        return answer

    with monkeypatch.context() as patch:
        patch.setattr(moves, "write", write)
        if writes is None:
            pods.after = {{"stopped": "stop", "started": "start"}[step]: lambda: _raise(ServerDied())}
        with pytest.raises(ServerDied):
            await (start(branch, REVIEW) if first else hand_off(branch))
    pods.after.clear()

    if step == "recorded":
        assert (holder(branch), row(branch).handoff_phase) == (REVIEW, None)
        assert await run_pass(branch) == tasks.PassCounts()
        return
    with pytest.raises(WorktreeHeld):
        await start(branch, BUILD)
    assert await run_pass(branch) == tasks.PassCounts()
    age(branch, "handoff_started_at", moves.STALE_AFTER["starting"])
    # Two replicas at once: one frees it.
    counts = await asyncio.gather(run_pass(branch), run_pass(branch))
    assert sorted(one.freed for one in counts) == [0, 1]
    assert pods.pods == {} and (holder(branch), row(branch).incoming_agent_id) == (None, None)

    name = row(branch).name
    assert (await start(branch, REVIEW)).branch_volume.name == name
    assert pods.pods == {branch.pod(REVIEW): name}


@pytest.mark.postgres_service
async def test_a_slow_server_that_lost_its_start_says_so_and_changes_nothing(branch, pods):
    """The pass took the hand-off for dead while its start still ran."""
    async def meanwhile():
        pods.after.clear()
        age(branch, "handoff_started_at", moves.STALE_AFTER["starting"])
        assert await run_pass(branch) == tasks.PassCounts(freed=1)
        await start(branch, REVIEW)

    pods.after["start"] = meanwhile
    with pytest.raises(WorktreeHeld) as lost:
        await start(branch)

    assert lost.value.code == "holder_changed"
    assert pods.pods == {branch.pod(REVIEW): row(branch).name}
    assert holder(branch) == REVIEW


# --- A stop, and a close --------------------------------------------------------------------


@pytest.mark.postgres_service
async def test_a_stopped_holder_leaves_the_volume_for_the_next_agent(branch, pods):
    volume = await started(branch)
    with scope(branch):
        assert not await moves.stop_holder(db_uri=branch.cloud.db_uri, volume_id=volume.id, holder=branch.pod(REVIEW))
        assert await moves.stop_holder(db_uri=branch.cloud.db_uri, volume_id=volume.id, holder=branch.pod())

    assert (pods.pods, holder(branch), volume.name in pods.volumes) == ({}, None, True)
    await start(branch, REVIEW)


@pytest.mark.postgres_service
@pytest.mark.parametrize("action", ["done", "drop"])
async def test_a_close_dates_the_volume_and_stops_its_pod_after_the_undo(branch, pods, action):
    await started(branch)
    agent_state(branch, BUILD, "stopped")
    before = datetime.now(UTC)
    assert not change_state(branch, action).needs_confirm

    due = row(branch).delete_after
    assert before + volumes.KEEP_FOR <= due <= datetime.now(UTC) + volumes.KEEP_FOR
    assert await run_pass(branch) == tasks.PassCounts()
    assert list(pods.pods) == [branch.pod()]

    close_earlier(branch, timedelta(seconds=16))
    counts = await asyncio.gather(run_pass(branch), run_pass(branch))
    assert sorted(one.freed for one in counts) == [0, 1]
    assert (pods.pods, holder(branch), row(branch).delete_after) == ({}, None, due)
    assert pods.jobs.count(("stop", BUILD)) == 1


def close_earlier(branch: Branch, by: timedelta) -> None:
    with branch.write() as session:
        item = session.get(FactoryWorkItemRow, branch.item_id)
        closed = datetime.fromisoformat(item.lifecycle_receipt["closed_at"]) - by
        item.lifecycle_receipt = {**item.lifecycle_receipt, "closed_at": closed.isoformat()}


@pytest.mark.postgres_service
async def test_an_agent_the_person_kept_running_keeps_its_pod_until_it_stops(branch, pods):
    await started(branch, state="working")
    asked = change_state(branch, "done")
    assert asked.needs_confirm and [agent.session_id for agent in asked.running_agents] == [BUILD]
    assert not change_state(branch, "done", confirm=True, confirmation_token=asked.confirmation_token).needs_confirm
    close_earlier(branch, timedelta(hours=1))

    assert await run_pass(branch) == tasks.PassCounts()
    assert (list(pods.pods), holder(branch)) == ([branch.pod()], BUILD)

    agent_state(branch, BUILD, "stopped")
    assert await run_pass(branch) == tasks.PassCounts(freed=1)
    assert pods.pods == {}


@pytest.mark.postgres_service
async def test_an_agent_relaunched_since_a_close_that_offered_no_stop_keeps_its_pod(branch, pods):
    await started(branch, state="working")
    asked = change_state(branch, "done")
    change_state(branch, "done", confirm=True, confirmation_token=asked.confirmation_token)
    close_earlier(branch, timedelta(hours=1))
    with branch.write() as session:
        item = session.get(FactoryWorkItemRow, branch.item_id)
        assert item.lifecycle_receipt["launches"] == {BUILD: 1}
        item.lifecycle_receipt = {**item.lifecycle_receipt, "stop_capabilities": {}}
    agent_state(branch, BUILD, "working", launch_seq=2)

    assert await run_pass(branch) == tasks.PassCounts()
    assert list(pods.pods) == [branch.pod()]
    # The launch the close saw is due.
    agent_state(branch, BUILD, "working", launch_seq=1)
    assert await run_pass(branch) == tasks.PassCounts(freed=1)


@pytest.mark.postgres_service
@pytest.mark.parametrize("meanwhile", [("reopen",), ("reopen", "drop")], ids=["reopened", "and-closed-again"])
async def test_a_reopen_that_comes_before_the_stop_keeps_the_pod(branch, pods, monkeypatch, meanwhile):
    """A work item closed again since has its own Undo to wait for."""
    await started(branch, state="stopped")
    change_state(branch, "done")
    close_earlier(branch, timedelta(minutes=1))
    real = tasks.free

    async def reopen_first(**arguments):
        for action in meanwhile:
            change_state(branch, action)
        return await real(**arguments)

    monkeypatch.setattr(tasks, "free", reopen_first)
    assert await run_pass(branch) == tasks.PassCounts()
    assert list(pods.pods) == [branch.pod()]


@pytest.mark.postgres_service
async def test_an_undo_and_a_reopen_clear_the_date_and_the_next_close_starts_it_again(branch, pods):
    name = (await started(branch, state="stopped")).name
    closed = change_state(branch, "drop")
    with scope(branch):
        undo_group(db_uri=branch.cloud.db_uri, owner=str(ANA), undo_token=closed.undo_token)
    assert row(branch).delete_after is None

    change_state(branch, "done")
    age(branch, "delete_after", timedelta(days=6))
    change_state(branch, "reopen")
    assert row(branch).delete_after is None
    assert (await start(branch)).branch_volume.name == name

    change_state(branch, "done")
    assert row(branch).delete_after > datetime.now(UTC) + timedelta(days=6, hours=23)


@pytest.mark.postgres_service
async def test_a_change_that_keeps_the_state_moves_no_date(branch, pods):
    """A deferred cleanup's own commit, and an edit of a closed work item."""
    await started(branch, state="stopped")
    change_state(branch, "done")
    age(branch, "delete_after", timedelta(days=3))
    due = row(branch).delete_after

    branch.set("factory_work_items", "pending_close = 'cleanup'")
    asked = change_state(branch, "done")
    cleaned = change_state(branch, "done", confirm=True, confirmation_token=asked.confirmation_token)
    with scope(branch):
        patch_work_item(db_uri=branch.cloud.db_uri, owner_user_id=str(ANA), work_item_id=branch.item_id,
                        patch=WorkItemPatch(title="Fix the login again"))

    assert cleaned.kind == "cleanup"
    assert row(branch).delete_after == due


@pytest.mark.postgres_service
async def test_a_parts_branch_is_dated_when_the_part_ends_and_only_that_branch(branch, pods):
    volume = await started(branch, state="stopped")
    other = branch.volume(branch="feat/other")
    part = '{"label": "a", "behavior": "b", "repository_ids": [], "low_hours": 1, "high_hours": 2, "branch": "%s", "state": "%s"}'

    def set_part(state: str) -> int:
        branch.set("factory_work_items", f"parts = '[{part % (BRANCH, state)}]'")
        with branch.write() as session:
            return volumes.update_part_delete_date(
                session=session, work_item_id=branch.item_id, branch=BRANCH, now=datetime.now(UTC))

    assert (set_part("running"), row(branch).delete_after) == (0, None)
    assert set_part("merged") == 1
    assert row(branch).delete_after is not None
    assert (set_part("running"), row(branch).delete_after) == (0, None)
    set_part("dropped")
    age(branch, "delete_after", LONG_AGO)

    # The work item is open, so its other branch stays.
    assert await run_delete(branch) == tasks.DeleteCounts(deleted=1)
    states = dict(branch.cloud.everything("SELECT id, state FROM factory_branch_volumes"))
    assert states == {volume.id: "deleted", other.id: "kept"}


# --- The daily delete -----------------------------------------------------------------------


@pytest.mark.postgres_service
async def test_a_due_volume_goes_and_a_reopened_work_item_gets_a_new_one(branch, pods):
    old = await started(branch, state="stopped")
    change_state(branch, "done")
    assert await run_delete(branch) == tasks.DeleteCounts()  # not due yet
    age(branch, "delete_after", LONG_AGO)

    assert await run_delete(branch) == tasks.DeleteCounts(deleted=1)
    assert pods.jobs[-2:] == [("stop", BUILD), ("delete_volume", old.name)]
    assert (pods.volumes, row(branch).state) == (set(), "deleted")
    assert await run_delete(branch) == tasks.DeleteCounts()

    change_state(branch, "reopen")
    new = await start(branch)
    assert (new.branch_volume.result, new.branch_volume.name != old.name) == ("created", True)


@pytest.mark.postgres_service
async def test_an_agent_still_running_on_day_seven_is_stopped_with_its_volume(branch, pods):
    await started(branch, state="working")
    asked = change_state(branch, "done")
    change_state(branch, "done", confirm=True, confirmation_token=asked.confirmation_token)
    age(branch, "delete_after", LONG_AGO)

    assert await run_delete(branch) == tasks.DeleteCounts(deleted=1)
    assert (pods.pods, pods.volumes) == ({}, set())


@pytest.mark.postgres_service
async def test_an_open_work_items_volume_is_never_dated_or_deleted(branch, pods):
    before = await started(branch, state="working")

    assert await run_pass(branch) == tasks.PassCounts()
    assert await run_delete(branch) == tasks.DeleteCounts()
    assert row(branch) == before
    # Not even one with a date that some mistake left on it, which goes: the next close has to start its own days.
    branch.set("factory_branch_volumes", "delete_after = now() - interval '1 day'")
    assert await run_delete(branch) == tasks.DeleteCounts()
    assert (row(branch).state, list(pods.pods), pods.volumes) == ("kept", [branch.pod()], {before.name})
    assert row(branch).delete_after is None


@pytest.mark.postgres_service
@pytest.mark.parametrize(("dies_after", "state"), [
    ("stop-begun", "kept"), ("stopped", "kept"), ("released", "kept"), ("given-up", "deleting"), ("deleted", "deleting")])
async def test_a_delete_whose_server_died_ends_the_next_day(branch, pods, monkeypatch, dies_after, state):
    await started(branch, state="stopped")
    change_state(branch, "done")
    age(branch, "delete_after", LONG_AGO)
    real, count = moves.write, 0

    async def write(**arguments):
        nonlocal count
        answer, count = await real(**arguments), count + 1
        # The first write corrects the dates.
        if count == {"stop-begun": 2, "released": 3, "given-up": 4}.get(dies_after):
            raise ServerDied
        return answer

    with monkeypatch.context() as patch:
        patch.setattr(tasks, "write", write)
        patch.setattr(moves, "write", write)
        pods.after = {
            op: (lambda: _raise(ServerDied())) for op, step in (("stop", "stopped"), ("delete_volume", "deleted")) if step == dies_after}
        with pytest.raises(ServerDied):
            await run_delete(branch)
    pods.after.clear()
    assert row(branch).state == state

    # A stop that never ended keeps the volume from the delete until this same run finds it dead.
    branch.set("factory_branch_volumes", "handoff_started_at = handoff_started_at - interval '1 day'")
    assert await run_delete(branch) == tasks.DeleteCounts(deleted=1)
    assert (row(branch).state, pods.pods, pods.volumes) == ("deleted", {}, set())


@pytest.mark.postgres_service
@pytest.mark.parametrize("failure", [
    error(PodJobRefused, "delete_volume", "in_use"), error(PodJobUnanswered, "delete_volume", "no_reply"),
], ids=["in-use", "unanswered"])
async def test_a_failed_delete_is_counted_and_tried_the_next_day(branch, pods, owned_logger, failure):
    logged = owned_logger(tasks.logger.name, level=logging.WARNING)
    await started(branch, state="stopped")
    change_state(branch, "done")
    age(branch, "delete_after", LONG_AGO)
    pods.refuse["delete_volume"] = [failure]

    assert await run_delete(branch) == tasks.DeleteCounts(failed=1)
    assert_log_fields(logged.output(), log_level="WARNING", event="branch_volume_delete", count=0, dated_count=0, failed_count=1)
    assert row(branch).state == "deleting"
    assert await run_delete(branch) == tasks.DeleteCounts(deleted=1)


@pytest.mark.postgres_service
async def test_two_replicas_that_delete_at_once_delete_once(branch, pods):
    await started(branch, state="stopped")
    change_state(branch, "done")
    age(branch, "delete_after", LONG_AGO)

    counts = await asyncio.gather(run_delete(branch), run_delete(branch))

    assert (sorted(one.deleted for one in counts), [one.failed for one in counts]) == ([0, 1], [0, 0])
    assert (row(branch).state, pods.volumes) == ("deleted", set())


@pytest.mark.postgres_service
async def test_a_reopen_that_comes_first_keeps_the_volume(branch, pods, monkeypatch):
    """The daily delete read the volume as due, and the reopen committed before it gave the volume up."""
    before = await started(branch, state="stopped")
    change_state(branch, "done")
    age(branch, "delete_after", LONG_AGO)
    real = tasks._delete

    async def reopen_first(volume_id):
        change_state(branch, "reopen")
        return await real(volume_id)

    monkeypatch.setattr(tasks, "_delete", reopen_first)
    assert await run_delete(branch) == tasks.DeleteCounts()
    assert (row(branch).state, row(branch).delete_after, pods.volumes) == ("kept", None, {before.name})


@pytest.mark.postgres_service
async def test_a_reopen_saves_a_due_volume_whose_holder_could_not_be_stopped(branch, pods):
    """The first run's stop never answered. The person reopens the work item, and no later run takes its files."""
    volume = await started(branch, state="stopped")
    change_state(branch, "done")
    age(branch, "delete_after", LONG_AGO)
    pods.refuse["stop"] = [error(PodJobUnanswered, "stop", "no_reply")]
    assert await run_delete(branch) == tasks.DeleteCounts(failed=1)

    change_state(branch, "reopen")
    age(branch, "handoff_started_at", moves.STALE_AFTER["stopping"])
    assert await run_pass(branch) == tasks.PassCounts(freed=1)
    assert (await start(branch)).branch_volume.name == volume.name
    agent_state(branch, BUILD, "working")

    assert await run_delete(branch) == tasks.DeleteCounts()
    assert (row(branch).state, pods.pods, pods.volumes) == ("kept", {branch.pod(): volume.name}, {volume.name})


@pytest.mark.postgres_service
async def test_a_late_delete_never_reaches_the_reopened_work_items_volume_or_pod(branch, pods):
    """The delete itself never answered. The work item is open again, and the same agent works on the new volume when
    the next day's run goes on with the old one."""
    old = await started(branch, state="stopped")
    change_state(branch, "done")
    age(branch, "delete_after", LONG_AGO)
    pods.refuse["delete_volume"] = [error(PodJobUnanswered, "delete_volume", "no_reply")]
    assert await run_delete(branch) == tasks.DeleteCounts(failed=1)
    change_state(branch, "reopen")
    assert row(branch).state == "deleting"
    new = await start(branch)
    stops = pods.jobs.count(("stop", BUILD))

    assert await run_delete(branch) == tasks.DeleteCounts(deleted=1)

    assert pods.jobs.count(("stop", BUILD)) == stops
    assert (pods.pods, pods.volumes) == ({branch.pod(): new.branch_volume.name}, {new.branch_volume.name})
    assert (row(branch).state, row(branch, generation=2).state) == ("deleted", "kept")
    assert old.name != new.branch_volume.name


@pytest.mark.postgres_service
async def test_a_deleted_projects_volumes_get_a_date_and_go(branch, factory_cloud, pods):
    other = Branch(cloud=factory_cloud, organization=GLOBEX)
    kept = other.volume()
    await started(branch, state="stopped")

    path = f"/api/v1/projects/{branch.project_id}"
    assert branch.cloud.ask("DELETE", path, organization=ACME, person=ANA).status_code == 204

    due = row(branch).delete_after
    assert timedelta(days=6, hours=23) < due - datetime.now(UTC) <= volumes.KEEP_FOR
    with pytest.raises(WorkItemClosed):
        await start(branch)
    assert await run_delete(branch, other) == tasks.DeleteCounts()
    age(branch, "delete_after", LONG_AGO)
    assert await run_delete(branch, other) == tasks.DeleteCounts(deleted=1)
    assert (row(other).id, row(other).state, row(other).delete_after) == (kept.id, "kept", None)


@pytest.mark.postgres_service
@pytest.mark.parametrize("gone", ["projects", "factory_work_items"])
async def test_a_volume_whose_project_or_work_item_went_gets_its_days_first(branch, pods, gone):
    await started(branch, state="stopped")
    key = branch.project_id if gone == "projects" else branch.item_id
    if gone == "projects":
        branch.cloud.everything(f"DELETE FROM project_repositories WHERE project_id = '{key}'")
        branch.cloud.everything(f"DELETE FROM project_access WHERE project_id = '{key}'")
    branch.cloud.everything(f"DELETE FROM {gone} WHERE id = '{key}'")

    assert await run_delete(branch) == tasks.DeleteCounts(dated=1)
    assert row(branch).state == "kept"
    assert row(branch).delete_after > datetime.now(UTC) + timedelta(days=6, hours=23)
    assert await run_delete(branch) == tasks.DeleteCounts()  # dated once
    age(branch, "delete_after", LONG_AGO)
    assert await run_delete(branch) == tasks.DeleteCounts(deleted=1)


@pytest.mark.postgres_service
async def test_a_work_item_that_cant_be_read_leaves_the_others_dated(branch, pods, owned_logger):
    await started(branch, state="stopped")
    other = Branch(cloud=branch.cloud)
    other.volume()
    unread, dated = sorted((branch, other), key=lambda one: one.item_id)
    change_state(dated, "done")
    branch.cloud.everything("UPDATE factory_branch_volumes SET delete_after = NULL")
    unread.set("factory_work_items", "parts = '[{\"state\": \"no such state\"}]'")
    logged = owned_logger(tasks.logger.name, level=logging.WARNING)

    assert await run_delete(branch) == tasks.DeleteCounts(dated=1, failed=1)
    assert (row(unread).delete_after, row(dated).delete_after is None) == (None, False)
    assert_log_fields(logged.output(), event="branch_volume_failed", work_item_id=unread.item_id, reason="ValidationError")


# --- Organizations ---------------------------------------------------------------------------


@pytest.mark.postgres_service
async def test_a_run_for_one_organization_touches_no_other(branch, factory_cloud, pods):
    other = Branch(cloud=factory_cloud, organization=GLOBEX)
    for one in (branch, other):
        # The same agent id in both, as one person may work in two organizations.
        await started(one, state="stopped")
        change_state(one, "done")
        age(one, "delete_after", LONG_AGO)
        close_earlier(one, timedelta(minutes=1))
    theirs = row(other)

    assert await run_pass(branch) == tasks.PassCounts(freed=1)
    assert await run_delete(branch) == tasks.DeleteCounts(deleted=1)

    assert row(other) == theirs
    assert pods.pods == {other.pod(): theirs.name}
    # One organization that can't be read doesn't stop the next.
    listed = ["not-an-organization", str(GLOBEX)]
    counts = await tasks.run_daily_delete(organizations=listed, served=listed)
    assert (counts.deleted, counts.failed) == (1, 3)


@pytest.mark.postgres_service
async def test_the_daily_delete_is_claimed_once_and_covers_every_organization_with_a_project(branch, factory_cloud, monkeypatch):
    Branch(cloud=factory_cloud, organization=GLOBEX)
    monkeypatch.setattr(tasks, "_served_organizations", lambda: [str(ACME)])
    runs: list[tuple[list[str], list[str]]] = []

    async def run(*, organizations, served):
        runs.append((list(organizations), list(served)))

    monkeypatch.setattr(tasks, "run_daily_delete", run)
    await tasks._claim_and_delete()
    await tasks._claim_and_delete()

    assert runs == [([str(ACME), str(GLOBEX)], [str(ACME)])]
    with Session(db_session.get_engine(branch.cloud.db_uri)) as raw:
        session = ScopedSession(raw, SYSTEM_SCOPE)
        # The heal sweep's claim is its own.
        assert artifact_heal_sweep.claim_sweep(session, now=datetime.now(UTC))
        day_later = datetime.now(UTC) + tasks.DELETE_INTERVAL
        assert artifact_heal_sweep.claim_sweep(
            session, now=day_later, key=tasks.CLAIM_KEY, lock_key=tasks._LOCK_KEY, interval=tasks.DELETE_INTERVAL)


@pytest.mark.postgres_service
async def test_each_poll_starts_the_tasks_and_a_shutdown_cancels_them(branch, monkeypatch):
    monkeypatch.setattr(tasks, "_tasks", {})
    began: list[str] = []

    def held(name: str):
        async def run():
            began.append(name)
            await asyncio.Event().wait()
        return run

    monkeypatch.setattr(tasks, "_pass_once", held("pass"))
    monkeypatch.setattr(tasks, "_claim_and_delete", held("delete"))
    tasks.start_volume_tasks()
    await asyncio.sleep(0)
    tasks.start_volume_tasks()
    await asyncio.sleep(0)
    assert sorted(began) == ["delete", "pass"]

    running = tasks.cancel_volume_tasks()
    await asyncio.gather(*running, return_exceptions=True)
    assert len(running) == 2 and all(task.cancelled() for task in running)
    assert tasks.cancel_volume_tasks() == []


@pytest.mark.postgres_service
async def test_the_tasks_stay_out_of_a_database_with_no_fence(branch, monkeypatch):
    logged: list[bool] = []

    async def no_fence(*, log: bool = True) -> bool:
        logged.append(log)
        return False

    monkeypatch.setattr(tasks, "fence_is_active", no_fence)
    for name in ("run_volume_pass", "run_daily_delete"):
        monkeypatch.setattr(tasks, name, lambda **_: pytest.fail("a task ran"))
    # A deployment that serves the Factory to nobody logs nothing about the fence.
    monkeypatch.setattr(tasks, "_served_organizations", list)
    await tasks._pass_once()
    await tasks._claim_and_delete()
    assert logged == [False]
    monkeypatch.setattr(tasks, "_served_organizations", lambda: [str(ACME)])
    await tasks._pass_once()
    assert logged == [False, True]


# --- The desktop -------------------------------------------------------------------------------


@pytest.mark.sqlite_only
async def test_a_desktop_starts_no_task_and_a_close_and_a_reopen_touch_no_volume(
    factory_home, factory_work_item_project, monkeypatch,
):
    monkeypatch.setattr(tasks, "_tasks", {})
    tasks.start_volume_tasks()
    assert tasks._tasks == {}

    item = create_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", project_id=factory_work_item_project,
                            item=WorkItemCreate(title="Draft a plan"))
    for action in ("drop", "reopen"):
        assert transition(db_uri=factory_home.db_uri, owner="owner", ids=[item.id], action=action,
                          choice=Confirmation()).results
    with read_transaction(db_uri=factory_home.db_uri) as session:
        assert session.exec(select(FactoryBranchVolume)).all() == []
