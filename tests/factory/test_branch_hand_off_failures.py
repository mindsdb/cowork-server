"""What a move of a branch's volume leaves behind when it fails, overlaps another one, or when nobody needs the branch.

The fake controller and its helpers come from ``test_branch_hand_off``, on the same real PostgreSQL.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from datetime import UTC, datetime, timedelta

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy.exc import OperationalError

from cowork.common.settings.app_settings import get_app_settings
from cowork.db.units import DatabaseBusy
from cowork.factory import branch_hand_off as moves
from cowork.factory import branch_volume_tasks as tasks
from cowork.factory.branch_worktrees import WorktreeHeld
from cowork.factory.cloud import request_limiters
from cowork.factory.models import FactorySessionRow
from cowork.factory.notifier import notifier_for
from cowork.factory.work_items import WorkItemClosed
from cowork.factory.write_path import read_transaction
from cowork.turnqueue.agent_pods import PodJobRefused, PodJobUnanswered
from tests._logging_assertions import assert_log_fields
from tests.factory import test_branch_hand_off as moving
from tests.factory import test_branch_volumes as records
from tests.factory.test_branch_hand_off import (
    LONG_AGO, age, agent_state, change_state, close_earlier, error, hand_off, holder, row, run_delete, run_pass, scope,
    start, started,
)
from tests.factory.test_branch_volumes import BRANCH, BUILD, REVIEW, Branch
from tests.factory.test_factory_cloud_organizations import ACME, ANA

factory_cloud = records.factory_cloud
branch = records.branch
pods = moving.pods
pytestmark = pytest.mark.postgres_service

OTHER = "feat/other"


def state_of(branch: Branch, agent: str) -> str:
    with scope(branch), read_transaction(db_uri=branch.cloud.db_uri) as session:
        return session.get(FactorySessionRow, agent).projection["state"]


def holder_of(branch: Branch, name: str) -> str | None:
    ((agent,),) = branch.cloud.everything(f"SELECT holder_agent_id FROM factory_branch_volumes WHERE branch = '{name}'")
    return agent


async def cleaned_up() -> None:
    await asyncio.gather(*moves._cleanups)


# --- One agent and two branches ------------------------------------------------------------


async def test_the_pass_leaves_the_pod_an_agent_got_on_another_branch(branch, pods):
    """The hand-off of the first branch couldn't stop Build, and Build works on the second one since."""
    await started(branch)
    pods.refuse["stop"] = [error(PodJobUnanswered, "stop", "no_reply")] * 2
    with pytest.raises(PodJobUnanswered):
        await hand_off(branch)
    await start(branch, BUILD, name=OTHER)
    agent_state(branch, BUILD, "working")
    works = dict(pods.pods)

    age(branch, "handoff_started_at", moves.STALE_AFTER["stopping"])
    assert await run_pass(branch) == tasks.PassCounts(freed=1)

    assert pods.pods == works
    assert (holder(branch), holder_of(branch, OTHER)) == (None, BUILD)


async def test_an_agent_starts_on_one_branch_at_a_time(branch, pods):
    refused = []

    async def start_elsewhere():
        with pytest.raises(WorktreeHeld) as held:
            await start(branch, REVIEW, name=OTHER)
        refused.append((held.value.code, held.value.holder.holder_session_id))

    pods.after["start"] = start_elsewhere
    await start(branch, REVIEW)

    assert refused == [("hand_off_under_way", REVIEW)]
    assert pods.pods == {branch.pod(REVIEW): row(branch).name}


async def test_a_start_that_fails_early_leaves_the_agents_other_branch_its_holder(branch, pods):
    """The old pod still runs on the other branch, so that branch's row has to go on naming it."""
    await started(branch)
    before = dict(pods.pods)
    pods.refuse["start"] = [error(PodJobRefused, "start", "timeout")]
    with pytest.raises(PodJobRefused):
        await start(branch, BUILD, name=OTHER)

    assert pods.pods == before
    assert (holder(branch), holder_of(branch, OTHER)) == (BUILD, None)
    await hand_off(branch)
    assert pods.pods == {branch.pod(REVIEW): row(branch).name}


# --- An agent in a turn ------------------------------------------------------------------------


async def test_a_hand_off_sent_twice_sends_nothing_the_second_time(branch, pods):
    await started(branch)
    await hand_off(branch)
    agent_state(branch, REVIEW, "working")
    before, jobs = row(branch), list(pods.jobs)

    assert await hand_off(branch) is None

    assert (pods.jobs, row(branch)) == (jobs, before)


@pytest.mark.parametrize("state", ["working", "needs_you", "stopping"])
async def test_an_agent_in_a_turn_is_started_only_when_its_pod_is_gone(branch, pods, state):
    before = await started(branch, state=state)
    jobs = list(pods.jobs)
    for name in (BRANCH, OTHER):
        with pytest.raises(WorktreeHeld) as refused:
            await start(branch, BUILD, name=name)
        assert (refused.value.code, refused.value.holder.held_by) == ("worktree_held", "Agent 1")
    assert (pods.jobs, row(branch)) == (jobs, before)

    pods.pods.clear()
    assert (await start(branch, BUILD, pod_gone=True)).branch_volume.result == "found"


async def test_an_agent_in_a_turn_elsewhere_takes_no_branch_over(branch, pods):
    await started(branch)
    await start(branch, REVIEW, name=OTHER)
    agent_state(branch, REVIEW, "working")
    before = dict(pods.pods)

    with pytest.raises(WorktreeHeld):
        await hand_off(branch)

    assert (pods.pods, holder(branch), state_of(branch, BUILD)) == (before, BUILD, "idle")


@pytest.mark.parametrize("state", ["starting", "stopped", "done"])
async def test_an_agent_that_is_new_or_between_turns_may_start_again(branch, pods, state):
    await started(branch, state=state)
    assert (await start(branch, BUILD)).branch_volume.result == "found"


# --- A move that fails on the way ---------------------------------------------------------------


@pytest.mark.parametrize(("op", "failure"), [
    ("stop", error(PodJobUnanswered, "stop", "no_reply")), ("start", RedisConnectionError("gone")), ("start", RuntimeError("a bug")),
], ids=["stop", "redis", "bug"])
async def test_any_failure_frees_the_volume_at_once(branch, pods, op, failure):
    await started(branch)
    pods.refuse[op] = [failure]

    with pytest.raises(type(failure)) as raised:
        await hand_off(branch)

    assert raised.value is failure
    assert (pods.pods, holder(branch), row(branch).handoff_phase) == ({}, None, None)
    assert (await start(branch, REVIEW)).branch_volume.result == "found"


@pytest.mark.parametrize("write", [1, 2, 3], ids=["claim", "take-over", "record"])
async def test_a_write_whose_answer_a_cancel_loses_is_cleaned_up_too(branch, pods, monkeypatch, write):
    """The database commits the write all the same, so the row says more than the canceled hand-off knows."""
    await started(branch)
    real, count = moves.write, 0

    async def lose_one(**arguments):
        nonlocal count
        answer, count = await real(**arguments), count + 1
        if count == write:
            raise asyncio.CancelledError
        return answer

    monkeypatch.setattr(moves, "write", lose_one)
    with pytest.raises(asyncio.CancelledError):
        await hand_off(branch)
    await cleaned_up()

    # Once the start is recorded there is nothing left to undo.
    left = ({branch.pod(REVIEW): row(branch).name}, REVIEW) if write == 3 else ({}, None)
    assert (pods.pods, holder(branch)) == left
    assert row(branch).handoff_phase is None


async def test_a_canceled_hand_off_ends_at_once_and_its_cleanup_goes_on(branch, pods):
    await started(branch)
    began, never = asyncio.Event(), asyncio.Event()

    async def hang():
        began.set()
        await never.wait()

    pods.after["start"] = hang
    moving_on = asyncio.create_task(hand_off(branch))
    await asyncio.wait_for(began.wait(), 10)
    moving_on.cancel()
    with pytest.raises(asyncio.CancelledError):
        await moving_on
    await asyncio.wait_for(cleaned_up(), 10)

    assert (pods.pods, holder(branch), row(branch).handoff_phase) == ({}, None, None)


@pytest.mark.parametrize("nth", [1, 2, 3], ids=["claim", "take-over", "record"])
async def test_a_connection_lost_at_a_commit_leaves_the_volume_free(branch, pods, monkeypatch, nth):
    """As in a restart of the database. The write is rolled back, so the row still stands at the step before it."""
    await started(branch)
    real, writes = moves.write_transaction, []

    @contextlib.contextmanager
    def losing(*, db_uri):
        with real(db_uri=db_uri) as session:
            yield session
            writes.append(True)
            if len(writes) == nth:
                session.flush()
                backend = session.connection().exec_driver_sql("SELECT pg_backend_pid()").scalar()
                branch.cloud.everything(f"SELECT pg_terminate_backend({backend})")

    monkeypatch.setattr(moves, "write_transaction", losing)
    with pytest.raises(OperationalError):
        await hand_off(branch)

    # A lost claim changed nothing. After any later step nobody has the volume, and no pod is left on it.
    assert row(branch).handoff_phase is None
    assert (holder(branch), list(pods.pods)) == ((BUILD, [branch.pod()]) if nth == 1 else (None, []))


async def test_an_agent_whose_pod_goes_reads_stopped(branch, pods):
    """Nothing takes it for one that waits for a message, whichever way its pod went."""
    async def fail_its_start():
        pods.refuse["start"] = [error(PodJobUnanswered, "start", "no_reply")]
        with pytest.raises(PodJobUnanswered):
            await start(branch)

    async def stop_it():
        with scope(branch):
            assert await moves.stop_holder(db_uri=branch.cloud.db_uri, volume_id=row(branch).id, holder=branch.pod())

    async def lose_the_server():
        pods.after["start"] = lambda: moving._raise(moving.ServerDied())
        with pytest.raises(moving.ServerDied):
            await start(branch)
        pods.after.clear()
        age(branch, "handoff_started_at", moves.STALE_AFTER["starting"])
        assert await run_pass(branch) == tasks.PassCounts(freed=1)

    for lose in (fail_its_start, stop_it, lose_the_server):
        await started(branch)
        await lose()
        assert (pods.pods, holder(branch), state_of(branch, BUILD)) == ({}, None, "stopped"), lose.__name__


async def test_a_stop_on_one_branch_leaves_an_agent_idle_on_another(branch, pods):
    """The hand-off of the first branch couldn't stop Build, which works on the second one since."""
    await started(branch, state="stopped")
    pods.refuse["stop"] = [error(PodJobUnanswered, "stop", "no_reply")] * 2
    with pytest.raises(PodJobUnanswered):
        await hand_off(branch)
    await start(branch, BUILD, name=OTHER)
    agent_state(branch, BUILD, "idle")

    age(branch, "handoff_started_at", moves.STALE_AFTER["stopping"])
    assert await run_pass(branch) == tasks.PassCounts(freed=1)

    assert (holder_of(branch, OTHER), state_of(branch, BUILD)) == (BUILD, "idle")


async def test_a_failed_cleanup_is_logged_and_left_to_the_pass(branch, pods, owned_logger):
    logged = owned_logger(moves.logger.name, level=logging.WARNING)
    volume = await started(branch)
    pods.refuse["stop"] = [error(PodJobUnanswered, "stop", "no_reply")] * 2

    with pytest.raises(PodJobUnanswered):
        await hand_off(branch)

    assert_log_fields(logged.output(), event="branch_volume_stop_failed", conversation_id=volume.id, reason="PodJobUnanswered")
    assert row(branch).handoff_phase == "stopping"


async def test_a_server_that_stalled_never_stops_the_pod_the_agent_got_since(branch, pods):
    """The pass took its start for dead, and the same agent started again on the same volume."""
    async def meanwhile():
        pods.after.clear()
        age(branch, "handoff_started_at", moves.STALE_AFTER["starting"])
        await run_pass(branch)
        await start(branch, BUILD)
        agent_state(branch, BUILD, "working")
        raise error(PodJobUnanswered, "start", "no_reply")

    pods.after["start"] = meanwhile
    with pytest.raises(PodJobUnanswered):
        await start(branch, BUILD)

    assert (pods.pods, holder(branch)) == ({branch.pod(BUILD): row(branch).name}, BUILD)


async def test_a_close_while_the_old_pod_stops_ends_the_hand_off(branch, pods):
    await started(branch)

    async def close():
        pods.after.clear()
        change_state(branch, "done")

    pods.after["stop"] = close
    with pytest.raises(WorkItemClosed):
        await hand_off(branch)

    assert ("start", REVIEW) not in pods.jobs
    assert (pods.pods, holder(branch), row(branch).handoff_phase) == ({}, None, None)


async def test_a_write_that_finds_no_free_thread_says_the_database_is_busy(branch, pods, monkeypatch):
    """The server answers that with 503 and Retry-After. The waiting write holds no thread of another route."""
    await started(branch)
    monkeypatch.setattr(get_app_settings().database, "pool_timeout", 0.2)
    with scope(branch):
        places = request_limiters()["factory_writes"]
        takers = [object() for _ in range(int(places.total_tokens))]
        for taker in takers:
            places.acquire_on_behalf_of_nowait(taker)
        with pytest.raises(DatabaseBusy):
            await hand_off(branch)
        for taker in takers:
            places.release_on_behalf_of(taker)
    await hand_off(branch)


async def test_a_hand_off_wakes_the_open_windows(branch, pods):
    """They show the last holder as Stopped without waiting for their next poll."""
    await started(branch)
    seen = []

    async with notifier_for(db_uri=branch.cloud.db_uri).subscribe() as wake:
        async def look():
            seen.append((await wake.wait(timeout=5), state_of(branch, BUILD)))

        pods.after["stop"] = look
        await hand_off(branch)

    assert seen == [(True, "stopped")]


# --- A lost volume --------------------------------------------------------------------------------


async def test_a_lost_volume_is_replaced_only_when_the_person_agreed(branch, pods):
    old = await started(branch)
    pods.volumes.clear()
    pods.pods.clear()
    for _ in range(2):
        with pytest.raises(PodJobRefused) as refused:
            await start(branch)
        assert refused.value.reason == "volume_missing"
    assert row(branch).state == "kept"

    new = (await start(branch, replace_lost=True)).branch_volume

    assert (new.result, new.name != old.name) == ("created", True)
    assert (row(branch).state, row(branch, generation=2).state) == ("deleting", "kept")
    assert await run_delete(branch) == tasks.DeleteCounts(deleted=1)
    assert pods.volumes == {new.name}


async def test_an_agreement_to_replace_never_reaches_a_newer_volume(branch, pods, monkeypatch):
    """Two requests carry it. The first one stalls before it gives the lost volume up, and the second one goes through."""
    await started(branch)
    pods.volumes.clear()
    pods.pods.clear()
    move = moves._move

    async def stalling(**arguments):
        monkeypatch.setattr(moves, "_move", move)
        try:
            return await move(**arguments)
        except PodJobRefused:
            await start(branch, replace_lost=True)
            agent_state(branch, BUILD, "idle")
            with scope(branch):
                newer = row(branch, generation=2)
                assert await moves.stop_holder(db_uri=branch.cloud.db_uri, volume_id=newer.id, holder=branch.pod())
            raise

    monkeypatch.setattr(moves, "_move", stalling)
    found = (await start(branch, replace_lost=True)).branch_volume

    newer = row(branch, generation=2)
    assert (found.result, found.name, newer.state, row(branch).state) == ("found", newer.name, "kept", "deleting")


@pytest.mark.parametrize("reason", ["volume_unusable", "timeout"])
async def test_a_volume_that_may_still_hold_files_is_never_replaced(branch, pods, reason):
    await started(branch)
    pods.refuse["start"] = [error(PodJobRefused, "start", reason)]
    with pytest.raises(PodJobRefused):
        await start(branch, replace_lost=True)
    assert row(branch).state == "kept"


async def test_an_agreement_to_replace_leaves_a_volume_that_is_there(branch, pods):
    volume = await started(branch)
    assert (await start(branch, replace_lost=True)).branch_volume.name == volume.name


# --- Nobody needs the branch -----------------------------------------------------------------------


def set_parts(branch: Branch, *states: str) -> None:
    parts = [{"label": "a", "behavior": "b", "repository_ids": [], "low_hours": 1, "high_hours": 2, "branch": BRANCH, "state": state}
             for state in states]
    branch.set("factory_work_items", f"parts = '{json.dumps(parts)}'")


async def test_a_branch_ends_with_the_last_part_that_names_it(branch, pods):
    """A dropped part may be planned again on the same branch."""
    await started(branch)
    set_parts(branch, "dropped", "running")
    assert await run_delete(branch) == tasks.DeleteCounts()
    assert row(branch).delete_after is None
    await start(branch)

    set_parts(branch, "dropped", "merged")
    assert await run_delete(branch) == tasks.DeleteCounts(dated=1)
    with pytest.raises(WorkItemClosed):
        await start(branch)


async def test_the_pass_stops_an_ended_parts_agent_once_its_turn_is_over(branch, pods):
    await started(branch, state="working")
    set_parts(branch, "merged")
    await run_delete(branch)
    assert await run_pass(branch) == tasks.PassCounts()
    assert list(pods.pods) == [branch.pod()]

    agent_state(branch, BUILD, "idle")
    assert await run_pass(branch) == tasks.PassCounts(freed=1)
    assert (pods.pods, holder(branch), state_of(branch, BUILD)) == ({}, None, "stopped")


def delete_records_of_a_turn(branch: Branch) -> None:
    """Build's records went while it worked, so its row reads Idle and its turn may still run."""
    with branch.write() as session:
        agent = session.get(FactorySessionRow, BUILD)
        agent.projection = {**agent.projection, "state": "idle", "deleted_turn_index": 1}


async def test_an_agent_in_a_turn_without_records_keeps_its_pod_until_the_delete(branch, pods):
    await started(branch, state="working")
    set_parts(branch, "merged")
    await run_delete(branch)
    delete_records_of_a_turn(branch)
    assert await run_pass(branch) == tasks.PassCounts()
    assert list(pods.pods) == [branch.pod()]

    age(branch, "delete_after", LONG_AGO)
    assert await run_delete(branch) == tasks.DeleteCounts(deleted=1)
    assert (pods.pods, pods.volumes) == ({}, set())


async def test_a_deleted_projects_agent_in_a_turn_without_records_is_stopped(branch, pods):
    """Its Stop can't be recorded, which must not keep its pod."""
    await started(branch, state="working")
    delete_records_of_a_turn(branch)
    path = f"/api/v1/projects/{branch.project_id}"
    assert branch.cloud.ask("DELETE", path, organization=ACME, person=ANA).status_code == 204

    assert await run_pass(branch) == tasks.PassCounts(freed=1)
    assert (pods.pods, holder(branch)) == ({}, None)


@pytest.mark.parametrize("state", ["idle", "working"])
async def test_the_pass_stops_a_deleted_projects_agent(branch, pods, state):
    volume = await started(branch, state=state)
    path = f"/api/v1/projects/{branch.project_id}"
    assert branch.cloud.ask("DELETE", path, organization=ACME, person=ANA).status_code == 204

    assert await run_pass(branch) == tasks.PassCounts(freed=1)
    assert (pods.pods, holder(branch), pods.volumes) == ({}, None, {volume.name})


async def test_the_pass_stops_an_agent_that_was_idle_at_the_close(branch, pods):
    """Its row says so too, so nothing takes it for one that waits for a message."""
    await started(branch, state="idle")
    assert not change_state(branch, "done").needs_confirm
    assert await run_pass(branch) == tasks.PassCounts()

    close_earlier(branch, timedelta(seconds=16))
    async with notifier_for(db_uri=branch.cloud.db_uri).subscribe() as wake:
        assert await run_pass(branch) == tasks.PassCounts(freed=1)
        assert await wake.wait(timeout=5)
    assert (pods.pods, holder(branch), state_of(branch, BUILD)) == ({}, None, "stopped")


@pytest.mark.parametrize("state", [None, "starting"], ids=["no-row", "starting"])
async def test_the_pass_stops_a_pod_whose_agent_was_never_launched(branch, pods, state):
    """The server died right after it recorded the start, so no hand-off is left to look dead."""
    await start(branch, REVIEW)
    if state:
        agent_state(branch, REVIEW, state, ago=tasks.ABANDONED_AFTER)
    assert await run_pass(branch) == tasks.PassCounts()

    age(branch, "updated_at", tasks.ABANDONED_AFTER)
    assert await run_pass(branch) == tasks.PassCounts(freed=1)
    assert pods.pods == {}
    await start(branch, BUILD)


@pytest.mark.parametrize(("state", "ago"), [("idle", LONG_AGO), ("starting", timedelta())])
async def test_an_agent_that_was_launched_keeps_its_pod_however_old(branch, pods, state, ago):
    """One that is launched again in that pod reads Starting for a moment."""
    await start(branch)
    agent_state(branch, BUILD, state, ago=ago)
    age(branch, "updated_at", LONG_AGO)
    assert await run_pass(branch) == tasks.PassCounts()
    assert list(pods.pods) == [branch.pod()]


async def test_an_agent_that_still_signals_while_it_starts_keeps_its_pod(branch, pods):
    await start(branch)
    agent_state(branch, BUILD, "starting", ago=tasks.ABANDONED_AFTER)
    with branch.write() as session:
        agent = session.get(FactorySessionRow, BUILD)
        agent.projection = {**agent.projection, "last_signal_at": datetime.now(UTC).isoformat()}
    age(branch, "updated_at", tasks.ABANDONED_AFTER)

    assert await run_pass(branch) == tasks.PassCounts()
    assert list(pods.pods) == [branch.pod()]


async def test_a_work_item_the_pass_cannot_read_holds_up_no_other(branch, pods, owned_logger):
    other = Branch(cloud=branch.cloud)
    for one in (branch, other):
        await started(one, state="stopped")
        change_state(one, "done")
        close_earlier(one, timedelta(minutes=1))
    branch.set("factory_work_items", "lifecycle_receipt = '{\"closed_at\": \"no time\"}'")
    logged = owned_logger(tasks.logger.name, level=logging.WARNING)

    assert await run_pass(branch) == tasks.PassCounts(freed=1, failed=1)

    assert list(pods.pods.values()) == [row(branch).name]
    assert_log_fields(logged.output(), event="branch_volume_failed", conversation_id=row(branch).id, organization_id=str(ACME))


# --- The daily run ------------------------------------------------------------------------------------


async def test_a_start_clears_a_date_that_a_mistake_left(branch, pods):
    await started(branch)
    branch.set("factory_branch_volumes", "delete_after = now() - interval '1 day'")
    await start(branch)
    assert row(branch).delete_after is None


async def test_an_organization_the_factory_no_longer_serves_keeps_its_volumes_and_no_pod(branch, pods):
    volume = await started(branch, state="working")

    assert await run_delete(branch, served=False) == tasks.DeleteCounts(stopped=1)

    assert (pods.pods, holder(branch), row(branch).state, pods.volumes) == ({}, None, "kept", {volume.name})
    # Its row still reads Working, so only a caller that knows its pod is gone starts it again.
    with pytest.raises(WorktreeHeld):
        await start(branch)
    assert (await start(branch, pod_gone=True)).branch_volume.name == volume.name


async def test_the_daily_run_frees_a_dead_hand_off_and_deletes_its_volume(branch, pods, monkeypatch):
    """The pass skips an organization that the Factory doesn't serve, so this run is the only one to find it."""
    await started(branch, state="stopped")
    pods.refuse["stop"] = [error(PodJobUnanswered, "stop", "no_reply")] * 2
    with pytest.raises(PodJobUnanswered):
        await hand_off(branch)
    change_state(branch, "done")
    age(branch, "delete_after", LONG_AGO)
    assert await run_delete(branch) == tasks.DeleteCounts()

    age(branch, "handoff_started_at", moves.STALE_AFTER["stopping"])
    assert await run_delete(branch) == tasks.DeleteCounts(deleted=1)
    assert (pods.pods, pods.volumes) == ({}, set())


@pytest.mark.parametrize(("days", "stuck"), [(2, False), (4, True)])
async def test_a_volume_that_fails_to_go_for_days_has_a_line_of_its_own(branch, pods, owned_logger, days, stuck):
    volume = await started(branch, state="stopped")
    change_state(branch, "done")
    age(branch, "delete_after", LONG_AGO)
    pods.refuse["delete_volume"] = [error(PodJobRefused, "delete_volume", "identity_mismatch")] * 2
    assert await run_delete(branch) == tasks.DeleteCounts(failed=1)
    age(branch, "updated_at", timedelta(days=days))
    logged = owned_logger(tasks.logger.name, level=logging.WARNING)

    assert await run_delete(branch) == tasks.DeleteCounts(failed=1)

    assert ("branch_volume_delete_stuck" in logged.output()) is stuck
    if stuck:
        assert_log_fields(logged.output(), event="branch_volume_delete_stuck", organization_id=str(ACME),
                          conversation_id=volume.id, reason="identity_mismatch")
