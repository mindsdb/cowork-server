"""What keeps the cloud's branch volumes right with no person there. Org mode only: a desktop has no volumes.

The scheduler's poll loop calls ``start_volume_tasks`` on every replica at each poll. It starts two tasks:

- The pass (``run_volume_pass``) frees each volume whose hand-off or stop outlived its server, stops the pods whose
  agent never got launched, and stops the pods that no open work needs (``_stop_due``). Every replica runs it at each
  poll, for the organizations the Factory serves. Replicas may run it at once, since each volume's row lets one of
  them work on it.
- The daily delete (``run_daily_delete``) corrects the volumes' dates and deletes the volumes whose ``delete_after``
  has passed. One replica claims it each day, as the heal sweep is claimed (``artifact_heal_sweep.claim_sweep``). It
  covers every organization with a project. In one the Factory no longer serves, it also stops every agent's pod. The
  volumes of that organization's open work items stay, so its agents find their files if the Factory serves it again.

Both take one organization after another, each under its own scope, so the policies on the Factory's tables hold every
read and write to that organization. They don't run on a database that has no such fence.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Collection, Coroutine, Iterable
from contextlib import AbstractContextManager
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import Literal

import sqlalchemy as sa
from pydantic import BaseModel
from sqlmodel import Session, col, select
from sqlmodel.sql.expression import SelectOfScalar

from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import SYSTEM_SCOPE, ScopedSession, TenantScope
from cowork.db.units import run_db
from cowork.factory.branch_hand_off import STALE_AFTER, TRANSFERABLE, free, free_stale, write
from cowork.factory.branch_volumes import (
    begin_delete, begin_stop, delete_due, finish_delete, pod_ids, stale_hand_offs, update_delete_dates, volume_ref, work_end,
)
from cowork.factory.caller import in_org_mode, organization_id, working_as
from cowork.factory.cloud import fence_is_active, run_factory_read
from cowork.factory.models import FactoryBranchVolume, FactorySessionRow, FactoryWorkItemRow
from cowork.factory.session_state import SessionProjection
from cowork.factory.work_item_close_ends import pod_stop_due
from cowork.factory.write_path import read_transaction
from cowork.models.project import Project
from cowork.services.artifact_heal_sweep import claim_sweep
from cowork.services.shared_resources import advisory_lock_key
from cowork.turnqueue.agent_pods import PodJobError, delete_branch_volume

logger = logging.getLogger(__name__)

#: The global settings row that holds when the last daily delete started.
CLAIM_KEY = "_factory_branch_volume_delete_started_at"
_LOCK_KEY = advisory_lock_key(b"cowork\0factory_branch_volume_delete_v1")
DELETE_INTERVAL = timedelta(days=1)
#: How long an agent may take to get its row after its pod's start, and to leave Starting.
ABANDONED_AFTER = timedelta(minutes=10)
#: How long a volume may stay ``deleting`` before its failures get a line of their own.
STUCK_AFTER = timedelta(days=3)

#: This replica's running tasks, so a second of a kind never starts beside the first and a shutdown can cancel them.
_tasks: dict[str, asyncio.Task[None]] = {}


class PassCounts(BaseModel, frozen=True):
    """What one pass did: the volumes it freed, and the ones and the organizations that failed."""

    freed: int = 0
    failed: int = 0


class DeleteCounts(BaseModel, frozen=True):
    """What one daily delete did: the volumes that are gone, the pods it stopped in organizations the Factory no longer
    serves, the volumes it gave a date to go, and what failed. The next day's run tries a failed delete again."""

    deleted: int = 0
    stopped: int = 0
    dated: int = 0
    failed: int = 0


async def run_volume_pass(*, organizations: Iterable[str]) -> PassCounts:
    """Free the volumes of dead hand-offs, and stop the pods that no agent or no open work needs, in each organization."""
    freed = failed = 0
    for organization in organizations:
        with _working_for(organization):
            for work in (_free_stale_hand_offs, _stop_abandoned_holders, _stop_ended_holders):
                done, missed = await _guarded(work)
                freed, failed = freed + done, failed + missed
    if freed or failed:
        logger.warning("The pass over the branch volumes freed volumes or failed on some",
                       extra={"event": "branch_volume_pass", "count": freed, "failed_count": failed})
    return PassCounts(freed=freed, failed=failed)


async def run_daily_delete(*, organizations: Iterable[str], served: Collection[str]) -> DeleteCounts:
    """Correct the volumes' dates and delete the ones that are due, in each organization, and stop every pod of an
    organization that isn't ``served``. Logs one WARNING line with the counts, since hosted deployments print nothing
    below it."""
    deleted = stopped = dated = failed = 0
    for organization in organizations:
        with _working_for(organization):
            # A dead hand-off keeps its volume from being deleted, and the pass skips an organization the Factory
            # doesn't serve now.
            _, missed = await _guarded(_free_stale_hand_offs)
            ended, running = (0, 0) if organization in served else await _guarded(_stop_every_holder)
            found, unread = await _guarded(_correct_dates)
            gone, kept = await _guarded(_delete_due)
        deleted, stopped, dated = deleted + gone, stopped + ended, dated + found
        failed += missed + running + unread + kept
    logger.warning("The daily delete went over the branch volumes", extra={
        "event": "branch_volume_delete", "count": deleted, "stopped_count": stopped, "dated_count": dated, "failed_count": failed})
    return DeleteCounts(deleted=deleted, stopped=stopped, dated=dated, failed=failed)


def start_volume_tasks() -> None:
    """Start this replica's pass, and its claim of the day's delete, each unless its last one still runs. It only makes
    the tasks, so it never blocks the poll loop."""
    if not in_org_mode():
        return
    for name, run in (("pass", _pass_once), ("delete", _claim_and_delete)):
        running = _tasks.get(name)
        if running is None or running.done():
            _tasks[name] = asyncio.create_task(_logged(name, run()))


def cancel_volume_tasks() -> list[asyncio.Task[None]]:
    """Cancel this replica's tasks for a shutdown, and return those that still ran for the caller to wait on. The rows
    keep how far each volume got, and a later run goes on from there."""
    running = [task for task in _tasks.values() if not task.done()]
    _tasks.clear()
    for task in running:
        task.cancel()
    return running


async def _pass_once() -> None:
    served = _served_organizations()
    if served and await fence_is_active():
        await run_volume_pass(organizations=served)


async def _claim_and_delete() -> None:
    claimed = await run_db(partial(
        claim_sweep, now=datetime.now(UTC), key=CLAIM_KEY, lock_key=_LOCK_KEY, interval=DELETE_INTERVAL,
    ), scope=SYSTEM_SCOPE)
    served = _served_organizations()
    if claimed and await fence_is_active(log=bool(served)):
        with_projects = await run_db(organizations_with_projects, scope=SYSTEM_SCOPE)
        await run_daily_delete(organizations=sorted({*with_projects, *served}), served=served)


async def _logged(name: str, work: Coroutine[None, None, None]) -> None:
    try:
        await work
    except Exception:
        logger.warning("A task over the branch volumes failed. The pass runs again at the next poll, and the delete the next day",
                       exc_info=True, extra={"event": "branch_volume_task_failed", "reason": name})


def _served_organizations() -> list[str]:
    return sorted(map(str, get_app_settings().factory_cloud_org_ids))


def organizations_with_projects(session: ScopedSession) -> set[str]:
    """Every organization that has a project, which the Factory's policies don't hide."""
    query = session.select(Project).where(col(Project.org_id).is_not(None)).distinct().with_only_columns(Project.org_id)
    return set(session.exec(query).all())


def _working_for(organization: str) -> AbstractContextManager[None]:
    return working_as(TenantScope(org_mode=True, org_id=organization))


#: How many volumes a step finished, and how many failed.
_Tally = tuple[int, int]
_IdField = Literal["conversation_id", "work_item_id"]
#: A query for volumes that an agent has, in no phase.
_Held = SelectOfScalar[FactoryBranchVolume]
#: Whether a held volume's pod may stop now. The last argument asks for an answer that holds until the write ends.
_Due = Callable[[Session, FactoryBranchVolume, bool], bool]


async def _guarded(work: Callable[[], Awaitable[_Tally]]) -> _Tally:
    """Run ``work`` for one organization. A failure outside its volumes counts as one, and the others go on."""
    try:
        return await work()
    except Exception:
        logger.warning("The branch volumes of one organization couldn't be read", exc_info=True,
                       extra={"event": "branch_volume_organization_failed", "organization_id": organization_id()})
        return 0, 1


async def _each(ids: Iterable[str], work: Callable[[str], Awaitable[int]], *, named: _IdField = "conversation_id") -> _Tally:
    """Run ``work`` on one volume after another, or on the volumes of one work item after another, whose ids the log
    line holds as ``named``. One that fails is logged and left as its row says."""
    done = failed = 0
    for one in ids:
        try:
            done += await work(one)
        except Exception as error:
            failed += 1
            _log_failure(one, error, named=named)
    return done, failed


def _log_failure(one: str, error: Exception, *, named: _IdField = "conversation_id") -> None:
    # A refused or unanswered job has its own line, with its reason (``agent_pods``).
    logger.warning("Work on a branch volume failed; a later run tries it again", extra={
        "event": "branch_volume_failed", "organization_id": organization_id(), named: one, "reason": type(error).__name__})


async def _free_stale_hand_offs() -> _Tally:
    now = datetime.now(UTC)
    before = {phase: now - age for phase, age in STALE_AFTER.items()}
    found = await _read(lambda session: stale_hand_offs(session=session, before=before))
    stale = {hand_off.volume_id: hand_off for hand_off in found}
    return await _each(stale, lambda volume_id: free_stale(db_uri=_db_uri(), stale=stale[volume_id]))


async def _stop_abandoned_holders() -> _Tally:
    """Stop the pod of each agent that never got launched: ``ABANDONED_AFTER`` its start, it has no row, or has read
    Starting for as long with no signal. The server that started the pod died before it could go on, and nobody else
    would ever free the volume."""
    before = datetime.now(UTC) - ABANDONED_AFTER

    def abandoned(session: Session, volume: FactoryBranchVolume, _lock: bool) -> bool:
        agent = session.get(FactorySessionRow, volume.holder_agent_id)
        if agent is None:
            return True
        # An agent that is launched again in the pod it has reads Starting too.
        projection = SessionProjection.model_validate(agent.projection)
        return max(projection.state_since, projection.last_signal_at) < before

    launched = sa.exists().where(
        col(FactorySessionRow.session_id) == FactoryBranchVolume.holder_agent_id,
        col(FactorySessionRow.projection)["state"].as_string() != "starting")
    return await _stop_holders(
        _held().where(col(FactoryBranchVolume.updated_at) < before, sa.not_(launched)), due=abandoned)


async def _stop_ended_holders() -> _Tally:
    """Stop each pod whose branch no open work needs any more, once ``_stop_due`` agrees."""
    return await _stop_holders(_held().where(col(FactoryBranchVolume.delete_after).is_not(None)), due=_stop_due)


async def _stop_every_holder() -> _Tally:
    return await _stop_holders(_held())


def _held() -> _Held:
    return select(FactoryBranchVolume).where(
        FactoryBranchVolume.state == "kept", col(FactoryBranchVolume.handoff_phase).is_(None),
        col(FactoryBranchVolume.holder_agent_id).is_not(None),
    ).order_by(FactoryBranchVolume.id)


def _stop_due(session: Session, volume: FactoryBranchVolume, lock: bool) -> bool:
    """Whether the holder's pod may stop now. When the work item or the project is gone, it may at once. When the
    branch's parts ended, it may as soon as the agent is between turns. A closed work item has its own rules
    (``pod_stop_due``): its Undo comes first, and an agent the person kept running stays."""
    end = work_end(session=session, volume=volume, lock=lock)
    if end == "closed":
        item = session.get(FactoryWorkItemRow, volume.work_item_id)
        return pod_stop_due(session=session, item=item, session_id=volume.holder_agent_id, at=datetime.now(UTC))
    if end == "parts_ended":
        agent = session.get(FactorySessionRow, volume.holder_agent_id)
        # One that reads Idle may still run a turn whose records were deleted.
        return agent is None or (
            agent.projection["state"] in TRANSFERABLE and agent.projection.get("deleted_turn_index") is None)
    return end == "gone"


async def _stop_holders(held: _Held, *, due: _Due = lambda _session, _volume, _lock: True) -> _Tally:
    """Stop the holder's pod of each volume that ``held`` finds and ``due`` agrees to, and leave nobody with it."""
    unread = 0

    def find(session: Session) -> list[str]:
        nonlocal unread
        found = []
        for volume in session.exec(held).all():
            try:
                if due(session, volume, False):
                    found.append(volume.id)
            except Exception as error:
                # One work item that can't be read holds up no other's pod.
                unread += 1
                _log_failure(volume.id, error)
        return found

    stopped, failed = await _each(await _read(find), lambda volume_id: free(
        db_uri=_db_uri(), claim=partial(_begin_due_stop, volume_id=volume_id, held=held, due=due)))
    return stopped, failed + unread


def _begin_due_stop(session: Session, *, volume_id: str, held: _Held, due: _Due) -> FactoryBranchVolume | None:
    """Begin the stop if it is still due in this write, so a reopen that came first keeps the pod."""
    volume = session.exec(held.where(FactoryBranchVolume.id == volume_id)).one_or_none()
    if volume is None or not due(session, volume, True):
        return None
    return begin_stop(session=session, volume_id=volume_id, holder=pod_ids(volume=volume, slot="holder"), now=datetime.now(UTC))


async def _correct_dates() -> _Tally:
    """Start the days of each volume that no open work needs and nothing dated, as when its work item or its project
    went, and clear a date that open work's volume still has."""
    items = await _read(lambda session: session.exec(select(FactoryBranchVolume.work_item_id).where(
        FactoryBranchVolume.state == "kept",
    ).distinct().order_by(FactoryBranchVolume.work_item_id)).all())
    return await _each(items, named="work_item_id", work=lambda work_item_id: write(
        db_uri=_db_uri(), change=lambda session: update_delete_dates(
            session=session, work_item_id=work_item_id, now=datetime.now(UTC))))


async def _delete_due() -> _Tally:
    """Delete each volume that is due, and each one an earlier run gave up and couldn't delete."""
    now = datetime.now(UTC)
    due = await _read(lambda session: session.exec(select(FactoryBranchVolume.id).where(sa.or_(
        FactoryBranchVolume.state == "deleting",
        sa.and_(FactoryBranchVolume.state == "kept", col(FactoryBranchVolume.delete_after) <= now),
    )).order_by(FactoryBranchVolume.id)).all())
    return await _each(due, _delete)


async def _delete(volume_id: str) -> bool:
    db_uri = _db_uri()
    # The holder goes first, since nothing takes ``deleting`` back: a stop that fails leaves the volume kept, and a
    # reopen still saves it.
    await free(db_uri=db_uri, claim=partial(
        _begin_due_stop, volume_id=volume_id, held=_held(),
        due=lambda session, volume, _lock: delete_due(session=session, volume=volume, now=datetime.now(UTC))))
    volume = await write(db_uri=db_uri, change=partial(_give_up, volume_id=volume_id))
    if volume is None:
        return False
    try:
        await delete_branch_volume(
            volume_id=volume.id, organization_id=organization_id(), user_id=volume.owner_user_id, project_id=volume.project_id,
            volume=volume_ref(volume=volume))
    except PodJobError as error:
        if volume.updated_at < datetime.now(UTC) - STUCK_AFTER:
            logger.warning("A branch volume can't be deleted, and its daily tries don't end that", extra={
                "event": "branch_volume_delete_stuck", "organization_id": organization_id(), "conversation_id": volume.id,
                "reason": error.reason or type(error).__name__})
        raise
    gone = await write(db_uri=db_uri, change=lambda session: finish_delete(
        session=session, volume_id=volume_id, now=datetime.now(UTC)))
    return gone is not None


def _give_up(session: Session, *, volume_id: str) -> FactoryBranchVolume | None:
    """The volume to delete now: one that is due, which this gives up, or one that was given up before."""
    volume = session.get(FactoryBranchVolume, volume_id)
    if volume is not None and volume.state == "deleting":
        return volume
    return begin_delete(session=session, volume_id=volume_id, now=datetime.now(UTC))


async def _read[T](read: Callable[[Session], T]) -> T:
    def run() -> T:
        with read_transaction(db_uri=_db_uri()) as session:
            return read(session)

    return await run_factory_read(run)


def _db_uri() -> str:
    return get_app_settings().database.uri
