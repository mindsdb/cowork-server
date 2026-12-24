"""What keeps the cloud's branch volumes right with no person there. Org mode only: a desktop has no volumes.

The scheduler's poll loop calls ``start_volume_tasks`` on every replica at each poll. It starts two tasks:

- The pass (``run_volume_pass``) frees each volume whose hand-off or stop outlived its server, and stops the pods of
  closed work items once their Undo is over. Every replica runs it at each poll, for the organizations the Factory
  serves. Replicas may run it at once, since each volume's row lets one of them work on it.
- The daily delete (``run_daily_delete``) deletes the volumes whose ``delete_after`` has passed. One replica claims it
  each day, as the heal sweep is claimed (``artifact_heal_sweep.claim_sweep``). It covers every organization with a
  project, so one taken off the Factory's list doesn't keep its volumes for ever.

Both take one organization after another, each under its own scope, so the policies on the Factory's tables hold every
read and write to that organization. They don't run on a database that has no such fence.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Coroutine, Iterable
from contextlib import AbstractContextManager
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import Literal

import sqlalchemy as sa
from pydantic import BaseModel
from sqlmodel import Session, col, select
from sqlmodel.sql.expression import SelectOfScalar

from cowork.common.settings.app_settings import get_app_settings
from cowork.common.settings.user_settings import use_settings_scope
from cowork.db.scoped import SYSTEM_SCOPE, ScopedSession, TenantScope
from cowork.db.units import run_db
from cowork.factory.branch_hand_off import STALE_AFTER, free, free_stale, stop_recorded, write
from cowork.factory.branch_volumes import (
    begin_delete, begin_stop, finish_delete, forget_holder, pod_ids, stale_hand_offs, update_delete_dates, volume_ref,
)
from cowork.factory.caller import in_org_mode
from cowork.factory.cloud import fence_is_active
from cowork.factory.models import FactoryBranchVolume, FactoryWorkItemRow
from cowork.factory.work_item_close_ends import pod_stop_due
from cowork.factory.write_path import read_transaction
from cowork.models.project import Project
from cowork.services.artifact_heal_sweep import claim_sweep
from cowork.services.shared_resources import advisory_lock_key
from cowork.turnqueue.agent_pods import delete_branch_volume

logger = logging.getLogger(__name__)

#: The global settings row that holds when the last daily delete started.
CLAIM_KEY = "_factory_branch_volume_delete_started_at"
_LOCK_KEY = advisory_lock_key(b"cowork\0factory_branch_volume_delete_v1")
DELETE_INTERVAL = timedelta(days=1)

#: This replica's running tasks, so a second of a kind never starts beside the first and a shutdown can cancel them.
_tasks: dict[str, asyncio.Task[None]] = {}


class PassCounts(BaseModel, frozen=True):
    """What one pass did: the volumes it freed, and the ones and the organizations that failed."""

    freed: int = 0
    failed: int = 0


class DeleteCounts(BaseModel, frozen=True):
    """What one daily delete did: the volumes that are gone, the ones it gave a date to go, and what failed. A volume
    whose delete failed stays ``deleting`` for the next day's run."""

    deleted: int = 0
    dated: int = 0
    failed: int = 0


async def run_volume_pass(*, organizations: Iterable[str]) -> PassCounts:
    """Free the volumes of dead hand-offs, and stop the pods of closed work items, in each organization."""
    freed = failed = 0
    for organization in organizations:
        with _working_for(organization):
            for work in (_free_stale_hand_offs, _stop_closed_holders):
                done, missed = await _guarded(work, organization=organization)
                freed, failed = freed + done, failed + missed
    if freed or failed:
        logger.warning("The pass over the branch volumes freed volumes or failed on some",
                       extra={"event": "branch_volume_pass", "count": freed, "failed_count": failed})
    return PassCounts(freed=freed, failed=failed)


async def run_daily_delete(*, organizations: Iterable[str]) -> DeleteCounts:
    """Date the volumes that nothing dated, and delete the ones that are due, in each organization. Logs one WARNING
    line with the counts, since hosted deployments print nothing below it."""
    deleted = dated = failed = 0
    for organization in organizations:
        with _working_for(organization):
            # A dead hand-off keeps its volume from being deleted, and the pass skips an organization the Factory
            # doesn't serve now.
            _, missed = await _guarded(_free_stale_hand_offs, organization=organization)
            found, unread = await _guarded(_date_forgotten, organization=organization)
            gone, kept = await _guarded(partial(_delete_due, organization), organization=organization)
        deleted, dated, failed = deleted + gone, dated + found, failed + missed + unread + kept
    logger.warning("The daily delete went over the branch volumes",
                   extra={"event": "branch_volume_delete", "count": deleted, "dated_count": dated, "failed_count": failed})
    return DeleteCounts(deleted=deleted, dated=dated, failed=failed)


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
        await run_daily_delete(organizations=sorted({*with_projects, *served}))


async def _logged(name: str, work: Coroutine[None, None, None]) -> None:
    try:
        await work
    except Exception:
        logger.warning("A task over the branch volumes failed; a later poll starts it again", exc_info=True,
                       extra={"event": "branch_volume_task_failed", "reason": name})


def _served_organizations() -> list[str]:
    return sorted(map(str, get_app_settings().factory_cloud_org_ids))


def organizations_with_projects(session: ScopedSession) -> set[str]:
    """Every organization that has a project, which the Factory's policies don't hide."""
    query = session.select(Project).where(col(Project.org_id).is_not(None)).distinct().with_only_columns(Project.org_id)
    return set(session.exec(query).all())


def _working_for(organization: str) -> AbstractContextManager[None]:
    return use_settings_scope(TenantScope(org_mode=True, org_id=organization))


#: How many volumes a step finished, and how many failed.
_Tally = tuple[int, int]


async def _guarded(work: Callable[[], Awaitable[_Tally]], *, organization: str) -> _Tally:
    """Run ``work`` for one organization. A failure outside its volumes counts as one, and the others go on."""
    try:
        return await work()
    except Exception:
        logger.warning("The branch volumes of one organization couldn't be read", exc_info=True,
                       extra={"event": "branch_volume_organization_failed", "organization_id": organization})
        return 0, 1


async def _each(
    ids: Iterable[str], work: Callable[[str], Awaitable[int]], *, named: Literal["conversation_id", "work_item_id"] = "conversation_id",
) -> _Tally:
    """Run ``work`` on one volume after another, or on the volumes of one work item after another, whose ids the log
    line holds as ``named``. One that fails is logged and left as its row says."""
    done = failed = 0
    for one in ids:
        try:
            done += await work(one)
        except Exception as error:
            failed += 1
            # A refused or unanswered job has its own line, with its reason (``agent_pods``).
            logger.warning("Work on a branch volume failed; a later run tries it again",
                           extra={"event": "branch_volume_failed", named: one, "reason": type(error).__name__})
    return done, failed


async def _free_stale_hand_offs() -> _Tally:
    now = datetime.now(UTC)
    before = {phase: now - age for phase, age in STALE_AFTER.items()}
    found = await _read(lambda session: stale_hand_offs(session=session, before=before))
    stale = {hand_off.volume_id: hand_off for hand_off in found}
    return await _each(stale, lambda volume_id: free_stale(db_uri=_db_uri(), stale=stale[volume_id]))


async def _stop_closed_holders() -> _Tally:
    """Stop the pod of each closed work item whose Undo is over, unless the person kept that agent running."""
    now = datetime.now(UTC)
    held = await _read(lambda session: [volume.id for volume in session.exec(_held_and_dated()).all()
                                        if _stop_due(session=session, volume=volume, at=now)])
    return await _each(held, lambda volume_id: free(
        db_uri=_db_uri(), claim=partial(_begin_closed_stop, volume_id=volume_id)))


def _held_and_dated() -> SelectOfScalar[FactoryBranchVolume]:
    return select(FactoryBranchVolume).where(
        FactoryBranchVolume.state == "kept", col(FactoryBranchVolume.handoff_phase).is_(None),
        col(FactoryBranchVolume.holder_agent_id).is_not(None), col(FactoryBranchVolume.delete_after).is_not(None),
    ).order_by(FactoryBranchVolume.id)


def _begin_closed_stop(session: Session, *, volume_id: str) -> FactoryBranchVolume | None:
    """Begin the stop if it is still due in this write, so a reopen that came first keeps the pod."""
    volume = session.exec(_held_and_dated().where(FactoryBranchVolume.id == volume_id)).one_or_none()
    now = datetime.now(UTC)
    if volume is None or not _stop_due(session=session, volume=volume, at=now, lock=True):
        return None
    return begin_stop(session=session, volume_id=volume_id, holder=pod_ids(volume=volume, slot="holder"), now=now)


def _stop_due(*, session: Session, volume: FactoryBranchVolume, at: datetime, lock: bool = False) -> bool:
    item = session.get(FactoryWorkItemRow, volume.work_item_id, with_for_update={"read": True} if lock else None)
    return item is not None and pod_stop_due(session=session, item=item, session_id=volume.holder_agent_id, at=at)


async def _date_forgotten() -> _Tally:
    """Start the days of each volume that no open work needs and nothing dated: its work item or its project went."""
    items = await _read(lambda session: session.exec(select(FactoryBranchVolume.work_item_id).where(
        FactoryBranchVolume.state == "kept", col(FactoryBranchVolume.delete_after).is_(None),
    ).distinct().order_by(FactoryBranchVolume.work_item_id)).all())
    return await _each(items, named="work_item_id", work=lambda work_item_id: write(
        db_uri=_db_uri(), change=lambda session: update_delete_dates(
            session=session, work_item_id=work_item_id, now=datetime.now(UTC))))


async def _delete_due(organization: str) -> _Tally:
    """Delete each volume that is due, and each one an earlier run gave up and couldn't delete."""
    now = datetime.now(UTC)
    due = await _read(lambda session: session.exec(select(FactoryBranchVolume.id).where(sa.or_(
        FactoryBranchVolume.state == "deleting",
        sa.and_(FactoryBranchVolume.state == "kept", col(FactoryBranchVolume.delete_after) <= now),
    )).order_by(FactoryBranchVolume.id)).all())
    return await _each(due, partial(_delete, organization))


async def _delete(organization: str, volume_id: str) -> bool:
    db_uri = _db_uri()
    volume = await write(db_uri=db_uri, change=partial(_give_up, volume_id=volume_id))
    if volume is None:
        return False
    holder = pod_ids(volume=volume, slot="holder")
    if holder is not None:
        await stop_recorded(ids=holder)
        await write(db_uri=db_uri, change=lambda session: forget_holder(
            session=session, volume_id=volume_id, holder=holder, now=datetime.now(UTC)))
    await delete_branch_volume(
        volume_id=volume.id, organization_id=organization, user_id=volume.owner_user_id, project_id=volume.project_id,
        volume=volume_ref(volume=volume))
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

    return await asyncio.to_thread(run)


def _db_uri() -> str:
    return get_app_settings().database.uri
