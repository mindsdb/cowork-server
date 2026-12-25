"""The volume that holds a work item's branch in the cloud, and the agent that has it.

One row is one volume: every repository of one branch of one work item, for its author's agents only. The controller
makes, mounts and deletes the volume itself (``cowork.turnqueue.agent_pods``), and this module only records it.

Each function works in the caller's write transaction and changes a row only from the state and the holder it expects,
in one statement. So it stays right with two servers writing at once, whatever lock the transaction holds. Only
``moves_elsewhere`` needs the Factory's write lock, since it reads the agent's other volumes. ``None`` means another
writer got there first, or the volume isn't in that state: read the row again before going on. Never hold the
transaction while a job runs.

A hand-off, and a first start, takes three writes with the jobs between them (``branch_hand_off``):

1. ``begin_hand_off`` records the incoming agent. Then stop the holder's pod, if there is a holder.
2. ``take_over`` makes the incoming agent the holder. Then start its pod with ``mount_of``.
3. ``record_start`` ends the hand-off. After a start that failed, stop the pod and call ``release``.

A stop alone is ``begin_stop``, the stop, and ``release``. While either is under way no other agent gets the volume,
and ``handoff_started_at`` names whoever works on it: each next write passes the ``since`` it was given. A server that
dies in between leaves the phase, its start and the ids each job needs, and ``claim_stale`` hands them to another
server, whose new ``since`` shuts the first one out if it was only slow.

``delete_after`` says when a volume that no open work needs may go (``update_delete_dates``). A delete stops the holder
first, as a stop alone does, and ``begin_delete`` gives the volume up only once nobody has it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Any, Literal, NamedTuple
from uuid import UUID, uuid4

import sqlalchemy as sa
from sqlmodel import Session, col, select

from cowork.db.scoped import MissingTenantScopeError
from cowork.factory.dialect import insert_for
from cowork.factory.models import FactoryBranchVolume, FactoryWorkItemRow, UTCDateTime
from cowork.factory.work_item_contracts import CLOSED_WORK_ITEM_STATES, Part
from cowork.factory.work_items import WorkItemClosed, WorkItemNotFound
from cowork.factory.write_path import organization_of
from cowork.models.project import Project
from cowork.turnqueue.agent_pod_contract import AgentPodIds, BranchVolumeMount, BranchVolumeRef

Slot = Literal["holder", "incoming"]
Phase = Literal["stopping", "starting"]
#: Why no open work needs a branch: its work item or project is gone, its work item is closed, or its parts ended.
WorkEnd = Literal["gone", "closed", "parts_ended"]

#: How long a volume stays after the work on its branch is over, so a reopened work item finds it as it was.
KEEP_FOR = timedelta(days=7)
_FINISHED_PART_STATES = frozenset({"merged", "dropped"})
#: How often ``volume_for_branch`` looks again after another writer's volume took its generation.
_INSERT_ATTEMPTS = 3


class VolumeNotForAgent(ValueError):
    """The agent belongs to another person or organization than the volume."""


class StaleHandOff(NamedTuple):
    volume_id: str
    since: datetime


class _Item(NamedTuple):
    state: str
    owner_user_id: str
    project_id: str
    parts: list[dict[str, Any]]


def volume_name(*, organization_id: str, work_item_id: str, branch: str, generation: int) -> str:
    """The name of one generation of a branch's volume. The row keeps it, so nothing computes it a second time."""
    key = json.dumps([organization_id, work_item_id, branch, generation], separators=(",", ":"))
    return "bv-" + hashlib.sha256(key.encode()).hexdigest()[:40]


def volume_for_branch(
    *, session: Session, owner_user_id: str, work_item_id: str, branch: str, now: datetime,
) -> FactoryBranchVolume:
    """The branch's kept volume, recorded now when it has none. A volume that is being deleted, or is gone, never
    comes back: the branch gets the next generation, under another name.

    Raises ``WorkItemNotFound``, ``WorkItemClosed`` when no open work needs the branch (``_work_end``), and pydantic's
    ``ValidationError`` for a branch name no job can carry."""
    organization = _organization(session)
    item = _open_item(session=session, work_item_id=work_item_id, owner_user_id=owner_user_id, branch=branch)
    for _ in range(_INSERT_ATTEMPTS):
        kept = _kept(session=session, work_item_id=work_item_id, branch=branch)
        if kept is not None:
            return kept
        last = session.exec(select(sa.func.max(FactoryBranchVolume.generation)).where(
            FactoryBranchVolume.work_item_id == work_item_id, FactoryBranchVolume.branch == branch,
        )).one()
        generation = (last or 0) + 1
        volume = BranchVolumeRef(
            name=volume_name(organization_id=organization, work_item_id=work_item_id, branch=branch, generation=generation),
            work_item_id=work_item_id, branch=branch,
        )
        session.connection().execute(insert_for(session, FactoryBranchVolume).values(
            id=str(uuid4()), owner_user_id=owner_user_id, project_id=item.project_id, generation=generation, state="kept",
            created_at=now, updated_at=now, **volume.model_dump(),
        ).on_conflict_do_nothing())
    raise RuntimeError("other writers kept taking this branch's next volume")


def _kept(*, session: Session, work_item_id: str, branch: str) -> FactoryBranchVolume | None:
    return session.exec(select(FactoryBranchVolume).where(
        FactoryBranchVolume.work_item_id == work_item_id, FactoryBranchVolume.branch == branch,
        FactoryBranchVolume.state == "kept",
    )).one_or_none()


def volume_ref(*, volume: FactoryBranchVolume) -> BranchVolumeRef:
    """What a ``delete_volume`` job says of the volume."""
    return BranchVolumeRef(name=volume.name, work_item_id=volume.work_item_id, branch=volume.branch)


def mount_of(*, volume: FactoryBranchVolume) -> BranchVolumeMount:
    """What a ``start`` job says of the volume. Only a volume no pod has started on yet may be created."""
    return BranchVolumeMount(**volume_ref(volume=volume).model_dump(), may_create=volume.first_started_at is None)


def pod_ids(*, volume: FactoryBranchVolume, slot: Slot) -> AgentPodIds | None:
    """The recorded ids of the holder's or the incoming agent's pod, for its ``stop`` or ``start``."""
    if getattr(volume, f"{slot}_agent_id") is None:
        return None
    return AgentPodIds(**{field: getattr(volume, f"{slot}_{field}") for field in AgentPodIds.model_fields})


def moves_elsewhere(*, session: Session, volume_id: str, agent: AgentPodIds) -> bool:
    """Whether a start of ``agent`` is under way with another volume. It has one pod, which the two starts would take
    from each other."""
    return session.exec(select(FactoryBranchVolume.id).where(
        FactoryBranchVolume.id != volume_id,
        sa.or_(sa.and_(FactoryBranchVolume.handoff_phase == "stopping", _held_by("incoming", agent)),
               sa.and_(FactoryBranchVolume.handoff_phase == "starting", _held_by("holder", agent))),
    ).limit(1)).first() is not None


def has_another(*, session: Session, volume_id: str, agent: AgentPodIds) -> bool:
    """Whether another volume's row names ``agent``, whose one pod may then be on that volume."""
    return session.exec(select(FactoryBranchVolume.id).where(
        FactoryBranchVolume.id != volume_id, sa.or_(_held_by("holder", agent), _held_by("incoming", agent)),
    ).limit(1)).first() is not None


def begin_hand_off(
    *, session: Session, volume_id: str, holder: AgentPodIds | None, incoming: AgentPodIds, now: datetime,
) -> FactoryBranchVolume | None:
    """Promise the kept volume, which ``holder`` has, to ``incoming``. The same agent may be both, as when its pod went
    and it starts again. Open work needs the volume, so a date left on it goes.

    Raises ``WorkItemNotFound``, ``WorkItemClosed``, and ``VolumeNotForAgent`` for another person's agent."""
    volume = session.get(FactoryBranchVolume, volume_id)
    if volume is None:
        return None
    if (incoming.user_id, incoming.organization_id) != (volume.owner_user_id, _organization(session)):
        raise VolumeNotForAgent
    _open_item(session=session, work_item_id=volume.work_item_id, owner_user_id=volume.owner_user_id, branch=volume.branch)
    return _change(
        session=session, volume_id=volume_id, now=now,
        when=[FactoryBranchVolume.state == "kept", col(FactoryBranchVolume.handoff_phase).is_(None), _held_by("holder", holder)],
        values={**_slot("incoming", incoming), "handoff_phase": "stopping", "handoff_started_at": now, "delete_after": None},
    )


def begin_stop(*, session: Session, volume_id: str, holder: AgentPodIds, now: datetime) -> FactoryBranchVolume | None:
    """Keep the kept volume from every agent while ``holder``'s pod stops, which ``release`` ends."""
    return _change(
        session=session, volume_id=volume_id, now=now,
        when=[FactoryBranchVolume.state == "kept", col(FactoryBranchVolume.handoff_phase).is_(None), _held_by("holder", holder)],
        values={"handoff_phase": "stopping", "handoff_started_at": now},
    )


def take_over(
    *, session: Session, volume_id: str, incoming: AgentPodIds, since: datetime, now: datetime,
) -> FactoryBranchVolume | None:
    """Make ``incoming`` the holder, once the last holder's stop has answered. From here a stop names ``incoming``.

    Raises ``WorkItemNotFound`` or ``WorkItemClosed`` when the work ended while that stop ran."""
    volume = session.get(FactoryBranchVolume, volume_id)
    if volume is None:
        return None
    _open_item(session=session, work_item_id=volume.work_item_id, owner_user_id=volume.owner_user_id, branch=volume.branch)
    return _change(
        session=session, volume_id=volume_id, now=now,
        when=[FactoryBranchVolume.handoff_phase == "stopping", FactoryBranchVolume.handoff_started_at == since,
              _held_by("incoming", incoming)],
        values={**_slot("holder", incoming), **_slot("incoming", None), "handoff_phase": "starting", "handoff_started_at": now},
    )


def record_start(
    *, session: Session, volume_id: str, holder: AgentPodIds, zone: str | None, since: datetime, now: datetime,
) -> FactoryBranchVolume | None:
    """End the hand-off: ``holder``'s pod is ready with the volume mounted. No later start may create the volume."""
    ready = _change(
        session=session, volume_id=volume_id, now=now,
        when=[FactoryBranchVolume.handoff_phase == "starting", FactoryBranchVolume.handoff_started_at == since,
              _held_by("holder", holder)],
        values={"handoff_phase": None, "handoff_started_at": None,
                "first_started_at": sa.func.coalesce(FactoryBranchVolume.first_started_at, sa.literal(now, UTCDateTime)),
                "zone": sa.func.coalesce(FactoryBranchVolume.zone, zone)},
    )
    if ready is not None:
        # An agent has one pod, so this start took it off the volume it had before. Not sooner: a start that fails can
        # leave the old pod on that volume, and only that volume's row can stop it.
        session.connection().execute(sa.update(FactoryBranchVolume).where(
            col(FactoryBranchVolume.id) != volume_id, col(FactoryBranchVolume.handoff_phase).is_(None), _held_by("holder", holder),
        ).values(**_slot("holder", None), updated_at=now))
    return ready


def release(*, session: Session, volume_id: str, since: datetime, now: datetime) -> FactoryBranchVolume | None:
    """End a hand-off or a stop with nobody on the volume, once the recorded holder's stop has answered. An incoming
    agent goes too: its pod starts only after ``take_over``."""
    return _change(
        session=session, volume_id=volume_id, now=now, when=[FactoryBranchVolume.handoff_started_at == since],
        values={**_slot("holder", None), **_slot("incoming", None), "handoff_phase": None, "handoff_started_at": None},
    )


def stale_hand_offs(*, session: Session, before: Mapping[Phase, datetime]) -> list[StaleHandOff]:
    """The hand-offs and stops whose phase began before the time ``before`` gives it, so whose server must have died."""
    return [StaleHandOff(volume_id=volume_id, since=since) for volume_id, since in session.exec(select(
        FactoryBranchVolume.id, FactoryBranchVolume.handoff_started_at,
    ).where(sa.or_(*(
        sa.and_(FactoryBranchVolume.handoff_phase == phase, col(FactoryBranchVolume.handoff_started_at) < began)
        for phase, began in before.items()
    ))).order_by(FactoryBranchVolume.id)).all()]


def claim_stale(*, session: Session, volume_id: str, since: datetime, now: datetime) -> FactoryBranchVolume | None:
    """Take over the work of the server that began at ``since``. Of two servers that try, one gets the volume."""
    return _change(session=session, volume_id=volume_id, now=now, when=[FactoryBranchVolume.handoff_started_at == since],
                   values={"handoff_started_at": now})


def update_delete_dates(*, session: Session, work_item_id: str, now: datetime, branch: str | None = None) -> int:
    """Start the ``KEEP_FOR`` of each kept volume of the work item that no open work needs, and clear the date of each
    one that open work needs again. A date that is already there stays, so nothing extends it. ``branch`` limits this
    to one branch. Returns how many volumes got a date.

    Call it in the write that changed the work item. It does nothing on a desktop, which has no volumes."""
    if organization_of(session=session) is None:
        return 0
    # The change goes first: a volume that is being recorded holds the work item's row, and shows once this has it.
    session.flush()
    item = _locked_item(session=session, work_item_id=work_item_id)
    kept = select(FactoryBranchVolume.id, FactoryBranchVolume.branch).where(
        FactoryBranchVolume.work_item_id == work_item_id, FactoryBranchVolume.state == "kept")
    if branch is not None:
        kept = kept.where(FactoryBranchVolume.branch == branch)
    dated = 0
    for volume_id, name in session.exec(kept).all():
        needed = _work_end(session=session, item=item, branch=name) is None
        has_date = col(FactoryBranchVolume.delete_after).is_not(None)
        changed = _change(
            session=session, volume_id=volume_id, now=now,
            when=[FactoryBranchVolume.state == "kept", has_date if needed else sa.not_(has_date)],
            values={"delete_after": None if needed else now + KEEP_FOR},
        )
        dated += changed is not None and not needed
    return dated


def update_part_delete_date(*, session: Session, work_item_id: str, branch: str, now: datetime) -> int:
    """``update_delete_dates`` for the branch of one part, whose volume goes ``KEEP_FOR`` after the last part that names
    it is merged or dropped, also while its work item is open. Call it in the write that changes the part's state.

    Nothing calls it yet, because no code sets a part's state. The change that adds one has to call it."""
    return update_delete_dates(session=session, work_item_id=work_item_id, now=now, branch=branch)


def delete_due(*, session: Session, volume: FactoryBranchVolume, now: datetime) -> bool:
    """Whether the kept ``volume`` may go: its ``delete_after`` has passed and no open work needs its branch, which
    nothing can change before this transaction ends."""
    if work_end(session=session, volume=volume, lock=True) is None:
        return False
    # A reopen and a second close may have come before the lock, with another date.
    session.refresh(volume)
    return volume.state == "kept" and volume.delete_after is not None and volume.delete_after <= now


def begin_delete(*, session: Session, volume_id: str, now: datetime) -> FactoryBranchVolume | None:
    """Give up a volume that is due (``delete_due``) and that nobody has. Nothing takes this back, so commit it before
    the ``delete_volume`` job is sent. ``None`` leaves the volume kept."""
    volume = session.get(FactoryBranchVolume, volume_id)
    if volume is None or not delete_due(session=session, volume=volume, now=now):
        return None
    return give_up(session=session, volume_id=volume_id, now=now)


def give_up(*, session: Session, volume_id: str, now: datetime) -> FactoryBranchVolume | None:
    """Give up a kept volume that nobody has, whatever its date, as one whose disk the controller no longer finds. The
    branch's next start gets a new, empty one. ``None`` when an agent got it since."""
    return _change(
        session=session, volume_id=volume_id, now=now,
        when=[FactoryBranchVolume.state == "kept", col(FactoryBranchVolume.handoff_phase).is_(None), _held_by("holder", None)],
        values={"state": "deleting"},
    )


def finish_delete(*, session: Session, volume_id: str, now: datetime) -> FactoryBranchVolume | None:
    """Record that the ``delete_volume`` job answered: the volume is gone."""
    return _change(session=session, volume_id=volume_id, now=now, when=[FactoryBranchVolume.state == "deleting"],
                   values={"state": "deleted"})


def _organization(session: Session) -> str:
    organization = organization_of(session=session)
    if organization is None:
        raise MissingTenantScopeError("only org mode keeps branch volumes")
    return organization


def _locked_item(*, session: Session, work_item_id: str) -> _Item | None:
    """The work item as it is now, which no other transaction can close or reopen before this one ends."""
    return _item(session=session, work_item_id=work_item_id, lock=True)


def _item(*, session: Session, work_item_id: str, lock: bool) -> _Item | None:
    query = select(
        FactoryWorkItemRow.state, FactoryWorkItemRow.owner_user_id, FactoryWorkItemRow.project_id, FactoryWorkItemRow.parts,
    ).where(FactoryWorkItemRow.id == work_item_id)
    found = session.exec(query.with_for_update(read=True) if lock else query).one_or_none()
    return None if found is None else _Item(*found)


def work_end(*, session: Session, volume: FactoryBranchVolume, lock: bool) -> WorkEnd | None:
    """Why no open work needs the branch of ``volume``, or None while some may. ``lock`` holds the answer until the
    transaction ends, which a read transaction can't do."""
    item = _item(session=session, work_item_id=volume.work_item_id, lock=lock)
    return _work_end(session=session, item=item, branch=volume.branch)


def _work_end(*, session: Session, item: _Item | None, branch: str) -> WorkEnd | None:
    """A deleted project leaves its work items open. A branch that parts name ends with the last of them, since a
    dropped part may be planned again on the same branch."""
    if item is None or session.get(Project, UUID(item.project_id)) is None:
        return "gone"
    if item.state in CLOSED_WORK_ITEM_STATES:
        return "closed"
    states = [part.state for part in map(Part.model_validate, item.parts) if part.branch == branch]
    return "parts_ended" if states and _FINISHED_PART_STATES.issuperset(states) else None


def _open_item(*, session: Session, work_item_id: str, owner_user_id: str, branch: str) -> _Item:
    item = _locked_item(session=session, work_item_id=work_item_id)
    if item is None or item.owner_user_id != owner_user_id:
        raise WorkItemNotFound
    if _work_end(session=session, item=item, branch=branch) is not None:
        raise WorkItemClosed
    return item


def _slot(slot: Slot, ids: AgentPodIds | None) -> dict[str, str | None]:
    return {f"{slot}_{field}": None if ids is None else getattr(ids, field) for field in AgentPodIds.model_fields}


def _held_by(slot: Slot, ids: AgentPodIds | None) -> sa.ColumnElement[bool]:
    """Whether the slot names exactly ``ids``, or nobody for None."""
    return sa.and_(*(
        getattr(FactoryBranchVolume, column).is_not_distinct_from(value) for column, value in _slot(slot, ids).items()
    ))


def _change(
    *, session: Session, volume_id: str, now: datetime, when: list[Any], values: dict[str, Any],
) -> FactoryBranchVolume | None:
    return session.scalars(
        sa.update(FactoryBranchVolume).where(col(FactoryBranchVolume.id) == volume_id, *when)
        .values(**values, updated_at=now).returning(FactoryBranchVolume),
        execution_options={"synchronize_session": False, "populate_existing": True},
    ).one_or_none()
