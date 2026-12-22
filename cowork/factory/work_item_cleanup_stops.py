"""Release a closed item's checkout after the writer selected in its confirmation actually stops."""

from contextlib import ExitStack
from datetime import datetime
from typing import Literal

from pydantic import AwareDatetime, BaseModel
from sqlalchemy import func
from sqlalchemy.sql.elements import ColumnElement
from sqlmodel import Session, col, select

from cowork.coding.control_errors import StateConflict
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import tenant_scope_required
from cowork.factory.dialect import json_type_of
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.lifecycle_receipt import CleanupStop, RequestedStop, read_receipt, stored_receipt
from cowork.factory.models import FactoryEventRow, FactorySessionRow, FactoryWorkItemRow
from cowork.factory.session_launches import LaunchSequenceError, launch_for_sequence
from cowork.factory.session_state import SessionProjection
from cowork.factory.work_item_lock import work_item_lock
from cowork.factory.write_path import read_transaction, write_transaction


class CleanupHolder(BaseModel):
    work_item_id: str
    session_id: str
    launch_seq: int
    harness: Literal["claude_code", "codex_tab", "codex_engine"]
    stopped_since: AwareDatetime


def _stale() -> LaunchSequenceError:
    return LaunchSequenceError(status_code=409, detail="closed work item or stopped writer changed")


def _require_generation(seq: int | None) -> int:
    if seq is None:
        raise LaunchSequenceError(status_code=428, detail="X-Cowork-Launch-Seq is required for a closed writer")
    return seq


def _cleanup_stops(*, item: FactoryWorkItemRow) -> dict[str, CleanupStop]:
    """The Stops whose stopped agent releases its folders to the item's cleanup."""
    return read_receipt(stored=item.lifecycle_receipt).cleanup_stops or {}


def _holds_granted_folders(db: Session, item: FactoryWorkItemRow, sid: str) -> bool:
    from cowork.factory.branch_worktrees import branch_leases

    grants = {(t["resource_id"], t["branch"], t.get("worktree_id")) for t in (item.cleanup_consent or {}).get("targets", [])}
    folders = read_receipt(stored=item.lifecycle_receipt).folders
    if folders is not None:
        grants.intersection_update(folders)
    leases = branch_leases(session=db, session_id=sid)
    return bool(leases) and all(
        e.lease.confirmed and e.folder.owner_user_id == item.owner_user_id and e.folder.removed_at is None
        and e.tree.holder_session_id == sid and e.tree.work_item_id == item.id
        and (e.tree.resource_id, e.tree.branch, e.folder.public_id) in grants for e in leases
    )


def selected_stop(db: Session, record: FactorySessionRow, *, item_id: str, seq: int | None,
                  operation_id: str | None = None) -> FactoryWorkItemRow:
    """Validate the confirmed selection even when this session has no checkout to retire."""
    generation = _require_generation(seq)
    item = db.get(FactoryWorkItemRow, item_id)
    receipt = read_receipt(stored=item.lifecycle_receipt if item else None)
    if (not item or item.owner_user_id != record.user_id or item.project_id != record.project_id
            or item.state not in {"done", "dropped"} or record.projection.get("work_item_id") not in (None, item_id)
            or receipt.operation_id != operation_id or receipt.launches.get(record.session_id) != generation):
        raise _stale()
    return item


def bind_attempt(item: FactoryWorkItemRow, record: FactorySessionRow, attempt_id: str) -> None:
    receipt = read_receipt(stored=item.lifecycle_receipt)
    grant = CleanupStop(launch_seq=receipt.launches[record.session_id], attempt_id=attempt_id)
    selected = RequestedStop(**grant.model_dump(), how=record.projection["stop_attempt"]["how"])
    receipt.requested_stops = {**receipt.requested_stops, record.session_id: selected}
    if item.cleanup_consent and record.projection["harness"] != "anton":
        receipt.cleanup_stops = {**(receipt.cleanup_stops or {}), record.session_id: grant}
    item.lifecycle_receipt = stored_receipt(receipt=receipt)


def _status(db: Session, item: FactoryWorkItemRow, sid: str) -> tuple[CleanupHolder | None, bool]:
    receipt = read_receipt(stored=item.lifecycle_receipt)
    stop = (receipt.cleanup_stops or {}).get(sid)
    if not stop or item.state not in {"done", "dropped"} or not item.cleanup_consent:
        return None, False
    record = db.get(FactorySessionRow, sid)
    if not record or record.user_id != item.owner_user_id or record.project_id != item.project_id:
        return None, False
    row = SessionProjection.model_validate(record.projection)
    if (row.launch_seq != stop.launch_seq or receipt.launches.get(sid) != row.launch_seq
            or row.work_item_id not in (None, item.id) or row.harness not in {"claude_code", "codex_tab", "codex_engine"}
            or not _holds_granted_folders(db, item, sid)):
        return None, False
    if row.stop_attempt and row.stop_attempt.id == stop.attempt_id:
        # Keep desktop's Stop-ready poll alive while the agent writes the note.
        return None, row.stop_attempt.phase not in {"typed_not_sent", "awaiting_confirmation"}
    if (row.state != "stopped" or row.background_tasks or row.recurring_crons
            or (row.harness == "codex_tab" and row.watch_level != "full")):
        return None, False
    event = db.exec(select(FactoryEventRow).where(
        FactoryEventRow.session_id == sid, FactoryEventRow.user_id == item.owner_user_id,
        FactoryEventRow.project_id == item.project_id, FactoryEventRow.kind == "stopped",
        FactoryEventRow.seq > row.launch_seq,
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    if (not event or event.data["attempt_id"] != stop.attempt_id or event.at != row.state_since
            or event.harness != row.harness):
        return None, False
    if item.pending_close:
        # The authenticated Stop is finished. Keep its release poll alive until the user
        # confirms the changed files, or Undo revokes the original receipt.
        return None, True
    return CleanupHolder(work_item_id=item.id, session_id=record.session_id, launch_seq=row.launch_seq,
                         harness=row.harness, stopped_since=row.state_since), False


def stopped_holders(db: Session, owner: str) -> tuple[list[CleanupHolder], bool]:
    items = db.exec(select(FactoryWorkItemRow).where(
        FactoryWorkItemRow.owner_user_id == owner, col(FactoryWorkItemRow.cleanup_consent).is_not(None),
        json_type_of(db, col(FactoryWorkItemRow.lifecycle_receipt), "cleanup_stops") == "object",
    ))
    holders = []
    pending = False
    for item in items:
        for sid in _cleanup_stops(item=item):
            holder, waiting = _status(db, item, sid)
            if holder:
                holders.append(holder)
            pending |= waiting
    return holders, pending


def release_stopped_writer(*, registered_store: str, owner: str, item_id: str, session_id: str,
                           seq: int | None, stopped_since: datetime) -> None:
    """Desktop has frozen this hosted process group. Park a sidecar engine under its own admission guard."""
    from cowork.factory.branch_worktrees import branch_operation_lock, release_in_transaction
    from cowork.factory.engine_branch_use import engine_transfer, park_idle_engine
    from cowork.factory.work_items import owned_work_item_id

    generation = _require_generation(seq)
    # The authenticated registration identifies the requesting window's store. All database and
    # shared lock operations below take their URI from this sidecar's configured local store.
    store = get_app_settings().database.uri
    if registered_store != store:
        raise _stale()

    def require_current_store() -> None:
        if tenant_scope_required() or owner != factory_owner_user_id() or store != get_app_settings().database.uri:
            raise _stale()

    def verify(db: Session, key: str) -> tuple[FactoryWorkItemRow, CleanupHolder]:
        item = db.get(FactoryWorkItemRow, key)
        if not item or item.owner_user_id != owner:
            raise _stale()
        if session_id not in _cleanup_stops(item=item):
            raise _stale()
        launch = launch_for_sequence(session=db, session_id=session_id, expected_seq=generation)
        holder, _ = _status(db, item, session_id)
        if (not holder or holder.launch_seq != generation or holder.stopped_since != stopped_since or not launch
                or launch.harness != holder.harness or launch.user_id != owner or launch.project_id != item.project_id):
            raise _stale()
        return item, holder

    # Only a persisted item owned by this account, with a matching stopped writer, may enter the
    # shared lock registry. A Reopen or a new turn can still win while this caller waits.
    require_current_store()
    with read_transaction(db_uri=store) as reader:
        key = owned_work_item_id(session=reader, owner_user_id=owner, work_item_id=item_id)
        if key is None:
            raise _stale()
        verify(reader, key)
    with ExitStack() as locks:
        require_current_store()
        locks.enter_context(work_item_lock(key))
        require_current_store()
        locks.enter_context(branch_operation_lock(db_uri=store, work_item_id=key))
        require_current_store()
        with read_transaction(db_uri=store) as reader:
            _, holder = verify(reader, key)
        engine = holder.session_id if holder.harness == "codex_engine" else None
        try:
            require_current_store()
            with engine_transfer(db_uri=store, session_id=engine):
                if engine:
                    park_idle_engine(db_uri=store, session_id=engine)
                require_current_store()
                with write_transaction(db_uri=store) as db:
                    require_current_store()
                    item, current = verify(db, key)
                    if not release_in_transaction(session=db, owner=owner, session_id=current.session_id):
                        raise _stale()
                    receipt = read_receipt(stored=item.lifecycle_receipt)
                    receipt.cleanup_stops = {
                        sid: stop for sid, stop in (receipt.cleanup_stops or {}).items() if sid != current.session_id
                    } or None
                    item.lifecycle_receipt = stored_receipt(receipt=receipt)
        except StateConflict as exc:
            # An admitted engine operation can outlive its stopped journal entry. Desktop retries
            # this temporary refusal while a stale item, launch or stopped receipt ends the poll.
            raise LaunchSequenceError(status_code=503, detail="stopped writer is still releasing its runtime") from exc
