"""Version-bound decisions on changes made outside the desktop window."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Literal

from sqlalchemy import inspect
from sqlalchemy.orm import aliased
from sqlmodel import Session, col, select

from cowork.factory.ask_answers import AskError
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.memory_versions import (
    _conflict, _disk_hash, _head, _publish, _slot_differs, _slot_disk, _slot_text, _store, _version, unversionable,
)
from cowork.factory.models import AskRow, MemorySlotVersion, PageBlobRow
from cowork.factory.watched_files import MANAGED_PROJECT_KEY, STANDARDS_KEY
from cowork.factory.write_path import startup_sessions, write_transaction
from cowork.models.project import Project

# History may be captured during desktop startup before a window or active Project is available.
_DEFERRED = "Outside edit awaiting a project"
# Private journal state in the ask row. Ask.memory_change serializes only its public fields.
_REVERT_PENDING = "pending_revert_at"


def memory_change_base(*, session: Session, external: MemorySlotVersion) -> MemorySlotVersion:
    key, slot = external.project_key, external.slot
    # A retried rule publication stages its replacement after the intervening external
    # revision. Older stores cleared the superseded stage's publish_from on retry.
    replacement = aliased(MemorySlotVersion)
    superseded = select(replacement.version).where(
        replacement.ask_id == MemorySlotVersion.ask_id,
        replacement.project_key == MemorySlotVersion.project_key, replacement.slot == MemorySlotVersion.slot,
        replacement.version > MemorySlotVersion.version,
        col(replacement.restored_from).is_not_distinct_from(MemorySlotVersion.restored_from),
    ).correlate(MemorySlotVersion).exists()
    latest_save = session.exec(select(MemorySlotVersion).where(
        MemorySlotVersion.project_key == key, MemorySlotVersion.slot == slot,
        MemorySlotVersion.version < external.version,
        MemorySlotVersion.actor["kind"].as_string() == "user",
        # A card's decision, or a standard's save, which no card carries. A save records its source: the imported
        # file's name, or ``standards.EDITED_SOURCE_NAME`` for text typed in Cowork. NULL is an outside edit.
        col(MemorySlotVersion.ask_id).is_not(None) | col(MemorySlotVersion.source_name).is_not(None),
        col(MemorySlotVersion.publish_from).is_(None), ~superseded,
    ).order_by(col(MemorySlotVersion.version).desc()).limit(1)).first()
    return latest_save or session.get_one(MemorySlotVersion, (key, slot, 1))


def open_external_version(*, session: Session, external: MemorySlotVersion) -> None:
    from cowork.factory.memory_change_asks import REMOVED_DEFERRED, REMOVED_SLOT, slot_removed, upsert_memory_change

    removed = slot_removed(external)
    captured = upsert_memory_change(session=session, external=external)
    if removed:
        external.summary = REMOVED_SLOT if captured else REMOVED_DEFERRED
    else:
        external.summary = "Outside edit" if captured else _DEFERRED
    session.add(external)


def _removed_project_changes(*, session: Session) -> list[str]:
    """A deleted project's card has no file left to keep or revert."""
    # Factory-only stores have no public project inventory.
    if not inspect(session.connection()).has_table(Project.__tablename__):
        return []
    cards = session.exec(select(AskRow.ask_id, AskRow.project_id).where(
        AskRow.kind == "memory_change", AskRow.state == "open", AskRow.memory_change["scope"].as_string() == "project",
    )).all()
    if not cards:
        return []
    projects = {str(project_id) for project_id in session.exec(select(Project.id).where(col(Project.org_id).is_(None)))}
    return [ask_id for ask_id, project_id in cards if project_id not in projects]


def recover_memory_change_asks(*, db_uri: str, include_legacy: bool = False) -> None:
    """Bind deferred captures after project selection, and withdraw a deleted project's cards.
    At upgrade, also consider existing external heads."""
    from cowork.factory.memory_change_asks import REMOVED_DEFERRED, rebind_compensated_change, withdraw_memory_change

    owner = factory_owner_user_id()
    if not owner:
        return
    newer = aliased(MemorySlotVersion)
    summary = col(MemorySlotVersion.summary).in_([_DEFERRED, REMOVED_DEFERRED])
    if include_legacy:
        summary = summary | col(MemorySlotVersion.summary).is_(None)
    candidates = select(MemorySlotVersion.project_key, MemorySlotVersion.slot, MemorySlotVersion.version).where(
        summary, MemorySlotVersion.version > 1, MemorySlotVersion.actor["kind"].as_string() == "external",
        ~select(newer.version).where(newer.project_key == MemorySlotVersion.project_key,
                                    newer.slot == MemorySlotVersion.slot,
                                    newer.version > MemorySlotVersion.version).exists(),
    )
    with startup_sessions(db_uri=db_uri) as (reader, writer):
        with reader.begin():
            orphaned = _removed_project_changes(session=reader)
            ids = reader.exec(candidates).all()
        for ask_id in orphaned:
            with writer.begin():
                row = writer.get_one(AskRow, ask_id)
                if row.state == "open":
                    withdraw_memory_change(session=writer, row=row, reason="Project removed")
        for key, slot, revision in ids:
            with writer.begin():
                head = _head(session=writer, key=key, slot=slot)
                if head and head.version == revision and head.summary in (None, _DEFERRED, REMOVED_DEFERRED):
                    if head.summary is None:
                        prior = writer.get_one(MemorySlotVersion, (key, slot, revision - 1))
                        if prior.summary and prior.summary.startswith("Superseded decision for "):
                            # Only a card already reviewing these bytes survives the compensation.
                            rebind_compensated_change(session=writer, owner=owner, recovered=head)
                            continue
                    open_external_version(session=writer, external=head)


def _slot_key(row: AskRow) -> str:
    scope = row.memory_change["scope"]
    if scope == "managed":
        return MANAGED_PROJECT_KEY
    if scope == "standards":
        return STANDARDS_KEY
    return row.project_id if scope == "project" else ""


def _capture_intervening(*, session: Session, head: MemorySlotVersion, body: bytes | None, at: datetime) -> None:
    _slot_text(body=body)
    _version(session=session, key=head.project_key, slot=head.slot, prior=head, body=body, at=at, outside_edit=True)


def stage_memory_change(
    *, session: Session, row: AskRow, decision: Literal["keep", "revert"], external_version_id: str, at: datetime,
) -> Literal["kept", "pending", "stale"]:
    """The caller commits a stale result too, so other views receive an edit detected by this click."""
    from cowork.factory.memory_change_asks import (
        REMOVED_KEPT, finish_memory_change, notify_memory_change_after_commit, slot_removed,
    )

    change = row.memory_change
    key, slot = _slot_key(row), change["slot"]
    if key == MANAGED_PROJECT_KEY and decision == "revert":
        raise _conflict("read_only_scope")
    pending = bool(change.get(_REVERT_PENDING))
    if pending and decision == "revert":
        if external_version_id == change["external_version_id"]:
            return "pending"
        raise _conflict("memory_publication_pending")
    head = _head(session=session, key=key, slot=slot)
    if head is None or head.publish_from is not None:
        raise _conflict("memory_publication_pending")
    try:
        body = _slot_disk(session=session, key=key, slot=slot)
        if _slot_differs(head=head, body=body):
            if pending:
                # The pending Revert may have reached the file. Its retry, the watcher or startup finishes it.
                raise _conflict("memory_publication_pending")
            _capture_intervening(session=session, head=head, body=body, at=at)
            return "stale"
    except AskError as error:
        # Cowork can't record or show these bytes, so Keep refuses them. A Revert still replaces them.
        if decision == "keep" or not unversionable(error):
            raise
    if (head.actor["kind"] != "external" or str(head.version) != external_version_id
            or change["external_version_id"] != external_version_id):
        return "stale"
    if decision == "keep":
        # A pending Revert whose restore never reached the file gives way to Keep.
        row.memory_change = {k: v for k, v in change.items() if k != _REVERT_PENDING}
        saved = _version(session=session, key=key, slot=slot, prior=head, body=body, at=at,
                         ask=row, restored_from=head.version)
        saved.summary = REMOVED_KEPT if slot_removed(head) else "Outside edit, kept by you"
        session.add(saved)
        finish_memory_change(session=session, row=row, decision="keep", at=at)
        return "kept"
    row.memory_change = {**change, _REVERT_PENDING: at.isoformat()}
    session.add(row)
    notify_memory_change_after_commit(session)
    return "pending"


def finish_pending_revert(*, session: Session, row: AskRow) -> bool:
    from cowork.factory.memory_change_asks import comparison_version, finish_memory_change, slot_removed

    change = row.memory_change
    if not (stamp := change.get(_REVERT_PENDING)):
        return row.state != "open" and row.decision == "revert"
    key, slot = _slot_key(row), change["slot"]
    head = _head(session=session, key=key, slot=slot)
    if head is None or head.publish_from is not None:
        raise _conflict("memory_publication_pending")
    at = datetime.fromisoformat(stamp)
    clear = {k: v for k, v in change.items() if k != _REVERT_PENDING}
    if head.actor["kind"] != "external" or str(head.version) != change["external_version_id"]:
        row.memory_change = clear
        session.add(row)
        return False
    base = comparison_version(session=session, row=row, external=head)
    restore = session.get_one(PageBlobRow, base.sha256).body
    # A removed file reads as no bytes. Its restore creates the file again.
    reviewed = _disk_hash(None) if slot_removed(head) else head.sha256
    store = _store(session=session, key=key)
    with store.version_writer(slot=store.slot_id(slot)):
        try:
            body = _slot_disk(session=session, key=key, slot=slot)
            if _disk_hash(body) not in (reviewed, base.sha256):
                _slot_text(body=body)
                row.memory_change = clear
                session.add(row)
                _capture_intervening(session=session, head=head, body=body, at=datetime.now(UTC))
                return False
            replace = False
        except AskError as error:
            if not unversionable(error):
                raise
            # Cowork can't record or show these bytes, so the Revert replaces them as they are.
            replace = True
        # A crash after the file write leaves the intent and the original external head. If the
        # exact restore bytes are already there, _publish only completes the database transaction.
        try:
            with session.begin_nested():
                # A restored standard keeps the source of the version it restores. A memory slot's is always None.
                restored = _version(session=session, key=key, slot=slot, prior=head, body=restore, at=at,
                                    ask=row, restored_from=base.version, publish_from=reviewed,
                                    source_name=base.source_name)
                if replace:
                    store.publish_version_bytes(slot=store.slot_id(slot), body=restore)
                _publish(session=session, head=restored, store=store)
        except AskError as error:
            if error.body.get("detail") != "memory_slot_changed":
                raise
            row.memory_change = clear
            session.add(row)
            intervening = _slot_disk(session=session, key=key, slot=slot)
            if _slot_differs(head=head, body=intervening):
                _capture_intervening(session=session, head=head, body=intervening, at=datetime.now(UTC))
            return False
        row.memory_change = clear
        finish_memory_change(session=session, row=row, decision="revert", at=at)
    return True


def publish_memory_revert(*, db_uri: str, ask_id: str) -> AskRow:
    try:
        with write_transaction(db_uri=db_uri) as db:
            row = db.get_one(AskRow, ask_id)
            finished = finish_pending_revert(session=db, row=row)
    except OSError as error:
        raise AskError(status_code=503, body={"detail": "memory_publication_failed"}) from error
    if not finished:
        from cowork.factory.memory_change_asks import stale_change

        raise stale_change()
    return row


def recover_pending_reverts(*, reader: Session, writer: Session) -> None:
    with reader.begin():
        pending = reader.exec(select(AskRow.ask_id).where(
            AskRow.kind == "memory_change", AskRow.state == "open",
            AskRow.memory_change[_REVERT_PENDING].as_string().is_not(None),
        )).all()
    for ask_id in pending:
        try:
            with writer.begin():
                finish_pending_revert(session=writer, row=writer.get_one(AskRow, ask_id))
        except (AskError, OSError) as error:
            logging.getLogger(__name__).warning(
                "Deferred pending outside memory revert", extra={"error_class": type(error).__name__},
            )
