"""A failed owner rekey names the moved folder at its new address.

The destination already has a folder with the same name, so the moved folder
takes a prefixed slug there. The record's project and slug name that folder,
not the destination's unrelated original.
"""
from __future__ import annotations

import logging
from uuid import uuid4

import pytest
from sqlalchemy import event
from sqlalchemy.exc import OperationalError
from sqlmodel import Session

from cowork.db.scoped import ScopedSession, TenantScope
from cowork.models.shared_resource import SharedResourceAttribution
from cowork.services import artifact_ownership as ownership
from cowork.services import task_objects
from test_artifact_ownership import make_conversation, make_project, project_root, scoped, write_artifact
from test_artifact_relocation_ownership import _engine, _index, _relocate

pytestmark = pytest.mark.usefixtures("cleanup_tmp_projects")

DRIVER_TEXT = "server closed the connection unexpectedly"
OWNER_UPDATE = f"UPDATE {SharedResourceAttribution.__tablename__} "


def _task_with_a_colliding_artifact(*, tmp_path, slugs: tuple[str, ...]):
    """An org-mode task whose owned artifacts are indexed in ``slugs`` order.

    The destination already holds its own ``report`` folder.
    """
    org_id, owner = str(uuid4()), str(uuid4())
    source, dest = make_project(tmp_path, org_id), make_project(tmp_path, org_id)
    conversation_id = make_conversation(source, owner)
    for slug in slugs:
        write_artifact(project_root(source).base, slug, conversation_id)
        _index(conversation_id, source.id, slug)
        with scoped(org_id) as session:
            ownership.record_artifact_owner(session, source.id, slug, owner, action="create")
    write_artifact(project_root(dest).base, "report")
    return org_id, owner, source, dest, conversation_id


def test_a_database_failure_on_a_rekey_is_retried_and_the_folder_moves_with_its_owner(
    tmp_path, caplog, owned_logger
):
    """The owner record moves before the folder (ENG-4337); a failed update
    is retried once, so the folder never lands where nobody owns it."""
    org_id, owner, source, dest, conversation_id = _task_with_a_colliding_artifact(
        tmp_path=tmp_path, slugs=("report", "notes")
    )
    moved_slug = f"{str(conversation_id)[:8]}-report"
    owner_updates: list[str] = []

    def fail_the_first_owner_update(conn, cursor, statement, parameters, context, executemany):
        if statement.startswith(OWNER_UPDATE):
            owner_updates.append(str(parameters))
            if len(owner_updates) == 1:
                raise OperationalError(statement, parameters, Exception(DRIVER_TEXT))

    logged = owned_logger(task_objects.logger.name, level=logging.WARNING)
    event.listen(_engine(), "before_cursor_execute", fail_the_first_owner_update)
    try:
        moved = _relocate(org_id, owner, conversation_id, source.id, dest.id)
    finally:
        event.remove(_engine(), "before_cursor_execute", fail_the_first_owner_update)

    assert moved == 2
    assert len(owner_updates) == 3
    with Session(_engine()) as raw:
        session = ScopedSession(raw, TenantScope(org_mode=True, org_id=org_id, user_id=owner))
        assert ownership.resolve_artifact_owner(session, project_root(dest), moved_slug).owner_user_id == owner
        assert ownership.resolve_artifact_owner(session, project_root(dest), "notes").owner_user_id == owner
    assert DRIVER_TEXT not in logged.output()


def test_a_rekey_that_keeps_failing_leaves_the_folder_and_its_owner_in_place(tmp_path, monkeypatch, caplog):
    org_id, owner, source, dest, conversation_id = _task_with_a_colliding_artifact(tmp_path=tmp_path, slugs=("report",))

    def fail_the_rekey(*_a, **_k):
        raise RuntimeError("rekey failed")

    monkeypatch.setattr(ownership, "rekey_artifact_owner", fail_the_rekey)

    with caplog.at_level(logging.ERROR, logger=task_objects.logger.name):
        assert _relocate(org_id, owner, conversation_id, source.id, dest.id) == 0

    assert (project_root(source).base / "report").is_dir()
    assert not (project_root(dest).base / f"{str(conversation_id)[:8]}-report").exists()
    with Session(_engine()) as raw:
        session = ScopedSession(raw, TenantScope(org_mode=True, org_id=org_id, user_id=owner))
        assert ownership.resolve_artifact_owner(session, project_root(source), "report").owner_user_id == owner
    [record] = [r for r in caplog.records if r.name == task_objects.logger.name and r.levelno == logging.ERROR]
    assert str(source.id) in record.getMessage() and str(dest.id) in record.getMessage()


def _owner(org_id, owner, project, slug):
    with Session(_engine()) as raw:
        session = ScopedSession(raw, TenantScope(org_mode=True, org_id=org_id, user_id=owner))
        return ownership.resolve_artifact_owner(session, project_root(project), slug).owner_user_id


def test_a_failed_owner_move_keeps_every_earlier_row_moved(tmp_path, monkeypatch):
    """`report` moves with its row and owner; `notes`' owner move fails, and
    its rollback must not undo `report`'s committed retarget."""
    from test_artifact_relocation_ownership import _rows

    org_id, owner, source, dest, conversation_id = _task_with_a_colliding_artifact(
        tmp_path=tmp_path, slugs=("report", "notes")
    )
    real = ownership.rekey_artifact_owner

    def fails_for_notes(session, src, old_slug, *args, **kwargs):
        if old_slug == "notes":
            raise RuntimeError("database gone")
        return real(session, src, old_slug, *args, **kwargs)

    monkeypatch.setattr(ownership, "rekey_artifact_owner", fails_for_notes)
    assert _relocate(org_id, owner, conversation_id, source.id, dest.id) == 1

    moved_slug = f"{str(conversation_id)[:8]}-report"
    assert _rows(conversation_id) == {moved_slug: dest.id, "notes": source.id}
    assert (project_root(dest).base / moved_slug).is_dir() and (project_root(source).base / "notes").is_dir()
    assert _owner(org_id, owner, dest, moved_slug) == owner
    assert _owner(org_id, owner, source, "notes") == owner


def test_a_failed_folder_move_puts_the_owner_record_back(tmp_path, monkeypatch):
    org_id, owner, source, dest, conversation_id = _task_with_a_colliding_artifact(tmp_path=tmp_path, slugs=("notes",))

    def refuse(*_a, **_kw):
        raise PermissionError("read-only store")

    monkeypatch.setattr(task_objects.shutil, "move", refuse)
    assert _relocate(org_id, owner, conversation_id, source.id, dest.id) == 0

    assert (project_root(source).base / "notes").is_dir()
    assert _owner(org_id, owner, source, "notes") == owner
    assert _owner(org_id, owner, dest, "notes") is None


def test_a_move_never_nests_into_an_existing_folder(tmp_path, monkeypatch):
    """The destination slug must not exist: shutil.move would put the folder
    inside it. Refused, and the owner record goes back."""
    org_id, owner, source, dest, conversation_id = _task_with_a_colliding_artifact(tmp_path=tmp_path, slugs=("notes",))
    monkeypatch.setattr(task_objects.TaskObjectService, "_unique_slug", lambda *_a: "report")

    assert _relocate(org_id, owner, conversation_id, source.id, dest.id) == 0

    assert not (project_root(dest).base / "report" / "notes").exists()
    assert (project_root(source).base / "notes").is_dir()
    assert _owner(org_id, owner, source, "notes") == owner


def test_a_lost_owner_record_stops_the_move(tmp_path, monkeypatch, caplog):
    """The folder can't move and its owner record can't go back: the caller
    is stopped (a project delete must not go on) rather than skipping on."""
    org_id, owner, source, dest, conversation_id = _task_with_a_colliding_artifact(tmp_path=tmp_path, slugs=("notes",))
    real = ownership.rekey_artifact_owner
    calls = []

    def first_only(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            return real(*args, **kwargs)
        raise RuntimeError("database gone")

    def refuse(*_a, **_kw):
        raise PermissionError("read-only store")

    monkeypatch.setattr(ownership, "rekey_artifact_owner", first_only)
    monkeypatch.setattr(task_objects.shutil, "move", refuse)
    with caplog.at_level(logging.ERROR, logger=task_objects.logger.name), pytest.raises(task_objects.ArtifactOwnerLost):
        _relocate(org_id, owner, conversation_id, source.id, dest.id)
    assert (project_root(source).base / "notes").is_dir()
    # Loud and traceable: where the folder stayed, where its record sits, and whose it is.
    [lost] = [r for r in caplog.records if getattr(r, "event", None) == "artifact_owner_lost"]
    assert (lost.source_project_id, lost.source_slug, lost.dest_project_id, lost.dest_slug, lost.owner_user_id) == (
        str(source.id), "notes", str(dest.id), "notes", owner,
    )


def test_what_moved_before_a_lost_record_is_still_followed(tmp_path, monkeypatch):
    """`notes` moved; `report` lost its owner record: the moved folder's
    rows still follow it before the error reaches the caller."""
    org_id, owner, source, dest, conversation_id = _task_with_a_colliding_artifact(
        tmp_path=tmp_path, slugs=("notes", "report")
    )
    real_rekey, real_move = ownership.rekey_artifact_owner, task_objects.shutil.move
    followed = []
    real_follow = task_objects.TaskObjectService._follow_moved_folders

    def rekey(session, src, old_slug, *args, **kwargs):
        if old_slug.endswith("report") and src.project_id != str(source.id):
            raise RuntimeError("database gone")  # the undo
        return real_rekey(session, src, old_slug, *args, **kwargs)

    def move(src, dst):
        if src.endswith("report"):
            raise PermissionError("read-only store")
        return real_move(src, dst)

    def follow(self, source_, dest_, *, rekeys, moved_folders, conversation_id):
        followed.append(list(rekeys))
        return real_follow(self, source_, dest_, rekeys=rekeys, moved_folders=moved_folders,
                           conversation_id=conversation_id)

    monkeypatch.setattr(ownership, "rekey_artifact_owner", rekey)
    monkeypatch.setattr(task_objects.shutil, "move", move)
    monkeypatch.setattr(task_objects.TaskObjectService, "_follow_moved_folders", follow)
    with pytest.raises(task_objects.ArtifactOwnerLost):
        _relocate(org_id, owner, conversation_id, source.id, dest.id)

    assert followed == [[("notes", "notes")]]
    assert (project_root(dest).base / "notes").is_dir()



def test_a_claimed_slug_without_its_folder_is_never_the_destination(tmp_path):
    """A PUT's claim of `notes` in the destination whose folder isn't made
    yet: the moved folder takes another name, and the claim stays."""
    org_id, owner, source, dest, conversation_id = _task_with_a_colliding_artifact(tmp_path=tmp_path, slugs=("notes",))
    claimant = str(uuid4())
    with scoped(org_id) as session:
        ownership.record_artifact_owner(session, dest.id, "notes", claimant, action="create")

    assert _relocate(org_id, owner, conversation_id, source.id, dest.id) == 1

    moved_slug = f"{str(conversation_id)[:8]}-notes"
    assert (project_root(dest).base / moved_slug).is_dir() and not (project_root(dest).base / "notes").exists()
    assert _owner(org_id, owner, dest, moved_slug) == owner
    assert _owner(org_id, owner, dest, "notes") == claimant


def test_a_record_at_the_destination_refuses_the_move(tmp_path, monkeypatch):
    """Were the destination name to hold someone's record anyway, the owner
    record never moves over it: nothing moves, both records stay."""
    org_id, owner, source, dest, conversation_id = _task_with_a_colliding_artifact(tmp_path=tmp_path, slugs=("notes",))
    claimant = str(uuid4())
    with scoped(org_id) as session:
        ownership.record_artifact_owner(session, dest.id, "taken", claimant, action="create")
    monkeypatch.setattr(task_objects.TaskObjectService, "_unique_slug", lambda *_a: "taken")

    assert _relocate(org_id, owner, conversation_id, source.id, dest.id) == 0

    assert (project_root(source).base / "notes").is_dir() and not (project_root(dest).base / "taken").exists()
    assert _owner(org_id, owner, source, "notes") == owner
    assert _owner(org_id, owner, dest, "taken") == claimant
