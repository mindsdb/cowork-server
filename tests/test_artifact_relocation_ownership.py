"""Moving a task moves only the artifacts its creator owns (ENG-2961, D8)."""
from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest
from sqlmodel import Session, select

from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import ScopedSession, TenantScope
from cowork.db.session import get_engine
from cowork.models.conversation import Conversation
from cowork.models.project import Project
from cowork.models.task_object import TaskObject
from cowork.services import artifact_ownership as ownership
from cowork.services.task_objects import KIND_ARTIFACT, TaskObjectService
from test_artifact_ownership import (
    make_conversation,
    make_project,
    project_root,
    write_artifact,
)


def _engine():
    return get_engine(get_app_settings().database.uri)


def _index(conversation_id, project_id, slug):
    with Session(_engine()) as raw:
        raw.add(TaskObject(conversation_id=conversation_id, project_id=project_id, kind=KIND_ARTIFACT, ref=slug))
        raw.commit()


def _rows(conversation_id):
    with Session(_engine()) as raw:
        return {
            row.ref: row.project_id
            for row in raw.exec(select(TaskObject).where(TaskObject.conversation_id == conversation_id)).all()
        }


def _relocate(org_id, user_id, conversation_id, source_id, dest_id) -> int:
    with Session(_engine()) as raw:
        session = ScopedSession(raw, TenantScope(org_mode=True, org_id=org_id, user_id=user_id))
        conversation = session.get(Conversation, conversation_id)
        return TaskObjectService(session).relocate_to_project(
            conversation, session.get(Project, source_id), session.get(Project, dest_id)
        )


pytestmark = pytest.mark.usefixtures("cleanup_tmp_projects")


def test_relocation_moves_owned_artifacts_and_rekeys_their_owner(tmp_path):
    org_id, owner, other = str(uuid4()), str(uuid4()), str(uuid4())
    source, dest = make_project(tmp_path, org_id), make_project(tmp_path, org_id)
    conversation_id = make_conversation(source, owner)
    root = project_root(source)
    for slug in ("mine", "foreign", "orphan"):
        write_artifact(root.base, slug, conversation_id)
        _index(conversation_id, source.id, slug)
    with Session(_engine()) as raw:
        session = ScopedSession(raw, TenantScope(org_mode=True, org_id=org_id))
        ownership.record_artifact_owner(session, source.id, "mine", owner, action="create")
        ownership.record_artifact_owner(session, source.id, "foreign", other, action="create")

    moved = _relocate(org_id, owner, conversation_id, source.id, dest.id)

    assert moved == 1
    dest_root = project_root(dest)
    assert (dest_root.base / "mine").is_dir()
    assert (root.base / "foreign").is_dir()
    assert (root.base / "orphan").is_dir()
    rows = _rows(conversation_id)
    assert rows["mine"] == dest.id
    assert rows["foreign"] == source.id
    assert rows["orphan"] == source.id
    with Session(_engine()) as raw:
        session = ScopedSession(raw, TenantScope(org_mode=True, org_id=org_id, user_id=owner))
        assert ownership.resolve_artifact_owner(session, dest_root, "mine").owner_user_id == owner
        assert ownership.resolve_artifact_owner(session, root, "mine").unknown


def test_org_mode_reconcile_does_not_index_from_rewritten_provenance(tmp_path):
    org_id, owner = str(uuid4()), str(uuid4())
    source, dest = make_project(tmp_path, org_id), make_project(tmp_path, org_id)
    conversation_id = make_conversation(source, owner)
    root = project_root(source)
    # A co-member's folder whose provenance was rewritten to name this task.
    write_artifact(root.base, "planted", conversation_id)

    moved = _relocate(org_id, owner, conversation_id, source.id, dest.id)

    assert moved == 0
    assert (root.base / "planted").is_dir()
    assert _rows(conversation_id) == {}


def test_an_owner_row_at_the_destination_name_is_left_alone(tmp_path):
    """A row at the destination name may be a claim whose folder isn't made
    yet, never provably stale (ENG-4337): it stays, and the moved folder
    takes another name with its own owner."""
    org_id, owner, other = str(uuid4()), str(uuid4()), str(uuid4())
    source, dest = make_project(tmp_path, org_id), make_project(tmp_path, org_id)
    conversation_id = make_conversation(source, owner)
    root = project_root(source)
    write_artifact(root.base, "mine", conversation_id)
    _index(conversation_id, source.id, "mine")
    with Session(_engine()) as raw:
        session = ScopedSession(raw, TenantScope(org_mode=True, org_id=org_id))
        ownership.record_artifact_owner(session, source.id, "mine", owner, action="create")
        ownership.record_artifact_owner(session, dest.id, "mine", other, action="create")

    assert _relocate(org_id, owner, conversation_id, source.id, dest.id) == 1

    moved_slug = f"{str(conversation_id)[:8]}-mine"
    with Session(_engine()) as raw:
        session = ScopedSession(raw, TenantScope(org_mode=True, org_id=org_id, user_id=owner))
        assert ownership.resolve_artifact_owner(session, project_root(dest), moved_slug).owner_user_id == owner
        assert ownership.resolve_artifact_owner(session, project_root(dest), "mine").owner_user_id == other
