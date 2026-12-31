"""The task index follows the artifact folder that actually moved."""
from __future__ import annotations

import errno
import json
from pathlib import Path
from uuid import uuid4

import pytest

from cowork.models.conversation import Conversation
from cowork.models.project import Project
from cowork.services import artifact_move, artifact_ownership, task_objects
from cowork.services.artifact_locations import Location, find_location, record_checked_folders
from cowork.services.artifact_sort_times import record_sort_times
from cowork.services.task_objects import TaskObjectService
from test_artifact_ownership import make_conversation, make_project, project_root, scoped, write_artifact
from test_artifact_relocation_ownership import _index, _relocate, _rows
from tests._artifact_rows import sort_times_of

pytestmark = pytest.mark.usefixtures("cleanup_tmp_projects")


@pytest.mark.parametrize("namesake", [False, True])
def test_a_second_move_leaves_a_refused_artifact_and_its_row_in_the_first_project(tmp_path, namesake):
    org, owner = str(uuid4()), str(uuid4())
    first, second, third = (make_project(tmp_path, org) for _ in range(3))
    task = make_conversation(first, owner)
    original = write_artifact(project_root(first).base, "report", task)
    _index(task, first.id, "report")
    with scoped(org) as session:
        artifact_ownership.record_artifact_owner(session, first.id, "report", owner, action="create")

    blocked = Path(second.path) / ".anton"
    blocked.write_text("occupied")
    assert _relocate(org, owner, task, first.id, second.id) == 0
    blocked.unlink()
    # The task still advanced to the second project, as in the move route.
    with scoped(org, owner) as session:
        conversation = session.get(Conversation, task)
        conversation.project_id = second.id
        session.add(conversation)
        session.commit()
        if namesake:
            write_artifact(project_root(second).base, "report", uuid4())
            artifact_ownership.record_artifact_owner(session, second.id, "report", owner, action="create")

    assert _relocate(org, owner, task, second.id, third.id) == 0
    assert _rows(task) == {"report": first.id}
    assert original.is_dir()
    if namesake:
        assert (project_root(second).base / "report").is_dir()
    assert not (project_root(third).base / "report").exists()


def _move_desktop(task, source, dest):
    with scoped(None) as session:
        return TaskObjectService(session).relocate_to_project(
            session.get(Conversation, task), session.get(Project, source.id), session.get(Project, dest.id),
        )


def test_desktop_discovery_ignores_linked_metadata_without_creating_a_destination(tmp_path):
    source, dest = make_project(tmp_path, None), make_project(tmp_path, None)
    task = make_conversation(source, None)
    elsewhere = write_artifact(tmp_path, "outside", task)
    linked = project_root(source).base / "report"
    linked.mkdir()
    (linked / "metadata.json").symlink_to(elsewhere / "metadata.json")
    assert _move_desktop(task, source, dest) == 0
    assert _rows(task) == {}
    assert linked.is_dir()
    assert not (Path(dest.path) / ".anton").exists()


def test_desktop_indexes_discovered_artifacts_only_after_a_successful_move(tmp_path, monkeypatch):
    source, dest = make_project(tmp_path, None), make_project(tmp_path, None)
    task = make_conversation(source, None)
    original = write_artifact(project_root(source).base, "report", task)
    blocked = Path(dest.path) / ".anton"
    blocked.write_text("occupied")
    assert _move_desktop(task, source, dest) == 0
    assert _rows(task) == {}
    blocked.unlink()

    def refused(**kwargs):
        raise artifact_move.FolderMoveRefused("destination changed")

    with monkeypatch.context() as patch:
        patch.setattr(task_objects, "move_pinned_folder", refused)
        assert _move_desktop(task, source, dest) == 0
    assert _rows(task) == {}
    assert original.is_dir()

    write_artifact(project_root(dest).base, "report", uuid4())
    assert _move_desktop(task, source, dest) == 1
    landed = f"{str(task)[:8]}-report"
    assert _rows(task) == {landed: dest.id}
    assert (project_root(dest).base / landed / "index.html").is_file()
    assert not original.exists()


def test_a_transient_verification_error_after_rename_moves_all_task_records(tmp_path, monkeypatch):
    org, owner = str(uuid4()), str(uuid4())
    source, dest = make_project(tmp_path, org), make_project(tmp_path, org)
    task = make_conversation(source, owner)
    original = write_artifact(project_root(source).base, "report", task)
    artifact_id = json.loads((original / "metadata.json").read_text())["id"]
    _index(task, source.id, "report")
    with scoped(org) as session:
        artifact_ownership.record_artifact_owner(session, source.id, "report", owner, action="create")
        record_checked_folders(session, artifact_id=artifact_id, folders=[Location(source.id, None, "report")])
        record_sort_times(session, project_id=source.id, times={"report": 1_000_100.0})

    landed = project_root(dest).base / "report"
    stat = artifact_move.dir_lstat
    failed = False

    def fail_once(folder, name):
        nonlocal failed
        if not failed and folder.path / name == landed and landed.is_dir():
            failed = True
            raise OSError(errno.EIO, "verification failed")
        return stat(folder, name)

    monkeypatch.setattr(artifact_move, "dir_lstat", fail_once)
    assert _relocate(org, owner, task, source.id, dest.id) == 1
    assert failed and landed.is_dir() and not original.exists()
    assert _rows(task) == {"report": dest.id}
    assert sort_times_of(org) == {(dest.id, None, "report"): 1_000_100.0}
    with scoped(org, owner) as session:
        assert artifact_ownership.resolve_artifact_owner(session, project_root(dest), "report").owner_user_id == owner
        assert artifact_ownership.resolve_artifact_owner(session, project_root(source), "report").unknown
        assert find_location(session, artifact_id).location == Location(dest.id, None, "report")
