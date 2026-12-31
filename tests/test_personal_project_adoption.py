"""A failed return must preserve a recipient's work and a queued return must recheck its target."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pytest
from sqlmodel import Session

from cowork.coding.project_models import RepositoryResource
from cowork.models.project import Project
from cowork.services import artifact_ownership, project_give_back
from cowork.services.artifact_move import FolderMoveRefused
from cowork.services.project_repositories import ProjectRepositoryService
from cowork.services.schedules import ScheduleService
from cowork.services.shared_resources import PROJECT
from cowork.services.task_objects import TaskObjectService
from test_private_projects import ALICE, BOB, CAROL, _access, _owned_artifact, _owner_of, _share, _svc, db  # noqa: F401


def _shared_project(engine):
    alice = _svc(engine, ALICE)
    source = alice.create_project("team-work")
    _share(engine, source, org=True)
    folder = _owned_artifact(engine, source, BOB, "chart")
    return alice, source, folder


@pytest.mark.parametrize("save", ["upload", "schedule", "repository", "default", "sharing"])
def test_failed_return_keeps_a_personal_project_the_recipient_has_used(db, monkeypatch, save):  # noqa: F811
    alice, source, folder = _shared_project(db)
    made = []

    def fail_move(self, source, dest, slug, **kwargs):
        made.append((dest.id, Path(dest.path)))
        # The recipient can see the committed project in another session.
        bob = _svc(db, BOB)
        project = bob.get_project(dest.id)
        if save == "schedule":
            ScheduleService(bob.session).create_schedule(
                title="Daily report", prompt="Report", cadence="daily", model="m",
                next_run_at=datetime.now(timezone.utc), project_id=dest.id,
            )
        elif save == "repository":
            ProjectRepositoryService(bob.session).add_resource(
                project, RepositoryResource(id="docs", name="Docs", source_url="https://github.com/example/docs.git")
            )
        elif save == "default":
            bob.set_default_project(dest.id)
        elif save == "sharing":
            _share(db, project, users=[CAROL])
        raise OSError("move failed")

    if save == "upload":
        remove_empty = project_give_back.dir_rmdir

        def finish_upload(root, name):
            # Finish after the checks, immediately before the empty-only removal.
            if made and root.path / name == made[0][1]:
                (root.path / name / "saved.txt").write_text("saved")
            remove_empty(root, name)

        monkeypatch.setattr(project_give_back, "dir_rmdir", finish_upload)
    monkeypatch.setattr(TaskObjectService, "give_back_artifact", fail_move)
    with pytest.raises(OSError, match="move failed"):
        project_give_back.give_back_artifact(alice, source, "chart", BOB, access=_access(alice))

    [(project_id, path)] = made
    assert (folder / "index.html").is_file() and _owner_of(db, source.id, "chart") == BOB
    with Session(db) as raw:
        project = raw.get(Project, project_id)
        assert project is not None and Path(project.path) == path and path.is_dir()
        if save == "upload":
            assert (path / "saved.txt").read_text() == "saved"
        elif save == "schedule":
            assert [s.title for s in project.schedules] == ["Daily report"]
        elif save == "repository":
            assert [r.resource_id for r in project.repositories] == ["docs"]
        elif save == "default":
            assert project.sharing_rows[0].is_default
        else:
            assert project.sharing_rows[0].allowed_user_ids == [CAROL]


@pytest.mark.parametrize("change", ["none", "rename", "delete", "share", "new-owner"])
def test_queued_return_rechecks_both_projects_and_the_artifact_owner(db, monkeypatch, change):  # noqa: F811
    alice, source, folder = _shared_project(db)
    access = _access(alice)
    dest = project_give_back.personal_project_for(alice, BOB, source, access=access)
    source_id, dest_id, path = source.id, dest.id, Path(dest.path)
    original = access.coordination_lock
    projects = []

    @contextmanager
    def wait(namespace, key):
        # The destination was found. Finish the other writer before the
        # waiting return acquires its project locks.
        if namespace == PROJECT:
            if not projects:
                bob = _svc(db, BOB)
                if change == "delete":
                    assert bob.delete_project(dest_id)
                elif change == "rename":
                    bob.update_project(dest_id, name="renamed")
                elif change == "share":
                    _share(db, dest, users=[CAROL])
                elif change == "new-owner":
                    root = artifact_ownership.project_root_source(source)
                    assert artifact_ownership.forget_artifact_owner(bob.session, root, "chart", actor_id=BOB)
                    assert artifact_ownership.record_artifact_owner(
                        _svc(db, CAROL).session, source_id, "chart", CAROL, action="create"
                    ) == CAROL
            projects.append(key)
        with original(namespace, key):
            yield

    monkeypatch.setattr(access, "coordination_lock", wait)
    if change == "none":
        result = project_give_back.give_back_artifact(alice, source, "chart", BOB, access=access)
        assert result.id == dest_id and not folder.exists()
        assert (path / ".anton/artifacts/chart/index.html").is_file()
        assert _owner_of(db, dest_id, "chart") == BOB
    else:
        with pytest.raises(FolderMoveRefused):
            project_give_back.give_back_artifact(alice, source, "chart", BOB, access=access)
        assert (folder / "index.html").is_file()
        assert _owner_of(db, source_id, "chart") == (CAROL if change == "new-owner" else BOB)
        assert _owner_of(db, dest_id, "chart") is None
        assert not (path / ".anton/artifacts/chart").exists()
        if change in {"delete", "rename"}:
            assert not path.exists()
    assert projects == sorted([str(source_id), str(dest_id)])


def test_a_stale_upload_inventory_cannot_recreate_a_removed_personal_project(db):  # noqa: F811
    alice, source, _ = _shared_project(db)
    dest = project_give_back.personal_project_for(alice, BOB, source, access=_access(alice))
    bob = _svc(db, BOB)
    stale = bob.get_project(dest.id)
    path = Path(stale.path)
    # Finish the removal between the inventory and the upload's self-heal.
    assert _svc(db, BOB).delete_project(dest.id)
    assert not path.exists()
    bob.ensure_dir_exists(stale)
    assert not path.exists()
