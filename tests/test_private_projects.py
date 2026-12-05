"""Private projects, shared like artifacts (ENG-4943).

In MindsHub mode a project is visible to its owner until they share it with
everyone at the org, teams or people. A project the caller can't see is not
found everywhere. Each person has their own General and their own selected
project, and someone else's work is given back, never deleted. Desktop, the
operator view and a personal partition keep seeing every project.

The service half runs against an engine of its own; the HTTP half calls the
app in MindsHub mode, as a browser does, with a fresh org per test.
"""
from __future__ import annotations

import errno
import json
import os
from datetime import datetime, timezone
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID, uuid4

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine, select

from _org_sharing import (
    ALICE,
    BOB,
    CAROL,
    MEMBER_BEARER,
    TEAM_ENG,
    TEAM_OPS,
    mindshub_sharing_answers,
)
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.personal_resources import ALL_PERSONAL_RESOURCES
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession, TenantScope
from cowork.models.conversation import Conversation
from cowork.models.project import Project
from cowork.models.project_access import ProjectAccess, ProjectSelection
from cowork.models.schedule import Schedule
from cowork.models.shared_resource import SharedResourceAttribution
from cowork.principal import Principal
from cowork.services import project_access
from cowork.services.shared_resources import SharedResourceAccess
from cowork.services.project_access import (
    ProjectViewer,
    stage_audience,
    visible_project_or_none,
)
from cowork.services.projects import (
    GENERAL_PROJECT,
    GENERAL_PROJECT_ID,
    OWN_GENERAL_PREFIX,
    ProjectNotFoundError,
    ProjectService,
)

ORG = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"


# ── service half ──────────────────────────────────────────────────────────


@pytest.fixture()
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path))
    get_app_settings.cache_clear()
    from sqlalchemy.pool import StaticPool

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    with Session(engine) as seed:
        seed.add(Project(id=GENERAL_PROJECT_ID, name=GENERAL_PROJECT, path=str(tmp_path / "projects" / "general")))
        seed.commit()
    yield engine
    get_app_settings.cache_clear()


def _scope(user: str | None) -> TenantScope:
    return TenantScope(org_mode=True, org_id=ORG, user_id=user)


def _svc(engine, user: str | None) -> ProjectService:
    return ProjectService(ScopedSession(Session(engine), _scope(user)))


def _access(svc: ProjectService) -> SharedResourceAccess:
    """The give-backs' lock holder: the service's own person, as the
    request's principal names them."""
    scope = svc.session.scope
    return SharedResourceAccess(svc.session, Principal(user_id=scope.user_id, org_id=scope.org_id))


def _share(engine, project: Project, *, org=False, teams=(), users=()) -> None:
    owner = _svc(engine, project.created_by)
    stage_audience(
        owner.session,
        owner.session.get(Project, project.id),
        owner_user_id=project.created_by,
        org_allowed=org,
        team_ids=teams,
        user_ids=users,
    )
    owner.session.commit()


@contextmanager
def _viewer_in_teams(user: str, teams, *, known=True):
    """The request's viewer, with MindsHub's answer for their teams already in."""
    token = project_access._bound_viewer.set(
        ProjectViewer(user_id=user, org_id=ORG, _team_ids=frozenset(teams), _teams_known=known)
    )
    try:
        yield
    finally:
        project_access._bound_viewer.reset(token)


def _names(svc: ProjectService) -> set[str]:
    return {p.name for p in svc.list_projects()}


def test_a_new_project_is_visible_only_to_its_creator(db):
    alice = _svc(db, ALICE)
    project = alice.create_project("plans")
    bob = _svc(db, BOB)

    assert "plans" in _names(alice)
    assert "plans" not in _names(bob)
    with pytest.raises(ProjectNotFoundError):
        bob.get_project(project.id)
    with pytest.raises(ProjectNotFoundError):
        bob.get_project_by_name("plans")
    assert bob.get_project_by_name_or_none("plans") is None
    assert bob.delete_project(project.id) is False  # same answer as nonexistent
    with pytest.raises(ProjectNotFoundError):
        bob.update_project(project.id, name="stolen")
    # No row was written: no row is private to the creator.
    with Session(db) as raw:
        assert raw.exec(select(ProjectAccess)).all() == []


def test_sharing_with_everyone_shows_it_to_every_member(db):
    project = _svc(db, ALICE).create_project("roadmap")
    _share(db, project, org=True)
    assert "roadmap" in _names(_svc(db, BOB))
    assert "roadmap" in _names(_svc(db, CAROL))


def test_sharing_with_a_person_shows_it_to_them_only(db):
    project = _svc(db, ALICE).create_project("roadmap")
    _share(db, project, users=[BOB])
    assert "roadmap" in _names(_svc(db, BOB))
    assert "roadmap" not in _names(_svc(db, CAROL))


def test_sharing_with_a_team_shows_it_to_its_members_once_their_teams_are_known(db):
    project = _svc(db, ALICE).create_project("roadmap")
    _share(db, project, teams=[TEAM_ENG])

    with _viewer_in_teams(BOB, [TEAM_ENG]):
        assert "roadmap" in _names(_svc(db, BOB))
    with _viewer_in_teams(CAROL, [TEAM_OPS]):
        assert "roadmap" not in _names(_svc(db, CAROL))
    # Teams unknown (MindsHub couldn't be asked): fails closed.
    with _viewer_in_teams(BOB, [], known=False):
        assert "roadmap" not in _names(_svc(db, BOB))
    assert "roadmap" not in _names(_svc(db, BOB))


def test_an_unshared_project_is_private_again(db):
    project = _svc(db, ALICE).create_project("roadmap")
    _share(db, project, org=True)
    _share(db, project)
    assert "roadmap" not in _names(_svc(db, BOB))


def test_background_work_and_other_modes_see_every_project(db, monkeypatch):
    _svc(db, ALICE).create_project("private-thing")
    # A scope with no person: background work in the org.
    assert "private-thing" in _names(_svc(db, None))
    # The operator view / desktop.
    assert "private-thing" in {p.name for p in ProjectService(ScopedSession(Session(db), LOCAL_SCOPE)).list_projects()}


def test_a_personal_partition_keeps_every_project_of_its_own(db):
    partition = "44e92829-e701-599b-88f9-69f5bf1165eb"
    scope = TenantScope(personal=True, org_id=partition, user_id=ALICE, personal_resources=ALL_PERSONAL_RESOURCES)
    svc = ProjectService(ScopedSession(Session(db), scope))
    created = svc.create_project("mine")
    assert svc.get_project(created.id).name == "mine"
    # Its General is the partition's, as before: no per-person General there.
    general = svc.ensure_default_for_caller()
    assert general.name == GENERAL_PROJECT
    with Session(db) as raw:
        assert raw.exec(select(ProjectAccess)).all() == []


def test_each_person_gets_their_own_private_general(db):
    alice, bob = _svc(db, ALICE), _svc(db, BOB)
    mine = alice.ensure_default_for_caller()
    theirs = bob.ensure_default_for_caller()

    assert mine.id != theirs.id
    assert mine.name.startswith(OWN_GENERAL_PREFIX) and theirs.name.startswith(OWN_GENERAL_PREFIX)
    assert mine.display_name == theirs.display_name == "General"
    assert alice.ensure_default_for_caller().id == mine.id  # idempotent
    assert alice.default_project_id() == mine.id
    assert mine.name not in _names(bob)
    assert Path(mine.path).is_dir()
    # Neither is renamed nor deleted.
    with pytest.raises(ValueError, match="General"):
        alice.update_project(mine.id, name="renamed")
    with pytest.raises(ValueError, match="General"):
        alice.delete_project(mine.id)


def test_a_second_own_general_is_refused_by_the_database(db):
    alice = _svc(db, ALICE)
    mine = alice.ensure_default_for_caller()
    with Session(db) as raw:
        extra = Project(name="extra", path="/nowhere", org_id=ORG, created_by=ALICE)
        raw.add(extra)
        raw.flush()
        raw.add(ProjectAccess(project_id=extra.id, org_id=ORG, owner_user_id=ALICE, is_default=True))
        with pytest.raises(sa.exc.IntegrityError):
            raw.commit()
    assert alice.own_default_or_none().id == mine.id


def test_the_orgs_general_stays_shared_with_everyone(db):
    org_general = _svc(db, None).ensure_general_for_scope()
    assert org_general.name == GENERAL_PROJECT
    for user in (ALICE, BOB):
        svc = _svc(db, user)
        assert GENERAL_PROJECT in _names(svc)
        audience = project_access.project_audience(svc.session, org_general)
        assert audience.org_allowed and audience.owner_user_id is None
    assert _svc(db, ALICE).is_immutable_default(org_general)


def test_display_names_may_repeat_across_owners(db):
    assert _svc(db, ALICE).create_project("Reports").display_name == "Reports"
    assert _svc(db, BOB).create_project("Reports").display_name == "Reports"
    # Folder names stay unique per org on disk.
    names = {p.name for p in _svc(db, None).list_projects()}
    assert {"Reports", "Reports-2"} <= names


def test_the_active_project_is_each_persons_own(db):
    shared = _svc(db, ALICE).create_project("shared")
    _share(db, shared, org=True)
    alice_own = _svc(db, ALICE).create_project("alice-own")
    _svc(db, ALICE).update_project(alice_own.id, is_active=True)
    _svc(db, BOB).update_project(shared.id, is_active=True)

    alice, bob = _svc(db, ALICE), _svc(db, BOB)
    assert project_access.selected_project_id(alice.session, default_id=None) == alice_own.id
    assert project_access.selected_project_id(bob.session, default_id=None) == shared.id
    # The org-wide flag is left alone.
    with Session(db) as raw:
        assert raw.get(Project, shared.id).is_active is False
        assert len(raw.exec(select(ProjectSelection)).all()) == 2
    # Clearing one's selection falls back to one's own General.
    _svc(db, BOB).update_project(shared.id, is_active=False)
    own = _svc(db, BOB).ensure_default_for_caller()
    assert project_access.selected_project_id(_svc(db, BOB).session, default_id=own.id) == own.id


def test_a_selection_of_a_project_no_longer_visible_falls_back_to_the_default(db):
    shared = _svc(db, ALICE).create_project("shared")
    _share(db, shared, org=True)
    _svc(db, BOB).update_project(shared.id, is_active=True)
    _share(db, shared)
    assert project_access.selected_project_id(_svc(db, BOB).session, default_id=None) is None


def test_conversations_and_schedules_cannot_target_an_invisible_project(db):
    from cowork.services.conversations import ConversationService
    from cowork.services.schedules import ScheduleService

    project = _svc(db, ALICE).create_project("private")
    bob = ScopedSession(Session(db), _scope(BOB))
    with pytest.raises(ValueError, match="not found"):
        ConversationService(bob).create_conversation(topic="x", project_id=project.id)
    own = ConversationService(bob).create_conversation(topic="mine", project_id=_svc(db, BOB).default_project_id())
    with pytest.raises(ValueError, match="not found"):
        ConversationService(bob).update_conversation(own.id, project_id=project.id)
    with pytest.raises(ValueError, match="not found"):
        ScheduleService(bob).create_schedule(
            title="t", prompt="p", cadence="daily", next_run_at=datetime.now(timezone.utc), model="m",
            project_id=project.id,
        )
    assert visible_project_or_none(bob, project.id) is None
    assert visible_project_or_none(ScopedSession(Session(db), _scope(ALICE)), project.id) is not None


# ── give-back ─────────────────────────────────────────────────────────────


def _artifact(project: Project, slug: str) -> Path:
    folder = Path(project.path) / ".anton" / "artifacts" / slug
    folder.mkdir(parents=True)
    (folder / "index.html").write_text("<html></html>")
    (folder / "metadata.json").write_text(json.dumps({"slug": slug, "name": slug, "type": "html-app"}))
    return folder


def _owned_artifact(engine, project: Project, owner: str, slug: str, conversation_id=None) -> Path:
    from cowork.services.artifact_ownership import record_artifact_owner
    from cowork.services.task_objects import TaskObjectService

    folder = _artifact(project, slug)
    session = ScopedSession(Session(engine), _scope(owner))
    record_artifact_owner(session, project.id, slug, owner, action="create")
    session.commit()
    if conversation_id is not None:
        TaskObjectService(session).index_artifact(conversation_id, project.id, slug)
    return folder


def _owner_of(engine, project_id, slug: str) -> str | None:
    from cowork.services.artifact_ownership import artifact_resource_key

    with Session(engine) as raw:
        row = raw.exec(
            select(SharedResourceAttribution).where(
                SharedResourceAttribution.resource_key == artifact_resource_key(project_id, slug)
            )
        ).first()
        return row.created_by_id if row is not None else None


def test_deleting_a_shared_project_gives_other_peoples_work_back(db):
    from cowork.services.conversations import ConversationService
    from cowork.services.project_give_back import delete_impact, give_back_for_delete

    alice = _svc(db, ALICE)
    project = alice.create_project("team-work")
    _share(db, project, org=True)
    bob_session = ScopedSession(Session(db), _scope(BOB))
    bob_conversation = ConversationService(bob_session).create_conversation(topic="bob", project_id=project.id)
    _owned_artifact(db, project, BOB, "bobs-chart", conversation_id=bob_conversation.id)
    _owned_artifact(db, project, BOB, "bobs-loose-chart")
    _owned_artifact(db, project, ALICE, "alices-chart")

    impact = delete_impact(alice, alice.get_project(project.id), ALICE).as_list()
    assert impact == [{"user_id": BOB, "conversations": 1, "artifacts": 2, "schedules": 0}]

    returned = give_back_for_delete(alice, alice.get_project(project.id), ALICE, access=_access(alice)).as_list()
    assert returned == [{"user_id": BOB, "conversations": 1, "artifacts": 2, "schedules": 0}]

    with Session(db) as raw:
        moved = raw.get(Conversation, bob_conversation.id)
        personal = raw.get(Project, moved.project_id)
    assert personal.display_name == "personal-team-work"
    assert personal.created_by == BOB
    assert personal.name not in _names(_svc(db, ALICE))
    assert personal.name in _names(_svc(db, BOB))
    for slug in ("bobs-chart", "bobs-loose-chart"):
        assert (Path(personal.path) / ".anton" / "artifacts" / slug).is_dir()
        assert not (Path(project.path) / ".anton" / "artifacts" / slug).exists()
        assert _owner_of(db, personal.id, slug) == BOB
    # Alice's own work stays, and goes with the project.
    assert (Path(project.path) / ".anton" / "artifacts" / "alices-chart").is_dir()
    assert alice.delete_project(project.id) is True
    with Session(db) as raw:
        assert raw.get(Conversation, bob_conversation.id) is not None


def test_a_second_give_back_reuses_the_persons_personal_project(db):
    from cowork.services.project_give_back import personal_project_for

    alice = _svc(db, ALICE)
    project = alice.create_project("team-work")
    first = personal_project_for(alice, BOB, project, access=_access(alice))
    again = personal_project_for(alice, BOB, project, access=_access(alice))
    carols = personal_project_for(alice, CAROL, project, access=_access(alice))
    assert first.id == again.id
    assert carols.id != first.id and carols.display_name == first.display_name
    assert first.name != carols.name  # folders stay unique per org


def test_giving_one_artifact_back_keeps_its_owner_record(db):
    from cowork.services.project_give_back import give_back_artifact

    alice = _svc(db, ALICE)
    project = alice.create_project("team-work")
    _share(db, project, org=True)
    _owned_artifact(db, project, BOB, "bobs-chart")

    dest = give_back_artifact(alice, project, "bobs-chart", BOB, access=_access(alice))

    assert dest.created_by == BOB and dest.display_name == "personal-team-work"
    assert (Path(dest.path) / ".anton" / "artifacts" / "bobs-chart" / "metadata.json").is_file()
    assert _owner_of(db, dest.id, "bobs-chart") == BOB
    assert _owner_of(db, project.id, "bobs-chart") is None
    with pytest.raises(FileNotFoundError):
        give_back_artifact(alice, project, "bobs-chart", BOB, access=_access(alice))


def test_unsharing_strands_conversations_that_the_next_listing_gives_back(db):
    from cowork.services.conversations import ConversationService
    from cowork.services.project_give_back import give_back_stranded, stranded_project_ids

    project = _svc(db, ALICE).create_project("team-work")
    _share(db, project, users=[BOB])
    conversation = ConversationService(ScopedSession(Session(db), _scope(BOB))).create_conversation(
        topic="bob", project_id=project.id
    )
    bob = _svc(db, BOB)
    assert stranded_project_ids(bob, {p.id for p in bob.list_projects()}) == set()

    _share(db, project)
    bob = _svc(db, BOB)
    stranded = stranded_project_ids(bob, {p.id for p in bob.list_projects()})
    assert stranded == {project.id}
    assert give_back_stranded(bob, stranded, access=_access(bob)) == 1
    with Session(db) as raw:
        moved_to = raw.get(Project, raw.get(Conversation, conversation.id).project_id)
    assert moved_to.display_name == "personal-team-work" and moved_to.created_by == BOB
    bob = _svc(db, BOB)
    assert stranded_project_ids(bob, {p.id for p in bob.list_projects()}) == set()


def test_leaving_a_project_gives_back_schedules_too_and_stops_running_turns(db, monkeypatch):
    from cowork.models.schedule import Schedule
    from cowork.services import conversations as conversations_module
    from cowork.services.conversations import ConversationService
    from cowork.services.project_give_back import give_back_stranded, stranded_project_ids

    project = _svc(db, ALICE).create_project("team-work")
    project_id = project.id
    _share(db, project, users=[BOB, CAROL])
    conversation = ConversationService(ScopedSession(Session(db), _scope(BOB))).create_conversation(
        topic="bob", project_id=project_id
    )
    with Session(db) as raw:
        for user in (BOB, CAROL):
            raw.add(Schedule(
                title=user, prompt="hi", cadence="daily", next_run_at=datetime.now(timezone.utc),
                project_id=project_id, model="m", org_id=ORG, created_by=user,
            ))
        raw.commit()
    stopped: list = []
    monkeypatch.setattr(conversations_module, "_discard_conversation_streams", stopped.append)

    _share(db, project)
    # Carol has only a schedule there: her listing still finds it.
    for user in (BOB, CAROL):
        svc = _svc(db, user)
        give_back_stranded(svc, stranded_project_ids(svc, {p.id for p in svc.list_projects()}), access=_access(svc))

    assert stopped == [conversation.id]
    with Session(db) as raw:
        for schedule in raw.exec(select(Schedule)).all():
            moved_to = raw.get(Project, schedule.project_id)
            assert moved_to.display_name == "personal-team-work"
            assert moved_to.created_by == schedule.created_by


def test_an_outage_never_gives_back_work_in_a_team_project(db):
    from cowork.services.conversations import ConversationService
    from cowork.services.project_give_back import stranded_project_ids

    project = _svc(db, ALICE).create_project("team-work")
    _share(db, project, teams=[TEAM_ENG])
    with _viewer_in_teams(BOB, [TEAM_ENG]):
        ConversationService(ScopedSession(Session(db), _scope(BOB))).create_conversation(
            topic="bob", project_id=project.id
        )
    with _viewer_in_teams(BOB, [], known=False):
        bob = _svc(db, BOB)
        assert stranded_project_ids(bob, {p.id for p in bob.list_projects()}) == set()
    with _viewer_in_teams(BOB, [TEAM_OPS]):
        bob = _svc(db, BOB)
        assert stranded_project_ids(bob, {p.id for p in bob.list_projects()}) == {project.id}


def test_lost_access_is_known_only_once_the_persons_teams_are(db):
    from cowork.services.project_access import has_lost_access

    project = _svc(db, ALICE).create_project("team-work")
    _share(db, project, teams=[TEAM_ENG])
    with _viewer_in_teams(BOB, [], known=False):
        assert has_lost_access(_svc(db, BOB).session, project.id) is False
    with _viewer_in_teams(BOB, [TEAM_OPS]):
        assert has_lost_access(_svc(db, BOB).session, project.id) is True
    with _viewer_in_teams(BOB, [TEAM_ENG]):
        assert has_lost_access(_svc(db, BOB).session, project.id) is False
    _share(db, project)
    # Not shared at all: lost, whatever MindsHub says.
    with _viewer_in_teams(BOB, [], known=False):
        assert has_lost_access(_svc(db, BOB).session, project.id) is True
    assert has_lost_access(_svc(db, ALICE).session, project.id) is False


def test_background_work_reaches_a_team_project_its_person_set_it_up_in(db):
    from cowork.services.conversations import ConversationService
    from cowork.services.project_access import acting_for_standing_work

    shared = _svc(db, ALICE).create_project("team-work")
    _share(db, shared, teams=[TEAM_ENG])
    shared_id = shared.id
    private_id = _svc(db, ALICE).create_project("mine").id
    bob = ScopedSession(Session(db), _scope(BOB))
    # No request, so no teams: a scheduled run in the team project still opens.
    with acting_for_standing_work(bob.scope, shared_id):
        ConversationService(bob).create_conversation(topic="run", project_id=shared_id)
    # Only for the project it was set up in, and never a private one.
    with acting_for_standing_work(bob.scope, private_id), pytest.raises(ValueError):
        ConversationService(bob).create_conversation(topic="run", project_id=private_id)
    with acting_for_standing_work(bob.scope, private_id), pytest.raises(ValueError):
        ConversationService(bob).create_conversation(topic="run", project_id=shared_id)


def test_deleting_gives_other_peoples_schedules_back(db):
    from cowork.models.schedule import Schedule
    from cowork.services.project_give_back import delete_impact, give_back_for_delete

    project = _svc(db, ALICE).create_project("team-work")
    _share(db, project, org=True)
    with Session(db) as raw:
        raw.add(Schedule(
            title="Bob's", prompt="hi", cadence="daily", next_run_at=datetime.now(timezone.utc),
            project_id=project.id, model="m", org_id=ORG, created_by=BOB,
        ))
        raw.commit()
    alice = _svc(db, ALICE)
    assert delete_impact(alice, project, ALICE).as_list() == [
        {"user_id": BOB, "conversations": 0, "artifacts": 0, "schedules": 1}
    ]
    give_back_for_delete(alice, alice.get_project(project.id), ALICE, access=_access(alice))
    with Session(db) as raw:
        schedule = raw.exec(select(Schedule)).one()
        assert raw.get(Project, schedule.project_id).display_name == "personal-team-work"


def test_another_persons_private_project_memory_is_not_listed(db):
    from cowork.services.memory import MemoryService

    # Keep the service: an object read after its session is collected can't
    # load its expired attributes.
    alice = _svc(db, ALICE)
    project = alice.create_project("secret")
    listed = MemoryService(ScopedSession(Session(db), _scope(BOB))).list_memory_sync()
    assert str(project.id) not in {str(item.project_id) for item in listed if getattr(item, "project_id", None)}


# ── migration backfill ────────────────────────────────────────────────────


def test_the_migration_backfills_every_org_projects_audience(tmp_path, monkeypatch):
    import importlib

    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    from cowork.services.artifact_ownership import artifact_resource_key
    from cowork.services.shared_resources import ARTIFACT

    migration = importlib.import_module("cowork.db.alembic.versions.d8e4a1f6c2b9_private_projects")
    engine = create_engine(f"sqlite:///{tmp_path / 'backfill.db'}")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as raw:
        general = Project(name=GENERAL_PROJECT, path="/g", org_id=ORG, created_by=ALICE)
        solo = Project(name="solo", path="/s", org_id=ORG, created_by=ALICE)
        chatted = Project(name="chatted", path="/c", org_id=ORG, created_by=ALICE)
        artifacted = Project(name="artifacted", path="/a", org_id=ORG, created_by=ALICE)
        orphan = Project(name="orphan", path="/o", org_id=ORG, created_by=None)
        desktop = Project(name="desktop", path="/d", org_id=None, created_by=None)
        kept = Project(name="kept", path="/k", org_id=ORG, created_by=ALICE)
        scheduled = Project(name="scheduled", path="/sc", org_id=ORG, created_by=ALICE)
        everything = [general, solo, chatted, artifacted, orphan, desktop, kept, scheduled]
        # The org's selected project is `chatted`.
        for project in everything:
            project.is_active = project is chatted
        raw.add_all(everything)
        raw.flush()
        raw.add_all([
            Conversation(topic="mine", project_id=solo.id, org_id=ORG, created_by=ALICE),
            Conversation(topic="bobs", project_id=chatted.id, org_id=ORG, created_by=BOB),
            SharedResourceAttribution(
                org_id=ORG, resource_kind=ARTIFACT,
                resource_key=artifact_resource_key(artifacted.id, "chart"), created_by_id=CAROL,
            ),
            ProjectAccess(project_id=kept.id, org_id=ORG, owner_user_id=ALICE, allowed_user_ids=[BOB]),
            Schedule(
                title="Bob's", prompt="hi", cadence="daily", next_run_at=datetime.now(timezone.utc),
                project_id=scheduled.id, model="m", org_id=ORG, created_by=BOB,
            ),
        ])
        raw.commit()
        ids = {p.name: p.id for p in everything}

    with engine.begin() as connection:
        monkeypatch.setattr(migration, "op", Operations(MigrationContext.configure(connection)))
        migration.upgrade()
        migration.upgrade()  # idempotent

    with Session(engine) as raw:
        rows = {row.project_id: row for row in raw.exec(select(ProjectAccess)).all()}
    def shape(name):
        row = rows[ids[name]]
        return (row.owner_user_id, row.org_allowed, row.shared_notice)

    assert shape("general") == (None, True, False)
    assert shape("solo") == (ALICE, False, False)
    assert shape("chatted") == (ALICE, True, True)
    assert shape("artifacted") == (ALICE, True, True)
    assert shape("orphan") == (None, True, False)
    # A schedule of someone else's is their work there too.
    assert shape("scheduled") == (ALICE, True, True)
    assert rows[ids["kept"]].allowed_user_ids == [BOB] and not rows[ids["kept"]].org_allowed
    assert ids["desktop"] not in rows
    assert len(rows) == 7
    # Both people who worked in the org keep its selected project, which is
    # shared with everyone now.
    with Session(engine) as raw:
        selected = {(row.user_id, row.project_id) for row in raw.exec(select(ProjectSelection)).all()}
    assert selected == {(ALICE, ids["chatted"]), (BOB, ids["chatted"])}

    with engine.begin() as connection:
        monkeypatch.setattr(migration, "op", Operations(MigrationContext.configure(connection)))
        migration.downgrade()
        assert "project_access" not in sa.inspect(connection).get_table_names()
        assert "project_selections" not in sa.inspect(connection).get_table_names()
        assert "owner_only" not in {c["name"] for c in sa.inspect(connection).get_columns("artifact_owner_choices")}
        migration.upgrade()
        assert "owner_only" in {c["name"] for c in sa.inspect(connection).get_columns("artifact_owner_choices")}
    engine.dispose()


# ── HTTP half ─────────────────────────────────────────────────────────────


@pytest.fixture()
def client() -> Iterator[TestClient]:
    saved = {k: os.environ.get(k) for k in ("COWORK_TENANCY_MODE", "COWORK_IDENTITY_ENFORCE")}
    os.environ["COWORK_TENANCY_MODE"] = "org"
    os.environ["COWORK_IDENTITY_ENFORCE"] = "enforce"
    get_app_settings.cache_clear()
    try:
        from cowork.server import create_app

        # No `with`: the lifespan's boot migrations would collide with the
        # schema conftest already built.
        test_client = TestClient(create_app())
        try:
            yield test_client
        finally:
            test_client.close()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        get_app_settings.cache_clear()


@pytest.fixture()
def org() -> str:
    return str(uuid4())


ADMIN = "e5555555-5555-4555-8555-555555555555"


def _h(org: str, user: str, *, admin: bool = False) -> dict[str, str]:
    headers = {
        "X-User-Id": user,
        "X-Organization-Id": org,
        "Authorization": f"Bearer {MEMBER_BEARER}",
    }
    if admin:
        headers["X-User-Roles"] = "manage-organization"
    return headers


def _engine():
    from cowork.db.session import get_engine

    return get_engine(get_app_settings().database.uri)


def _create(client, org: str, user: str, name: str | None = None) -> dict:
    res = client.post("/api/v1/projects/", json={"name": name or f"p-{uuid4().hex[:6]}"}, headers=_h(org, user))
    assert res.status_code == 201, res.text
    return res.json()


def _listed(client, org: str, user: str, **kwargs) -> list[dict]:
    res = client.get("/api/v1/projects/", headers=_h(org, user, **kwargs))
    assert res.status_code == 200, res.text
    return res.json()


def _share_row(org: str, project_id: str, owner: str, **audience) -> None:
    with Session(_engine()) as raw:
        row = raw.exec(select(ProjectAccess).where(ProjectAccess.project_id == UUID(project_id))).first()
        row = row or ProjectAccess(project_id=UUID(project_id), org_id=org, owner_user_id=owner)
        row.org_allowed = audience.get("everyone", False)
        row.allowed_team_ids = list(audience.get("teams", ()))
        row.allowed_user_ids = list(audience.get("users", ()))
        row.shared_notice = audience.get("notice", False)
        raw.add(row)
        raw.commit()


def test_the_listing_carries_access_display_label_and_the_own_general(client, org):
    created = _create(client, org, ALICE, "Plans")
    listed = {p["id"]: p for p in _listed(client, org, ALICE)}

    mine = listed[created["id"]]
    assert mine["access"] == {
        "mode": "private",
        "owner_user_id": ALICE,
        "is_owner": True,
        "org_allowed": False,
        "allowed_team_ids": [],
        "allowed_user_ids": [],
        "shared_notice": False,
    }
    assert mine["display_label"] == "Plans"
    assert mine["is_default"] is False
    assert mine["capabilities"]["canShare"] is True
    own = [p for p in listed.values() if p["is_default"]]
    assert len(own) == 1 and own[0]["display_label"] == "General"
    assert own[0]["capabilities"]["canShare"] is False
    assert own[0]["capabilities"]["canDelete"] is False
    # With nothing selected, the person's own General is their active project.
    assert own[0]["is_active"] is True
    assert created["access"]["mode"] == "private"


def test_an_org_wide_project_reads_as_its_name_and_hides_its_audience_from_others(client, org):
    """ENG-5106: an org-wide project reads as its own name, with no `org-`
    prefix; `access` says it is shared with everyone."""
    created = _create(client, org, ALICE, "Roadmap")
    _share_row(org, created["id"], ALICE, everyone=True, users=[CAROL], notice=True)

    alices = {p["id"]: p for p in _listed(client, org, ALICE)}[created["id"]]
    bobs = {p["id"]: p for p in _listed(client, org, BOB)}[created["id"]]
    assert alices["display_label"] == bobs["display_label"] == "Roadmap"
    assert bobs["access"]["mode"] == "org"
    assert alices["access"]["allowed_user_ids"] == [CAROL]
    assert alices["access"]["shared_notice"] is True
    assert bobs["access"] == {
        "mode": "org",
        "owner_user_id": ALICE,
        "is_owner": False,
        "org_allowed": True,
        "allowed_team_ids": [],
        "allowed_user_ids": [],
        "shared_notice": False,
    }
    assert bobs["capabilities"]["canShare"] is False


def test_an_invisible_project_is_not_found_on_every_route(client, org):
    created = _create(client, org, ALICE)
    pid = created["id"]
    bob = _h(org, BOB)
    admin = _h(org, ADMIN, admin=True)

    assert pid not in {p["id"] for p in _listed(client, org, BOB)}
    # Org admins get no extra read access.
    assert pid not in {p["id"] for p in _listed(client, org, ADMIN, admin=True)}
    for method, path, body in (
        ("GET", f"/api/v1/projects/{pid}/sharing", None),
        ("PATCH", f"/api/v1/projects/{pid}", {"name": "stolen"}),
        ("PATCH", f"/api/v1/projects/{pid}", {"isActive": True}),
        ("DELETE", f"/api/v1/projects/{pid}", None),
        ("GET", f"/api/v1/projects/{pid}/delete-impact", None),
        ("POST", f"/api/v1/projects/{pid}/sharing/notice/dismiss", None),
        ("GET", f"/api/v1/projects/{created['name']}/files", None),
        ("GET", f"/api/v1/artifacts/?project_id={pid}", None),
    ):
        for headers in (bob, admin):
            res = client.request(method, path, json=body, headers=headers)
            assert res.status_code == 404, (method, path, res.status_code, res.text)
    res = client.post("/api/v1/conversations/", json={"topic": "x", "projectId": pid}, headers=bob)
    assert res.status_code == 404, res.text
    own = client.post("/api/v1/conversations/", json={"topic": "mine"}, headers=bob)
    assert own.status_code == 201, own.text
    moved = client.post(f"/api/v1/conversations/{own.json()['id']}/move", json={"projectId": pid}, headers=bob)
    assert moved.status_code == 404, moved.text
    # The project and its owner's view are untouched.
    assert pid in {p["id"] for p in _listed(client, org, ALICE)}


def test_a_team_share_reaches_the_team_through_mindshub(client, org, monkeypatch):
    created = _create(client, org, ALICE)
    _share_row(org, created["id"], ALICE, teams=[TEAM_ENG])

    mindshub_sharing_answers(monkeypatch, teams=(TEAM_ENG,))
    assert created["id"] in {p["id"] for p in _listed(client, org, BOB)}
    mindshub_sharing_answers(monkeypatch, teams=(TEAM_OPS,))
    assert created["id"] not in {p["id"] for p in _listed(client, org, CAROL)}


def test_only_the_owner_reads_and_changes_the_sharing(client, org, monkeypatch):
    mindshub_sharing_answers(monkeypatch, teams=(TEAM_ENG,), permissions=("artifacts.share_org",))
    created = _create(client, org, ALICE)
    pid = created["id"]
    _share_row(org, pid, ALICE, users=[BOB])

    seen = client.get(f"/api/v1/projects/{pid}/sharing", headers=_h(org, BOB))
    assert seen.status_code == 200, seen.text
    assert seen.json()["capabilities"] == {"canShare": False}
    assert seen.json()["access"]["allowed_user_ids"] == []
    refused = client.put(f"/api/v1/projects/{pid}/sharing", json={"org_allowed": True}, headers=_h(org, BOB))
    assert refused.status_code == 403, refused.text
    dismiss = client.post(f"/api/v1/projects/{pid}/sharing/notice/dismiss", headers=_h(org, BOB))
    assert dismiss.status_code == 403, dismiss.text

    saved = client.put(
        f"/api/v1/projects/{pid}/sharing",
        json={"orgAllowed": False, "allowedTeamIds": [TEAM_ENG], "allowedUserIds": [CAROL.upper()]},
        headers=_h(org, ALICE),
    )
    assert saved.status_code == 200, saved.text
    assert saved.json() == {
        "access": {
            "mode": "specific",
            "owner_user_id": ALICE,
            "is_owner": True,
            "org_allowed": False,
            "allowed_team_ids": [TEAM_ENG],
            "allowed_user_ids": [CAROL],
            "shared_notice": False,
        },
        "capabilities": {"canShare": True},
    }
    # Bob was dropped, and isn't in the team: he no longer sees it.
    mindshub_sharing_answers(monkeypatch, teams=(TEAM_OPS,))
    assert pid not in {p["id"] for p in _listed(client, org, BOB)}


def test_sharing_with_everyone_takes_the_share_org_permission(client, org, monkeypatch):
    created = _create(client, org, ALICE)
    pid = created["id"]
    mindshub_sharing_answers(monkeypatch, permissions=())
    refused = client.put(f"/api/v1/projects/{pid}/sharing", json={"org_allowed": True}, headers=_h(org, ALICE))
    assert refused.status_code == 403, refused.text
    assert refused.json()["code"] == "share_org_required"

    mindshub_sharing_answers(monkeypatch, permissions=("artifacts.share_org",))
    saved = client.put(f"/api/v1/projects/{pid}/sharing", json={"org_allowed": True}, headers=_h(org, ALICE))
    assert saved.status_code == 200, saved.text
    assert saved.json()["access"]["mode"] == "org"
    assert pid in {p["id"] for p in _listed(client, org, BOB)}


def test_sharing_refuses_people_outside_the_org_and_foreign_teams(client, org, monkeypatch):
    pid = _create(client, org, ALICE)["id"]
    mindshub_sharing_answers(monkeypatch, teams=(TEAM_ENG,), members=(ALICE, BOB))
    outsider = client.put(f"/api/v1/projects/{pid}/sharing", json={"allowed_user_ids": [CAROL]}, headers=_h(org, ALICE))
    assert outsider.status_code == 400, outsider.text
    foreign = client.put(f"/api/v1/projects/{pid}/sharing", json={"allowed_team_ids": [TEAM_OPS]}, headers=_h(org, ALICE))
    assert foreign.status_code == 400, foreign.text
    malformed = client.put(f"/api/v1/projects/{pid}/sharing", json={"allowed_user_ids": ["nope"]}, headers=_h(org, ALICE))
    assert malformed.status_code == 400, malformed.text


def test_the_generals_sharing_cannot_change(client, org, monkeypatch):
    mindshub_sharing_answers(monkeypatch, permissions=("artifacts.share_org",))
    own = next(p for p in _listed(client, org, ALICE) if p["is_default"])
    res = client.put(f"/api/v1/projects/{own['id']}/sharing", json={"org_allowed": True}, headers=_h(org, ALICE))
    assert res.status_code == 403, res.text


def test_the_owner_dismisses_the_migrations_notice(client, org):
    pid = _create(client, org, ALICE)["id"]
    _share_row(org, pid, ALICE, everyone=True, notice=True)
    res = client.post(f"/api/v1/projects/{pid}/sharing/notice/dismiss", headers=_h(org, ALICE))
    assert res.status_code == 204, res.text
    listed = {p["id"]: p for p in _listed(client, org, ALICE)}[pid]
    assert listed["access"]["shared_notice"] is False
    assert listed["access"]["org_allowed"] is True


def test_selecting_a_project_changes_only_ones_own_selection(client, org):
    pid = _create(client, org, ALICE)["id"]
    _share_row(org, pid, ALICE, everyone=True)
    picked = client.patch(f"/api/v1/projects/{pid}", json={"isActive": True}, headers=_h(org, BOB))
    assert picked.status_code == 200, picked.text
    assert picked.json()["is_active"] is True

    bobs = {p["id"]: p["is_active"] for p in _listed(client, org, BOB)}
    alices = {p["id"]: p["is_active"] for p in _listed(client, org, ALICE)}
    assert bobs[pid] is True and sum(bobs.values()) == 1
    assert alices[pid] is False and sum(alices.values()) == 1


def test_selecting_ones_general_echoing_its_name_is_not_a_rename(client, org):
    own = next(p for p in _listed(client, org, ALICE) if p["is_default"])
    for name in ("general", "General", own["name"]):
        res = client.patch(f"/api/v1/projects/{own['id']}", json={"name": name, "isActive": True}, headers=_h(org, ALICE))
        assert res.status_code == 200, res.text
        assert res.json()["name"] == own["name"]


def test_deleting_a_shared_project_gives_back_and_reports_it(client, org):
    created = _create(client, org, ALICE)
    pid = created["id"]
    _share_row(org, pid, ALICE, everyone=True)
    bob_conv = client.post("/api/v1/conversations/", json={"topic": "bob", "projectId": pid}, headers=_h(org, BOB))
    assert bob_conv.status_code == 201, bob_conv.text
    alice_conv = client.post("/api/v1/conversations/", json={"topic": "alice", "projectId": pid}, headers=_h(org, ALICE))
    assert alice_conv.status_code == 201, alice_conv.text
    # Bob's selection of it goes with the project.
    assert client.patch(f"/api/v1/projects/{pid}", json={"isActive": True}, headers=_h(org, BOB)).status_code == 200

    impact = client.get(f"/api/v1/projects/{pid}/delete-impact", headers=_h(org, ALICE))
    assert impact.status_code == 200, impact.text
    assert impact.json() == {"returned": [{"user_id": BOB, "conversations": 1, "artifacts": 0, "schedules": 0}]}
    refused = client.get(f"/api/v1/projects/{pid}/delete-impact", headers=_h(org, BOB))
    assert refused.status_code == 403, refused.text

    deleted = client.delete(f"/api/v1/projects/{pid}", headers=_h(org, ALICE))
    assert deleted.status_code == 204, deleted.text

    with Session(_engine()) as raw:
        assert raw.get(Conversation, UUID(alice_conv.json()["id"])) is None
        kept = raw.get(Conversation, UUID(bob_conv.json()["id"]))
        assert kept is not None
        personal = raw.get(Project, kept.project_id)
    assert personal.display_name == f"personal-{created['display_name']}"
    bobs = {p["id"]: p for p in _listed(client, org, BOB)}
    assert str(personal.id) in bobs
    assert str(personal.id) not in {p["id"] for p in _listed(client, org, ALICE)}
    with Session(_engine()) as raw:
        assert raw.exec(select(ProjectSelection).where(ProjectSelection.project_id == UUID(pid))).all() == []
    # Bob is back on his own General.
    assert [p["is_default"] for p in bobs.values() if p["is_active"]] == [True]


def test_the_owner_can_choose_to_delete_other_peoples_work_with_the_project(client, org):
    created = _create(client, org, ALICE)
    pid = created["id"]
    _share_row(org, pid, ALICE, everyone=True)
    bob_conv = client.post("/api/v1/conversations/", json={"topic": "bob", "projectId": pid}, headers=_h(org, BOB))
    assert bob_conv.status_code == 201, bob_conv.text

    unknown = client.delete(f"/api/v1/projects/{pid}?others_work=keep", headers=_h(org, ALICE))
    assert unknown.status_code == 422, unknown.text
    # A member can't delete it, whatever they ask for.
    refused = client.delete(f"/api/v1/projects/{pid}?others_work=delete", headers=_h(org, BOB))
    assert refused.status_code == 403, refused.text

    deleted = client.delete(f"/api/v1/projects/{pid}?others_work=delete", headers=_h(org, ALICE))
    assert deleted.status_code == 204, deleted.text

    with Session(_engine()) as raw:
        assert raw.get(Conversation, UUID(bob_conv.json()["id"])) is None
        assert raw.get(Project, UUID(pid)) is None
    names = {p["display_name"] for p in _listed(client, org, BOB)}
    assert f"personal-{created['display_name']}" not in names


def test_removing_someone_gives_their_conversations_back_at_once_and_stops_their_turns(client, org, monkeypatch):
    mindshub_sharing_answers(monkeypatch, teams=(TEAM_ENG,))
    created = _create(client, org, ALICE)
    pid = created["id"]
    _share_row(org, pid, ALICE, users=[BOB, CAROL])
    bob_conv = client.post("/api/v1/conversations/", json={"topic": "bob", "projectId": pid}, headers=_h(org, BOB))
    carol_conv = client.post("/api/v1/conversations/", json={"topic": "carol", "projectId": pid}, headers=_h(org, CAROL))
    assert bob_conv.status_code == 201 and carol_conv.status_code == 201

    saved = client.put(
        f"/api/v1/projects/{pid}/sharing",
        json={"orgAllowed": False, "allowedTeamIds": [], "allowedUserIds": [CAROL]},
        headers=_h(org, ALICE),
    )
    assert saved.status_code == 200, saved.text
    with Session(_engine()) as raw:
        bobs = raw.get(Conversation, UUID(bob_conv.json()["id"]))
        carols = raw.get(Conversation, UUID(carol_conv.json()["id"]))
        assert str(carols.project_id) == pid
        assert raw.get(Project, bobs.project_id).display_name == f"personal-{created['display_name']}"


def test_a_turn_in_a_project_no_longer_shared_is_refused(client, org, granted_product_permissions):
    created = _create(client, org, ALICE)
    pid = created["id"]
    _share_row(org, pid, ALICE, users=[BOB])
    conv = client.post("/api/v1/conversations/", json={"topic": "bob", "projectId": pid}, headers=_h(org, BOB))
    assert conv.status_code == 201, conv.text
    # Unshared without the save route (as the migration or another replica
    # might): Bob's open tab sends another turn before his next listing.
    _share_row(org, pid, ALICE)
    turn = client.post(
        "/api/v1/responses/",
        json={"input": "hello", "conversation": conv.json()["id"], "stream": False},
        headers=_h(org, BOB),
    )
    assert turn.status_code == 404, turn.text
    assert "no longer shared" in turn.text


def test_an_admin_cannot_rename_or_delete_someone_elses_project(client, org):
    created = _create(client, org, ALICE)
    pid = created["id"]
    _share_row(org, pid, ALICE, everyone=True)
    listed = {p["id"]: p for p in _listed(client, org, ADMIN, admin=True)}
    assert listed[pid]["capabilities"]["canDelete"] is False
    assert listed[pid]["capabilities"]["canRename"] is False
    renamed = client.patch(f"/api/v1/projects/{pid}", json={"name": "mine now"}, headers=_h(org, ADMIN, admin=True))
    assert renamed.status_code == 403, renamed.text
    deleted = client.delete(f"/api/v1/projects/{pid}", headers=_h(org, ADMIN, admin=True))
    assert deleted.status_code == 403, deleted.text


def test_the_next_listing_gives_back_conversations_in_an_unshared_project(client, org):
    created = _create(client, org, ALICE)
    pid = created["id"]
    _share_row(org, pid, ALICE, users=[BOB])
    conv = client.post("/api/v1/conversations/", json={"topic": "bob", "projectId": pid}, headers=_h(org, BOB))
    assert conv.status_code == 201, conv.text
    _share_row(org, pid, ALICE)

    listed = _listed(client, org, BOB)
    personal = [p for p in listed if p["display_label"] == f"personal-{created['display_name']}"]
    assert len(personal) == 1 and personal[0]["access"]["is_owner"] is True
    moved = client.get(f"/api/v1/conversations/{conv.json()['id']}", headers=_h(org, BOB))
    assert moved.status_code == 200, moved.text
    assert moved.json()["projectId"] == personal[0]["id"]


def _project_root_artifact(project: dict, org: str, owner: str, slug: str) -> None:
    from cowork.services.artifact_ownership import artifact_resource_key
    from cowork.services.shared_resources import ARTIFACT

    folder = Path(project["path"]) / ".anton" / "artifacts" / slug
    folder.mkdir(parents=True)
    (folder / "index.html").write_text("<html></html>")
    (folder / "metadata.json").write_text(json.dumps({"slug": slug, "name": slug, "type": "html-app"}))
    with Session(_engine()) as raw:
        raw.add(SharedResourceAttribution(
            org_id=org, resource_kind=ARTIFACT,
            resource_key=artifact_resource_key(UUID(project["id"]), slug),
            created_by_id=owner, updated_by_id=owner,
        ))
        raw.commit()


def test_the_project_owner_gives_someone_elses_artifact_back(client, org):
    created = _create(client, org, ALICE)
    pid = created["id"]
    _share_row(org, pid, ALICE, everyone=True)
    _project_root_artifact(created, org, BOB, "bobs-chart")
    _project_root_artifact(created, org, ALICE, "alices-chart")

    path = f"/api/v1/projects/{pid}/artifacts/bobs-chart/remove"
    assert client.post(path, json={"action": "return"}, headers=_h(org, BOB)).status_code == 403
    own = client.post(f"/api/v1/projects/{pid}/artifacts/alices-chart/remove", json={"action": "return"}, headers=_h(org, ALICE))
    assert own.status_code == 403, own.text

    res = client.post(path, json={"action": "return"}, headers=_h(org, ALICE))
    assert res.status_code == 200, res.text
    moved_to = res.json()["moved_to_project_id"]
    assert res.json()["action"] == "return" and moved_to
    with Session(_engine()) as raw:
        dest = raw.get(Project, UUID(moved_to))
    assert dest.created_by == BOB
    assert (Path(dest.path) / ".anton" / "artifacts" / "bobs-chart").is_dir()
    assert not (Path(created["path"]) / ".anton" / "artifacts" / "bobs-chart").exists()


def _personal_projects(org: str, owner: str, created: dict) -> list[Project]:
    """``owner``'s projects named ``personal-<the project>``, by display name."""
    with Session(_engine()) as raw:
        return list(raw.exec(select(Project).where(
            Project.org_id == org,
            Project.created_by == owner,
            Project.display_name == f"personal-{created['display_name']}",
        )).all())


def _raises(code: int):
    def fail(*_args, **_kwargs):
        raise OSError(code, os.strerror(code))

    return fail


@pytest.mark.parametrize(
    ("failure", "answer"),
    [("folder", 503), ("pin", 503), ("rename", 503), ("cross_volume", 409)],
)
def test_a_give_back_that_fails_leaves_no_personal_project_and_answers_json(client, org, monkeypatch, failure, answer):
    """The personal project was committed before the move and stayed in the
    member's list when the move failed, and the owner got a bare 500."""
    from cowork.api.v1.endpoints import projects as projects_ep
    from cowork.services import artifact_move

    created = _create(client, org, ALICE)
    pid = created["id"]
    _share_row(org, pid, ALICE, everyone=True)
    _project_root_artifact(created, org, BOB, "bobs-chart")
    root = Path(created["path"]).parent
    before = sorted(os.listdir(root))
    if failure == "folder":
        monkeypatch.setattr(ProjectService, "_mkdir_in_root", _raises(errno.ENOSPC))
    elif failure == "pin":
        monkeypatch.setattr(artifact_move, "makedirs_below_nofollow", _raises(errno.EIO))
    elif failure == "rename":
        monkeypatch.setattr(artifact_move, "dir_rename", _raises(errno.EIO))
    else:
        # Cowork web keeps every project on one file store, and only a rename may move there.
        monkeypatch.setattr(artifact_move, "dir_rename", _raises(errno.EXDEV))

    res = client.post(f"/api/v1/projects/{pid}/artifacts/bobs-chart/remove", json={"action": "return"}, headers=_h(org, ALICE))

    assert res.status_code == answer, res.text
    assert res.json()["detail"] == (projects_ep._RETURN_REFUSED if answer == 409 else projects_ep._RETURN_FAILED)
    assert _personal_projects(org, BOB, created) == []
    assert sorted(os.listdir(root)) == before
    assert (Path(created["path"]) / ".anton" / "artifacts" / "bobs-chart" / "index.html").is_file()


def test_a_give_back_of_an_artifact_gone_before_the_move_answers_404_and_leaves_no_personal_project(client, org, monkeypatch):
    import shutil

    from cowork.services import task_objects

    created = _create(client, org, ALICE)
    pid = created["id"]
    _share_row(org, pid, ALICE, everyone=True)
    _project_root_artifact(created, org, BOB, "bobs-chart")
    root = Path(created["path"]).parent
    before = sorted(os.listdir(root))
    real_roots = task_objects.pinned_artifact_roots

    @contextmanager
    def gone_first(*, source, dest):
        shutil.rmtree(Path(created["path"]) / ".anton" / "artifacts" / "bobs-chart")
        with real_roots(source=source, dest=dest) as roots:
            yield roots

    monkeypatch.setattr(task_objects, "pinned_artifact_roots", gone_first)

    res = client.post(f"/api/v1/projects/{pid}/artifacts/bobs-chart/remove", json={"action": "return"}, headers=_h(org, ALICE))

    assert res.status_code == 404, res.text
    assert res.json()["detail"] == "Artifact not found"
    assert _personal_projects(org, BOB, created) == []
    assert sorted(os.listdir(root)) == before


def test_a_give_back_that_fails_after_the_move_keeps_the_personal_project_holding_it(client, org, monkeypatch):
    """Only a personal project that nothing landed in is removed: a failure
    after the rename (the database's, or the process's) leaves the artifact
    in a project that exists."""
    from cowork.services import task_objects

    created = _create(client, org, ALICE)
    pid = created["id"]
    _share_row(org, pid, ALICE, everyone=True)
    _project_root_artifact(created, org, BOB, "bobs-chart")
    real_move = task_objects.move_pinned_folder

    def move_then_fail(**kwargs):
        real_move(**kwargs)
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr(task_objects, "move_pinned_folder", move_then_fail)

    res = client.post(f"/api/v1/projects/{pid}/artifacts/bobs-chart/remove", json={"action": "return"}, headers=_h(org, ALICE))

    assert res.status_code == 503, res.text
    personal = _personal_projects(org, BOB, created)
    assert len(personal) == 1
    assert (Path(personal[0].path) / ".anton" / "artifacts" / "bobs-chart" / "index.html").is_file()


def test_a_give_back_retried_after_a_failure_lands_in_one_personal_project(client, org, monkeypatch):
    from cowork.services import artifact_move

    created = _create(client, org, ALICE)
    pid = created["id"]
    _share_row(org, pid, ALICE, everyone=True)
    for slug in ("bobs-chart", "bobs-table"):
        _project_root_artifact(created, org, BOB, slug)

    def give_back(slug):
        return client.post(f"/api/v1/projects/{pid}/artifacts/{slug}/remove", json={"action": "return"}, headers=_h(org, ALICE))

    with monkeypatch.context() as failing:
        failing.setattr(artifact_move, "dir_rename", _raises(errno.EIO))
        assert give_back("bobs-chart").status_code == 503
    first, second = give_back("bobs-chart"), give_back("bobs-table")

    assert first.status_code == second.status_code == 200, (first.text, second.text)
    personal = _personal_projects(org, BOB, created)
    assert [str(p.id) for p in personal] == [first.json()["moved_to_project_id"]] == [second.json()["moved_to_project_id"]]
    for slug in ("bobs-chart", "bobs-table"):
        assert (Path(personal[0].path) / ".anton" / "artifacts" / slug / "index.html").is_file()


def test_two_first_give_backs_for_one_person_make_one_personal_project(client, org, monkeypatch):
    """Two give-backs to a member with no personal-<project> yet: each found
    none before the other made one, and each made its own. The member's lock
    makes the second wait, then find the first's. On one replica the process
    lock does that; tests/test_personal_project_give_back_postgres.py shows
    the advisory lock that keeps other replicas out."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, BrokenBarrierError

    from cowork.api.v1.endpoints import projects as projects_ep
    from cowork.services.artifact_ownership import project_root_source

    created = _create(client, org, ALICE)
    pid = UUID(created["id"])
    _share_row(org, created["id"], ALICE, everyone=True)
    slugs = ("bobs-chart", "bobs-table")
    for slug in slugs:
        _project_root_artifact(created, org, BOB, slug)
    together = Barrier(2)
    real_allocate = ProjectService._allocate_project_dir

    def allocate_together(self, base):
        # Both get here at once only when nothing keeps them apart; alone, the
        # wait runs out and the give-back goes on.
        try:
            together.wait(timeout=2)
        except BrokenBarrierError:
            pass
        return real_allocate(self, base)

    monkeypatch.setattr(ProjectService, "_allocate_project_dir", allocate_together)

    def give_back(slug):
        session = ScopedSession(Session(_engine()), TenantScope(org_mode=True, org_id=org, user_id=ALICE))
        try:
            project = ProjectService(session).get_project(pid)
            return projects_ep._return_artifact(
                session,
                project_id=pid,
                principal=Principal(user_id=ALICE, org_id=org),
                source=project_root_source(project),
                folder_name=slug,
                expected_id=None,
            )
        finally:
            session.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        moved_to = [future.result(timeout=30) for future in [pool.submit(give_back, slug) for slug in slugs]]

    personal = _personal_projects(org, BOB, created)
    assert [p.id for p in personal] == [moved_to[0]] == [moved_to[1]]
    for slug in slugs:
        assert (Path(personal[0].path) / ".anton" / "artifacts" / slug / "index.html").is_file()


def test_owner_only_artifacts_are_hidden_from_other_members(client, org, granted_product_permissions):
    from cowork.models.artifact_identity import ArtifactIdentity
    from cowork.models.artifact_owner_choice import ArtifactOwnerChoice

    created = _create(client, org, ALICE)
    pid = created["id"]
    _share_row(org, pid, ALICE, everyone=True)
    artifact_id = uuid4()
    folder = Path(created["path"]) / ".anton" / "artifacts" / "secret"
    folder.mkdir(parents=True)
    (folder / "index.html").write_text("<html></html>")
    (folder / "metadata.json").write_text(json.dumps({
        "id": str(artifact_id), "slug": "secret", "name": "secret", "type": "html-app",
    }))
    from cowork.services.artifact_ownership import artifact_resource_key
    from cowork.services.shared_resources import ARTIFACT

    with Session(_engine()) as raw:
        raw.add(SharedResourceAttribution(
            org_id=org, resource_kind=ARTIFACT, resource_key=artifact_resource_key(UUID(pid), "secret"),
            created_by_id=ALICE, updated_by_id=ALICE,
        ))
        raw.add(ArtifactIdentity(
            org_id=org, local_artifact_id=artifact_id.hex, owner_keycloak_id=ALICE,
            canonical_artifact_id=f"artifact/{artifact_id}",
        ))
        raw.add(ArtifactOwnerChoice(
            org_id=UUID(org), artifact_key=f"artifact/{artifact_id}", access_mode="restricted",
            published=True, owner_user_id=UUID(ALICE), owner_only=True,
        ))
        raw.commit()

    def listed(user):
        res = client.get(f"/api/v1/artifacts/?project_id={pid}", headers=_h(org, user))
        assert res.status_code == 200, res.text
        return {card["slug"] for card in res.json()}

    assert "secret" in listed(ALICE)
    assert "secret" not in listed(BOB)


def test_the_project_owner_deletes_someone_elses_artifact(client, org, monkeypatch, granted_product_permissions):
    async def mint(**kwargs):
        return "artifact-key"

    async def revoke(*args, **kwargs):
        return True

    monkeypatch.setattr("cowork.services.artifact_publish_key.mint_turn_key", mint)
    monkeypatch.setattr("cowork.services.artifact_access.revoke_draft_review_access", revoke)
    created = _create(client, org, ALICE)
    pid = created["id"]
    _share_row(org, pid, ALICE, everyone=True)
    _project_root_artifact(created, org, BOB, "bobs-chart")

    # Bob's own delete still works the usual way; Alice's goes through remove.
    plain = client.delete(f"/api/v1/artifacts/bobs-chart?project_id={pid}", headers=_h(org, ALICE))
    assert plain.status_code == 403, plain.text
    res = client.post(f"/api/v1/projects/{pid}/artifacts/bobs-chart/remove", json={"action": "delete"}, headers=_h(org, ALICE))
    assert res.status_code == 200, res.text
    assert res.json() == {"action": "delete", "moved_to_project_id": None}
    assert not (Path(created["path"]) / ".anton" / "artifacts" / "bobs-chart").exists()


def test_a_project_owner_without_artifact_manage_gives_back_but_does_not_delete(client, org, monkeypatch):
    """The return checks who owns the project, as the project delete's and the
    sharing save's give-backs do, and moves the work to its owner. The delete
    takes artifact.manage as well, and leaves the folder without it."""
    from cowork.api.v1.endpoints import artifact_workspace
    from cowork.services import artifact_permissions, product_permissions

    async def without_artifact_manage(_scope, permission):
        return permission != "artifact.manage"

    for module in (product_permissions, artifact_workspace, artifact_permissions):
        monkeypatch.setattr(module, "has_product_permission", without_artifact_manage)
    created = _create(client, org, ALICE)
    pid = created["id"]
    _share_row(org, pid, ALICE, everyone=True)
    for slug in ("bobs-chart", "bobs-table"):
        _project_root_artifact(created, org, BOB, slug)
    artifacts = Path(created["path"]) / ".anton" / "artifacts"

    deleted = client.post(f"/api/v1/projects/{pid}/artifacts/bobs-chart/remove", json={"action": "delete"}, headers=_h(org, ALICE))
    returned = client.post(f"/api/v1/projects/{pid}/artifacts/bobs-table/remove", json={"action": "return"}, headers=_h(org, ALICE))

    assert deleted.status_code == 403, deleted.text
    assert (artifacts / "bobs-chart" / "index.html").is_file()
    assert returned.status_code == 200, returned.text
    assert not (artifacts / "bobs-table").exists()


def test_sharing_a_project_can_notify_the_people_it_adds(client, org, monkeypatch):
    from cowork.models.notice import Notice

    mindshub_sharing_answers(monkeypatch)
    created = _create(client, org, ALICE)
    saved = client.put(
        f"/api/v1/projects/{created['id']}/sharing",
        json={"allowed_user_ids": [BOB, CAROL], "notify": True},
        headers=_h(org, ALICE),
    )
    assert saved.status_code == 200, saved.text
    with Session(_engine()) as raw:
        notices = raw.exec(select(Notice).where(Notice.org_id == org)).all()
    assert {n.user_id for n in notices} == {BOB, CAROL}
    assert {n.kind for n in notices} == {"project.shared"}
    assert all(n.target["project_id"] == created["id"] for n in notices)


@pytest.fixture()
def local_client() -> Iterator[TestClient]:
    get_app_settings.cache_clear()
    from cowork.server import create_app

    test_client = TestClient(create_app())
    try:
        yield test_client
    finally:
        test_client.close()
        get_app_settings.cache_clear()


def test_desktop_projects_read_as_before(local_client):
    created = local_client.post("/api/v1/projects/", json={"name": f"desk-{uuid4().hex[:6]}"})
    assert created.status_code == 201, created.text
    listed = {p["id"]: p for p in local_client.get("/api/v1/projects/").json()}
    project = listed[created.json()["id"]]
    assert project["display_label"] == project["display_name"]
    assert project["access"]["is_owner"] is True and project["access"]["mode"] == "private"
    assert project["capabilities"]["canShare"] is False
    general = next(p for p in listed.values() if p["name"] == GENERAL_PROJECT)
    assert general["is_default"] is True
    sharing = local_client.get(f"/api/v1/projects/{project['id']}/sharing")
    assert sharing.status_code == 200, sharing.text
    assert sharing.json()["capabilities"] == {"canShare": False}
    # A person shares their own project: the desktop has no person (as for skills).
    assert local_client.put(f"/api/v1/projects/{project['id']}/sharing", json={"org_allowed": True}).status_code == 401
    assert local_client.get(f"/api/v1/projects/{project['id']}/delete-impact").json() == {"returned": []}
    with Session(_engine()) as raw:
        assert raw.exec(select(ProjectAccess).where(ProjectAccess.project_id == UUID(project["id"]))).first() is None


def test_an_artifact_folder_move_refuses_a_name_that_is_not_one_folder(tmp_path):
    """The folder move joins the slug to a path, so it checks it there: a
    traversal or nested name never moves anything (ENG-4943 give-back)."""
    from types import SimpleNamespace

    from cowork.services.artifact_move import PinnedRoots
    from cowork.services.task_objects import TaskObjectService

    service = TaskObjectService.__new__(TaskObjectService)
    service.session = SimpleNamespace(scope=SimpleNamespace(org_mode=False))
    project = SimpleNamespace(path=str(tmp_path / "p"), org_id=None, id=None)
    for bad in ("..", "../escape", "a/b", "", "a\\b"):
        with pytest.raises(ValueError):
            service._move_artifact_folder(PinnedRoots(None, None), project, project, bad, suffix_id=None)
        assert service.give_back_artifact(project, project, bad) is None
