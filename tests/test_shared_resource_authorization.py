from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import io
import os
from pathlib import Path
import shutil
from threading import Barrier, Event
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException, UploadFile
from fastapi.encoders import jsonable_encoder
from pydantic import ValidationError
from sqlalchemy.pool import NullPool, StaticPool
from sqlmodel import Session, SQLModel, create_engine

from cowork.api.v1.endpoints import memory as memory_endpoints
from cowork.api.v1.endpoints import project_files, projects, skills
from cowork.api.v1.endpoints.compat import stubs as compat_stubs
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession, TenantScope
from cowork.harnesses.memory.registry import MemorySlot
from cowork.models.project import Project
from cowork.models.skill import META_PROJECTS
from cowork.models.shared_resource import (
    SharedResourceAttribution,
    SharedResourceMutation,
)
from cowork.principal import ORG_MANAGE_ROLE, Principal
from cowork.schemas.memory import MemoryResponse, MemoryScope
from cowork.schemas.projects import ProjectCreateRequest, ProjectUpdateRequest
from cowork.schemas.skills import SkillCreateRequest, SkillResponse, SkillUpdateRequest
from cowork.services.memory import MemoryService, apply_turn_memory, build_turn_memory
from cowork.services import memory as memory_service_module
from cowork.services import shared_resources as shared_resource_module
from cowork.harnesses.memory.store import ProjectMemoryStore
from cowork.services.conversations import ConversationService
from _fakes import stored_file
from _project_sharing import projects_shared_with_the_org, share_with_people  # noqa: F401
from cowork.services.files import FileService, attachment_purpose
from cowork.services.projects import GENERAL_PROJECT, ProjectService
from cowork.services.shared_resources import (
    PROJECT,
    PROJECT_INSTRUCTIONS,
    PROJECT_MEMORY,
    SKILL,
    SKILL_PROJECT_REFERENCES,
    SharedResourceAccess,
    project_memory_resource_key,
    project_resource_key,
)
from cowork.factory.starter_skills import FACTORY_SKILL_SLUGS
from cowork.services.skills import (
    BUILTIN_SKILLS_DIR,
    BUILTIN_SKILL_SLUGS,
    CODE_ONLY_BUILTIN_SKILL_NAMES,
    SkillService,
)


ORG = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
OTHER_ORG = "7ca7b810-9dad-11d1-80b4-00c04fd430c8"
ALICE = "11111111-1111-4111-8111-111111111111"
BOB = "22222222-2222-4222-8222-222222222222"
ADMIN = "33333333-3333-4333-8333-333333333333"


# These tests cover what members may do in a project shared with the whole
# org; new projects are private until shared (ENG-4943).
pytestmark = pytest.mark.usefixtures("projects_shared_with_the_org")


def _principal(user_id: str, *, admin: bool = False) -> Principal:
    return Principal(
        user_id=user_id,
        org_id=ORG,
        email=f"{user_id[0]}@example.com",
        roles=frozenset({ORG_MANAGE_ROLE}) if admin else frozenset(),
    )


def _scoped(engine, user_id: str) -> ScopedSession:
    return ScopedSession(
        Session(engine),
        TenantScope(org_mode=True, org_id=ORG, user_id=user_id),
    )


def test_openapi_advertises_shared_resource_contracts():
    from cowork.server import create_app

    schema = create_app().openapi()
    paths = schema["paths"]
    assert paths["/api/v1/projects/"]["post"]["responses"]["201"]["content"][
        "application/json"
    ]["schema"]["$ref"].endswith("/ProjectResponse")
    assert paths["/api/v1/skills/{skill_id}"]["get"]["responses"]["200"]["content"][
        "application/json"
    ]["schema"]["$ref"].endswith("/SkillResponse")
    assert paths["/api/v1/projects/{project_name}/instructions"]["get"]["responses"][
        "200"
    ]["content"]["application/json"]["schema"]["$ref"].endswith(
        "/ProjectInstructionsResponse"
    )
    attribution = schema["components"]["schemas"]["ResourceAttribution"]
    assert set(attribution["properties"]) == {
        "createdBy",
        "lastModifiedBy",
        "lastModifiedAt",
    }
    assert set(attribution["required"]) == set(attribution["properties"])
    skill_response = schema["components"]["schemas"]["SkillResponse"]
    assert {"attribution", "capabilities", "isBuiltin"} <= set(
        skill_response["required"]
    )
    memory_response = schema["components"]["schemas"]["MemoryResponse"]
    assert {"attribution", "capabilities"} <= set(memory_response["required"])


def test_shared_resource_schema_capability_defaults_fail_closed():
    with pytest.raises(ValidationError):
        MemoryResponse(scope="global", category="rules", content="")

    with pytest.raises(ValidationError):
        SkillResponse(
            id="safe-default",
            label="safe-default",
            name="safe-default",
            description=None,
            instructions="",
            created_at=None,
            updated_at=None,
            enabled=True,
            projects=[],
        )


def test_pending_claims_hide_attribution_and_fail_capabilities_closed(org_engine):
    alice = _scoped(org_engine, ALICE)
    access = SharedResourceAccess(alice, _principal(ALICE))

    project_id = uuid4()
    project_claim, project_token = access.reserve_claim(
        PROJECT,
        project_resource_key(project_id),
    )
    assert project_claim is not None and project_token is not None
    project = ProjectService(alice).create_project(
        "pending-response-project",
        project_id=project_id,
    )
    project_response = jsonable_encoder(projects._project_response(project, access))
    assert project_response["attribution"] == {
        "createdBy": None,
        "lastModifiedBy": None,
        "lastModifiedAt": None,
    }
    assert project_response["capabilities"] == {
        "canRename": False,
        "canDelete": False,
        "canEditInstructions": False,
        "canRun": True,
        "canWriteFiles": True,
        "directoryIsExternal": False,
        "canShare": False,
        "canSetDefault": False,
    }

    instruction_claim, instruction_token = access.reserve_claim(
        PROJECT_INSTRUCTIONS,
        project_resource_key(project.id),
    )
    assert instruction_claim is not None and instruction_token is not None
    instruction_response = jsonable_encoder(
        project_files._get_project_instructions(
            alice,
            project_name=project.name,
            principal=_principal(ALICE),
        )["file"]
    )
    assert instruction_response["attribution"] == {
        "createdBy": None,
        "lastModifiedBy": None,
        "lastModifiedAt": None,
    }
    assert instruction_response["capabilities"] == {
        "canEdit": False,
        "canDelete": False,
    }

    skill_service = SkillService(alice.scope)
    skill_slug = "pending-response-skill"
    skill_claim, skill_token = access.reserve_claim(SKILL, skill_slug)
    assert skill_claim is not None and skill_token is not None
    skill_service.create_skill(
        label=skill_slug,
        instructions="pending bytes",
    )
    skill_response = skills._get_skill(alice, skill_id=skill_slug, principal=_principal(ALICE), viewer=None)
    assert skill_response["attribution"] == {
        "createdBy": None,
        "lastModifiedBy": None,
        "lastModifiedAt": None,
    }
    assert skill_response["capabilities"] == {
        "canEdit": False,
        "canDelete": False,
        "canDisable": False,
        "canShare": False,
    }


@pytest.fixture()
def org_engine(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setenv("COWORK_SKILLS_DIR", str(tmp_path / "skills"))
    monkeypatch.setenv("COWORK_MEMORY_DIR", str(tmp_path / "memory"))
    get_app_settings.cache_clear()
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)
    yield engine
    get_app_settings.cache_clear()


def test_audit_service_keeps_delete_event_and_drops_current_attribution(org_engine):
    scoped = _scoped(org_engine, ALICE)
    access = SharedResourceAccess(scoped, _principal(ALICE))

    access.register(SKILL, "quarterly-report")
    row = scoped.exec(scoped.select(SharedResourceAttribution)).one()
    assert row.created_by_id == ALICE
    assert not hasattr(row, "created_by_email")  # addresses are not persisted

    member = _scoped(org_engine, BOB)
    member_access = SharedResourceAccess(member, _principal(BOB))
    with pytest.raises(HTTPException) as denied:
        member_access.require_change(
            row.created_by_id,
            detail="creator or admin required",
        )
    assert denied.value.status_code == 403
    assert len(member.exec(member.select(SharedResourceMutation)).all()) == 1

    access.record_update(SKILL, "quarterly-report", action="update")
    access.record_delete(SKILL, "quarterly-report")

    assert scoped.exec(scoped.select(SharedResourceAttribution)).all() == []
    events = scoped.exec(scoped.select(SharedResourceMutation)).all()
    assert sorted(event.action for event in events) == ["create", "delete", "update"]
    assert {event.actor_id for event in events} == {ALICE}

    # A second claimant re-reads the first author's row instead of taking it.
    alice_claim, created = access.claim(PROJECT_MEMORY, "project:rules")
    assert created is True
    bob_claim, created = member_access.claim(PROJECT_MEMORY, "project:rules")
    assert created is False
    assert bob_claim is not None and bob_claim.created_by_id == ALICE
    assert member_access.can_change(bob_claim.created_by_id) is False


def test_same_actor_updates_strictly_advance_last_modified_at(
    org_engine,
    monkeypatch,
):
    scoped = _scoped(org_engine, ALICE)
    access = SharedResourceAccess(scoped, _principal(ALICE))
    access.register(SKILL, "timestamped-skill")
    frozen = datetime(2042, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    monkeypatch.setattr(
        "cowork.services.shared_resources._utc_now",
        lambda: frozen,
    )

    access.record_update(SKILL, "timestamped-skill", action="update")
    first = access.attribution(SKILL, "timestamped-skill").model_dump(by_alias=True)[
        "lastModifiedAt"
    ]
    access.record_update(SKILL, "timestamped-skill", action="update")
    second = access.attribution(SKILL, "timestamped-skill").model_dump(by_alias=True)[
        "lastModifiedAt"
    ]

    assert first == frozen
    assert second == frozen + timedelta(microseconds=1)
    assert [
        event.action
        for event in scoped.exec(scoped.select(SharedResourceMutation)).all()
    ] == ["create", "update", "update"]


def test_mismatched_principal_cannot_use_scope_identity(org_engine):
    scoped = _scoped(org_engine, ALICE)
    mismatched = SharedResourceAccess(scoped, _principal(BOB))

    assert mismatched.can_change(ALICE) is False
    with pytest.raises(HTTPException) as denied:
        mismatched.register(SKILL, "forged-owner")
    assert denied.value.status_code == 403
    assert scoped.exec(scoped.select(SharedResourceMutation)).all() == []


def test_project_creator_admin_and_general_policy(org_engine):
    alice = _scoped(org_engine, ALICE)
    project = ProjectService(alice).create_project("reports")
    SharedResourceAccess(alice, _principal(ALICE)).register(
        "project",
        str(project.id),
        creator_id=project.created_by,
    )

    bob = _scoped(org_engine, BOB)
    foreign_skill = skills._create_skill(
        bob,
        body=SkillCreateRequest(
            label="Foreign linked skill",
            instructions="Keep the project link current",
            projects=[project.name],
        ),
        principal=_principal(BOB), viewer=None,
    )
    skill_service = SkillService(alice.scope)
    skill_service.ensure_builtin_skills()
    builtin_slug = next(
        entry.name
        for entry in sorted(BUILTIN_SKILLS_DIR.iterdir())
        if entry.is_dir() and (entry / "SKILL.md").is_file()
    )
    builtin = skill_service.get_skill(builtin_slug)
    builtin.metadata = {**builtin.metadata, META_PROJECTS: project.name}
    skill_service._write(builtin)
    with pytest.raises(HTTPException) as denied:
        projects._update_project(
            bob,
            project_id=project.id,
            body=ProjectUpdateRequest(name="stolen"),
            principal=_principal(BOB),
        )
    assert denied.value.status_code == 403

    before_events = len(alice.exec(alice.select(SharedResourceMutation)).all())
    selected = projects._update_project(
        bob,
        project_id=project.id,
        body=ProjectUpdateRequest(name=f"  {project.name}  ", is_active=True),
        principal=_principal(BOB),
    )
    assert selected["is_active"] is True
    assert len(alice.exec(alice.select(SharedResourceMutation)).all()) == before_events
    selected_attribution = selected["attribution"].model_dump(by_alias=True)
    assert selected_attribution["lastModifiedBy"]["userId"] == ALICE

    renamed = projects._update_project(
        alice,
        project_id=project.id,
        body=ProjectUpdateRequest(name="monthly-reports"),
        principal=_principal(ALICE),
    )
    assert renamed["name"] == "monthly-reports"
    assert renamed["capabilities"].can_rename is True
    attribution = renamed["attribution"].model_dump(by_alias=True)
    assert attribution["createdBy"]["userId"] == ALICE
    assert attribution["lastModifiedBy"]["email"] == "1@example.com"
    encoded_project = jsonable_encoder(renamed)
    assert set(encoded_project["capabilities"]) == {
        "canRename",
        "canDelete",
        "canEditInstructions",
        "canRun",
        "canWriteFiles",
        "directoryIsExternal",
        "canShare",
        "canSetDefault",
    }
    assert encoded_project["capabilities"]["canRun"] is True
    assert encoded_project["capabilities"]["canWriteFiles"] is True
    linked = skills._get_skill(
        alice,
        skill_id=foreign_skill["id"],
        principal=_principal(ALICE), viewer=None,
    )
    assert linked["projects"] == ["monthly-reports"]
    assert linked["attribution"]["lastModifiedBy"]["userId"] == BOB
    assert skill_service.get_skill(builtin_slug).projects == ["monthly-reports"]

    legacy = Project(
        name="legacy",
        path=str(Path(project.path).parent / "legacy"),
        org_id=ORG,
    )
    Path(legacy.path).mkdir()
    with Session(org_engine) as raw:
        raw.add(legacy)
        raw.commit()
        raw.refresh(legacy)
        legacy_id = legacy.id
    assert legacy.created_by is None
    with pytest.raises(HTTPException) as denied_legacy:
        projects._update_project(
            bob,
            project_id=legacy_id,
            body=ProjectUpdateRequest(name="member-renamed"),
            principal=_principal(BOB),
        )
    assert denied_legacy.value.status_code == 403
    admin = _scoped(org_engine, ADMIN)
    updated = projects._update_project(
        admin,
        project_id=legacy_id,
        body=ProjectUpdateRequest(name="admin-renamed"),
        principal=_principal(ADMIN, admin=True),
    )
    assert updated["name"] == "admin-renamed"
    assert updated["attribution"].created_by is None
    assert updated["attribution"].last_modified_by.user_id == ADMIN

    general = ProjectService(admin).ensure_general_for_scope()
    assert general is not None
    with pytest.raises(HTTPException) as immutable:
        projects._update_project(
            admin,
            project_id=general.id,
            body=ProjectUpdateRequest(name="not-general"),
            principal=_principal(ADMIN, admin=True),
        )
    assert immutable.value.status_code == 403


def test_project_update_returns_not_found_for_an_unknown_scoped_project(org_engine):
    alice = _scoped(org_engine, ALICE)
    foreign = ScopedSession(
        Session(org_engine),
        TenantScope(org_mode=True, org_id=OTHER_ORG, user_id=BOB),
    )
    foreign_project = ProjectService(foreign).create_project("hidden-update")

    for hidden_id in (uuid4(), foreign_project.id):
        with pytest.raises(HTTPException) as missing:
            projects._update_project(
                alice,
                project_id=hidden_id,
                body=ProjectUpdateRequest(is_active=True),
                principal=_principal(ALICE),
            )

        assert missing.value.status_code == 404
        assert missing.value.detail == "Project not found"


def test_project_collision_normalized_noop_stays_member_selectable(org_engine):
    alice = _scoped(org_engine, ALICE)
    first = projects._create_project(
        alice,
        body=ProjectCreateRequest(name="collision"),
        principal=_principal(ALICE),
    )
    second = projects._create_project(
        alice,
        body=ProjectCreateRequest(name="collision"),
        principal=_principal(ALICE),
    )
    assert first["name"] == "collision"
    assert second["name"] == "collision-2"
    before = [
        event.id for event in alice.exec(alice.select(SharedResourceMutation)).all()
    ]

    bob = _scoped(org_engine, BOB)
    selected = projects._update_project(
        bob,
        project_id=second["id"],
        body=ProjectUpdateRequest(name="  collision  ", is_active=True),
        principal=_principal(BOB),
    )

    assert selected["name"] == "collision-2"
    assert selected["is_active"] is True
    assert [
        event.id for event in alice.exec(alice.select(SharedResourceMutation)).all()
    ] == before


def test_project_rename_cannot_claim_the_unprovisioned_general_name(org_engine):
    alice = _scoped(org_engine, ALICE)
    project = projects._create_project(
        alice,
        body=ProjectCreateRequest(name="default-name-hijack"),
        principal=_principal(ALICE),
    )

    renamed = projects._update_project(
        alice,
        project_id=project["id"],
        body=ProjectUpdateRequest(name=GENERAL_PROJECT),
        principal=_principal(ALICE),
    )
    general = ProjectService(alice).ensure_general_for_scope()

    assert renamed["name"] == "general-2"
    assert general is not None
    assert general.id != renamed["id"]
    assert general.name == GENERAL_PROJECT
    # General carries the member who provisioned it, so its instructions are
    # editable without an admin. Rename and delete stay refused for every role.
    assert general.created_by == ALICE


def test_concurrent_project_renames_allocate_distinct_names(
    org_engine,
    monkeypatch,
    tmp_path,
):
    race_engine = create_engine(
        f"sqlite:///{tmp_path / 'project-rename-namespace.db'}",
        connect_args={"check_same_thread": False},
    )
    SQLModel.metadata.create_all(race_engine)
    alice = _scoped(race_engine, ALICE)
    first = projects._create_project(
        alice,
        body=ProjectCreateRequest(name="rename-source-one"),
        principal=_principal(ALICE),
    )
    second = projects._create_project(
        alice,
        body=ProjectCreateRequest(name="rename-source-two"),
        principal=_principal(ALICE),
    )
    namespace_barrier = Barrier(2)
    original_coordination_lock = SharedResourceAccess.coordination_lock

    @contextmanager
    def synchronize_namespace(access, namespace, key):
        if (namespace, key) == (SKILL_PROJECT_REFERENCES, "all"):
            namespace_barrier.wait(timeout=5)
        with original_coordination_lock(access, namespace, key):
            yield

    monkeypatch.setattr(
        SharedResourceAccess,
        "coordination_lock",
        synchronize_namespace,
    )

    def rename(project_id):
        scoped = _scoped(race_engine, ALICE)
        try:
            return projects._update_project(
                scoped,
                project_id=project_id,
                body=ProjectUpdateRequest(name="shared-rename-target"),
                principal=_principal(ALICE),
            )
        finally:
            scoped.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [
            future.result(timeout=10)
            for future in (
                pool.submit(rename, first["id"]),
                pool.submit(rename, second["id"]),
            )
        ]

    alice.rollback()
    stored = [ProjectService(alice).get_project(result["id"]) for result in results]
    assert {project.name for project in stored} == {
        "shared-rename-target",
        "shared-rename-target-2",
    }
    assert len({project.path for project in stored}) == 2
    assert all(Path(project.path).is_dir() for project in stored)
    race_engine.dispose()


def test_project_create_and_rename_share_the_name_namespace(
    org_engine,
    monkeypatch,
    tmp_path,
):
    race_engine = create_engine(
        f"sqlite:///{tmp_path / 'project-create-rename-namespace.db'}",
        connect_args={"check_same_thread": False},
    )
    SQLModel.metadata.create_all(race_engine)
    alice = _scoped(race_engine, ALICE)
    source = projects._create_project(
        alice,
        body=ProjectCreateRequest(name="create-rename-source"),
        principal=_principal(ALICE),
    )
    namespace_barrier = Barrier(2)
    original_coordination_lock = SharedResourceAccess.coordination_lock

    @contextmanager
    def synchronize_namespace(access, namespace, key):
        if (namespace, key) == (SKILL_PROJECT_REFERENCES, "all"):
            namespace_barrier.wait(timeout=5)
        with original_coordination_lock(access, namespace, key):
            yield

    monkeypatch.setattr(
        SharedResourceAccess,
        "coordination_lock",
        synchronize_namespace,
    )

    def rename():
        scoped = _scoped(race_engine, ALICE)
        try:
            return projects._update_project(
                scoped,
                project_id=source["id"],
                body=ProjectUpdateRequest(name="shared-create-rename-target"),
                principal=_principal(ALICE),
            )
        finally:
            scoped.close()

    def create():
        scoped = _scoped(race_engine, ALICE)
        try:
            return projects._create_project(
                scoped,
                body=ProjectCreateRequest(name="shared-create-rename-target"),
                principal=_principal(ALICE),
            )
        finally:
            scoped.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        renamed_future = pool.submit(rename)
        created_future = pool.submit(create)
        results = [
            renamed_future.result(timeout=10),
            created_future.result(timeout=10),
        ]

    alice.rollback()
    stored = [ProjectService(alice).get_project(result["id"]) for result in results]
    assert {project.name for project in stored} == {
        "shared-create-rename-target",
        "shared-create-rename-target-2",
    }
    assert len({project.path for project in stored}) == 2
    assert all(Path(project.path).is_dir() for project in stored)
    race_engine.dispose()


def test_project_rename_restores_directory_and_all_skill_bytes_on_repair_failure(
    org_engine,
    monkeypatch,
):
    alice = _scoped(org_engine, ALICE)
    project = projects._create_project(
        alice,
        body=ProjectCreateRequest(name="atomic-rename"),
        principal=_principal(ALICE),
    )
    old_path = Path(project["path"])
    (old_path / "ordinary.txt").write_text("keep me", encoding="utf-8")
    created_skills = [
        skills._create_skill(
            alice,
            body=SkillCreateRequest(
                label=label,
                instructions=f"{label} content",
                projects=[project["name"]],
            ),
            principal=_principal(ALICE), viewer=None,
        )
        for label in ("atomic alpha", "atomic beta")
    ]
    skill_service = SkillService(alice.scope)
    skill_files = {
        item["id"]: skill_service._skill_dir(item["id"]) / "SKILL.md"
        for item in created_skills
    }
    before_skill_bytes = {slug: path.read_bytes() for slug, path in skill_files.items()}
    before_events = [
        event.id for event in alice.exec(alice.select(SharedResourceMutation)).all()
    ]
    original_write = SkillService._write
    attempts = 0

    def fail_second_repair(self, skill, **kwargs):
        nonlocal attempts
        if skill.name in skill_files:
            attempts += 1
            if attempts == 2:
                raise RuntimeError("second skill repair failed")
        return original_write(self, skill, **kwargs)

    monkeypatch.setattr(SkillService, "_write", fail_second_repair)

    with pytest.raises(RuntimeError, match="second skill repair failed"):
        projects._update_project(
            alice,
            project_id=project["id"],
            body=ProjectUpdateRequest(name="atomic-renamed"),
            principal=_principal(ALICE),
        )

    current = ProjectService(alice).get_project(project["id"])
    assert current.name == "atomic-rename"
    assert Path(current.path) == old_path
    assert (old_path / "ordinary.txt").read_text(encoding="utf-8") == "keep me"
    assert not old_path.with_name("atomic-renamed").exists()
    assert {
        slug: path.read_bytes() for slug, path in skill_files.items()
    } == before_skill_bytes
    assert [
        event.id for event in alice.exec(alice.select(SharedResourceMutation)).all()
    ] == before_events


@pytest.mark.parametrize("failure_point", ["audit", "commit"])
def test_project_rename_compensates_audit_and_db_commit_failures(
    org_engine,
    monkeypatch,
    failure_point,
):
    alice = _scoped(org_engine, ALICE)
    project = projects._create_project(
        alice,
        body=ProjectCreateRequest(name=f"{failure_point}-rename"),
        principal=_principal(ALICE),
    )
    old_path = Path(project["path"])
    instructions = old_path / ".anton" / "anton.md"
    instructions.parent.mkdir(parents=True)
    instructions.write_text("move with project", encoding="utf-8")
    access = SharedResourceAccess(alice, _principal(ALICE))
    access.register(
        PROJECT_INSTRUCTIONS,
        project_resource_key(project["id"]),
    )
    created_skill = skills._create_skill(
        alice,
        body=SkillCreateRequest(
            label=f"{failure_point} linked skill",
            instructions="keep exact bytes",
            projects=[project["name"]],
        ),
        principal=_principal(ALICE), viewer=None,
    )
    skill_service = SkillService(alice.scope)
    skill_file = skill_service._skill_dir(created_skill["id"]) / "SKILL.md"
    before_skill_bytes = skill_file.read_bytes()
    before_events = [
        event.id for event in alice.exec(alice.select(SharedResourceMutation)).all()
    ]

    if failure_point == "audit":

        def fail_audit(*_args, **_kwargs):
            raise RuntimeError("project audit failed")

        monkeypatch.setattr(SharedResourceAccess, "stage_update", fail_audit)
        failure = "project audit failed"
    else:

        def fail_commit():
            raise RuntimeError("project commit failed")

        monkeypatch.setattr(alice, "commit", fail_commit)
        failure = "project commit failed"

    with pytest.raises(RuntimeError, match=failure):
        projects._update_project(
            alice,
            project_id=project["id"],
            body=ProjectUpdateRequest(name=f"{failure_point}-renamed"),
            principal=_principal(ALICE),
        )

    current = ProjectService(alice).get_project(project["id"])
    assert current.name == f"{failure_point}-rename"
    assert Path(current.path) == old_path
    assert instructions.read_text(encoding="utf-8") == "move with project"
    assert not old_path.with_name(f"{failure_point}-renamed").exists()
    assert skill_file.read_bytes() == before_skill_bytes
    assert [
        event.id for event in alice.exec(alice.select(SharedResourceMutation)).all()
    ] == before_events


def test_project_rename_does_not_surface_post_commit_refresh_failure(
    org_engine,
    monkeypatch,
):
    alice = _scoped(org_engine, ALICE)
    project = projects._create_project(
        alice,
        body=ProjectCreateRequest(name="refresh-safe-rename"),
        principal=_principal(ALICE),
    )
    old_path = Path(project["path"])

    def fail_refresh(_row):
        raise RuntimeError("refresh unavailable after commit")

    monkeypatch.setattr(alice, "refresh", fail_refresh)
    renamed = projects._update_project(
        alice,
        project_id=project["id"],
        body=ProjectUpdateRequest(name="refresh-safe-renamed"),
        principal=_principal(ALICE),
    )

    assert renamed["name"] == "refresh-safe-renamed"
    assert Path(renamed["path"]).is_dir()
    assert not old_path.exists()
    current = ProjectService(alice).get_project(project["id"])
    assert current.name == "refresh-safe-renamed"
    events = alice.exec(
        alice.select(SharedResourceMutation).where(
            SharedResourceMutation.resource_kind == PROJECT,
            SharedResourceMutation.resource_key == str(project["id"]),
        )
    ).all()
    assert [event.action for event in events] == ["create", "rename"]


def test_project_create_does_not_surface_post_commit_refresh_failure(
    org_engine,
    monkeypatch,
):
    alice = _scoped(org_engine, ALICE)

    def fail_refresh(_row):
        raise RuntimeError("refresh unavailable after commit")

    monkeypatch.setattr(alice, "refresh", fail_refresh)
    created = projects._create_project(
        alice,
        body=ProjectCreateRequest(name="refresh-safe-create"),
        principal=_principal(ALICE),
    )

    assert created["name"] == "refresh-safe-create"
    assert Path(created["path"]).is_dir()
    assert ProjectService(alice).get_project(created["id"]).name == created["name"]
    events = alice.exec(
        alice.select(SharedResourceMutation).where(
            SharedResourceMutation.resource_kind == PROJECT,
            SharedResourceMutation.resource_key == str(created["id"]),
        )
    ).all()
    assert [event.action for event in events] == ["create"]


def test_project_create_populates_server_timestamps_without_expiration(org_engine):
    alice = ScopedSession(
        Session(org_engine, expire_on_commit=False),
        TenantScope(org_mode=True, org_id=ORG, user_id=ALICE),
    )

    created = ProjectService(alice).create_project("timestamped-create")

    assert created.created_at is not None
    assert created.modified_at is not None


def test_project_rename_rejects_a_pending_instruction_first_write(org_engine):
    alice = _scoped(org_engine, ALICE)
    project = projects._create_project(
        alice,
        body=ProjectCreateRequest(name="instruction-race"),
        principal=_principal(ALICE),
    )
    access = SharedResourceAccess(alice, _principal(ALICE))
    claim, token = access.reserve_claim(
        PROJECT_INSTRUCTIONS,
        project_resource_key(project["id"]),
    )
    assert claim is not None and token is not None

    with pytest.raises(HTTPException) as conflict:
        projects._update_project(
            alice,
            project_id=project["id"],
            body=ProjectUpdateRequest(name="instruction-race-renamed"),
            principal=_principal(ALICE),
        )

    assert conflict.value.status_code == 409
    current = ProjectService(alice).get_project(project["id"])
    assert current.name == "instruction-race"
    assert Path(current.path).is_dir()
    access.release_claim(claim, claim_token=token)


def test_project_rename_waits_for_an_existing_instruction_writer(
    org_engine,
    monkeypatch,
    tmp_path,
):
    race_engine = create_engine(
        f"sqlite:///{tmp_path / 'instruction-rename-race.db'}",
        connect_args={"check_same_thread": False},
    )
    SQLModel.metadata.create_all(race_engine)
    alice = _scoped(race_engine, ALICE)
    project = projects._create_project(
        alice,
        body=ProjectCreateRequest(name="instruction-lock-race"),
        principal=_principal(ALICE),
    )
    project_files._write_project_file(
        alice,
        project_name=project["name"],
        path=project_files._validated_project_path(".anton/anton.md"),
        req=project_files._FileWriteRequest(content="writer's completed bytes"),
        principal=_principal(ALICE),
    )
    rename_reached_instruction_guard = Event()
    original_guard = projects._guard_project_instructions_for_move

    def observe_guard(*args, **kwargs):
        rename_reached_instruction_guard.set()
        return original_guard(*args, **kwargs)

    monkeypatch.setattr(
        projects,
        "_guard_project_instructions_for_move",
        observe_guard,
    )

    def rename_project():
        scoped = _scoped(race_engine, ALICE)
        try:
            return projects._update_project(
                scoped,
                project_id=project["id"],
                body=ProjectUpdateRequest(name="instruction-lock-renamed"),
                principal=_principal(ALICE),
            )
        finally:
            scoped.close()

    access = SharedResourceAccess(alice, _principal(ALICE))
    key = project_resource_key(project["id"])
    with ThreadPoolExecutor(max_workers=1) as pool:
        with access.mutation_lock(
            PROJECT_INSTRUCTIONS,
            key,
            resource_exists=lambda: (
                Path(project["path"]) / ".anton" / "anton.md"
            ).is_file(),
        ):
            rename_future = pool.submit(rename_project)
            assert rename_reached_instruction_guard.wait(timeout=5)
            assert rename_future.done() is False
        renamed = rename_future.result(timeout=5)

    renamed_instructions = Path(renamed["path"]) / ".anton" / "anton.md"
    assert renamed["name"] == "instruction-lock-renamed"
    assert renamed_instructions.read_text(encoding="utf-8") == (
        "writer's completed bytes"
    )
    assert not Path(project["path"]).exists()


def test_project_rename_waits_for_memory_writer_and_audit_failure_stays_converged(
    org_engine,
    monkeypatch,
    tmp_path,
):
    race_engine = create_engine(
        f"sqlite:///{tmp_path / 'memory-rename-race.db'}",
        connect_args={"check_same_thread": False},
    )
    SQLModel.metadata.create_all(race_engine)
    alice = _scoped(race_engine, ALICE)
    project = projects._create_project(
        alice,
        body=ProjectCreateRequest(name="memory-lock-race"),
        principal=_principal(ALICE),
    )
    MemoryService(alice, _principal(ALICE))._write(
        MemoryScope.project,
        MemorySlot.RULES,
        "initial memory bytes",
        project["id"],
    )
    old_path = Path(project["path"])
    writer_entered = Event()
    release_writer = Event()
    rename_reached_memory_guard = Event()
    original_write = ProjectMemoryStore.write

    def blocking_write(store, slot, content):
        if content == "writer's completed bytes":
            writer_entered.set()
            assert release_writer.wait(timeout=5)
        return original_write(store, slot, content)

    monkeypatch.setattr(ProjectMemoryStore, "write", blocking_write)
    original_memory_guard = projects._guard_project_memory_for_move

    def observe_memory_guard(*args, **kwargs):
        rename_reached_memory_guard.set()
        return original_memory_guard(*args, **kwargs)

    monkeypatch.setattr(
        projects,
        "_guard_project_memory_for_move",
        observe_memory_guard,
    )
    original_stage_update = SharedResourceAccess.stage_update

    def fail_project_rename(access, kind, key, **kwargs):
        if kind == PROJECT and kwargs.get("action") == "rename":
            raise RuntimeError("rename audit failed")
        return original_stage_update(access, kind, key, **kwargs)

    monkeypatch.setattr(SharedResourceAccess, "stage_update", fail_project_rename)

    def write_memory():
        scoped = _scoped(race_engine, ALICE)
        try:
            MemoryService(scoped, _principal(ALICE))._write(
                MemoryScope.project,
                MemorySlot.RULES,
                "writer's completed bytes",
                project["id"],
            )
        finally:
            scoped.close()

    def rename_project():
        scoped = _scoped(race_engine, ALICE)
        try:
            return projects._update_project(
                scoped,
                project_id=project["id"],
                body=ProjectUpdateRequest(name="memory-lock-renamed"),
                principal=_principal(ALICE),
            )
        finally:
            scoped.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        writer = pool.submit(write_memory)
        assert writer_entered.wait(timeout=5)
        rename = pool.submit(rename_project)
        assert rename_reached_memory_guard.wait(timeout=0.1) is False
        release_writer.set()
        writer.result(timeout=5)
        with pytest.raises(RuntimeError, match="rename audit failed"):
            rename.result(timeout=5)

    alice.rollback()
    current = ProjectService(alice).get_project(project["id"])
    assert current.name == "memory-lock-race"
    assert Path(current.path) == old_path
    assert ProjectMemoryStore(old_path).read(MemorySlot.RULES).strip() == (
        "writer's completed bytes"
    )
    assert not old_path.with_name("memory-lock-renamed").exists()
    events = alice.exec(alice.select(SharedResourceMutation)).all()
    assert (PROJECT_MEMORY, "update") in {
        (event.resource_kind, event.action) for event in events
    }
    assert (PROJECT, "rename") not in {
        (event.resource_kind, event.action) for event in events
    }
    race_engine.dispose()


def test_project_rename_serializes_and_rejects_a_stale_skill_project_add(
    org_engine,
    monkeypatch,
):
    alice = _scoped(org_engine, ALICE)
    project = projects._create_project(
        alice,
        body=ProjectCreateRequest(name="reference-race"),
        principal=_principal(ALICE),
    )
    skill = skills._create_skill(
        alice,
        body=SkillCreateRequest(label="reference race skill", instructions="content"),
        principal=_principal(ALICE), viewer=None,
    )
    rename_holds_reference_lock = Event()
    finish_rename = Event()
    skill_validation_entered = Event()
    original_prepare = SkillService.prepare_project_reference_rewrites
    original_require_projects = skills._require_known_projects

    def pause_rename(self, old_name, new_name, **kwargs):
        if old_name == project["name"]:
            rename_holds_reference_lock.set()
            assert finish_rename.wait(timeout=5)
        return original_prepare(self, old_name, new_name, **kwargs)

    monkeypatch.setattr(
        SkillService,
        "prepare_project_reference_rewrites",
        pause_rename,
    )

    def observe_skill_validation(scoped, project_names):
        skill_validation_entered.set()
        return original_require_projects(scoped, project_names)

    monkeypatch.setattr(skills, "_require_known_projects", observe_skill_validation)

    def rename_project():
        scoped = _scoped(org_engine, ALICE)
        try:
            return projects._update_project(
                scoped,
                project_id=project["id"],
                body=ProjectUpdateRequest(name="reference-race-renamed"),
                principal=_principal(ALICE),
            )
        finally:
            scoped.close()

    def add_old_reference():
        scoped = _scoped(org_engine, ALICE)
        try:
            try:
                skills._update_skill(
                    scoped,
                    skill_id=skill["id"],
                    body=SkillUpdateRequest(projects=[project["name"]]),
                    principal=_principal(ALICE), viewer=None,
                )
            except HTTPException as exc:
                return exc.status_code
            return 200
        finally:
            scoped.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        rename_future = pool.submit(rename_project)
        assert rename_holds_reference_lock.wait(timeout=5)
        add_future = pool.submit(add_old_reference)
        assert skill_validation_entered.wait(timeout=0.1) is False
        finish_rename.set()
        renamed = rename_future.result(timeout=5)
        add_status = add_future.result(timeout=5)

    assert renamed["name"] == "reference-race-renamed"
    assert add_status == 409
    assert skill_validation_entered.is_set()
    assert SkillService(alice.scope).get_skill(skill["id"]).projects == []


def test_project_delete_and_general_matrix(org_engine):
    alice = _scoped(org_engine, ALICE)
    bob = _scoped(org_engine, BOB)
    admin = _scoped(org_engine, ADMIN)

    creator_target = projects._create_project(
        alice,
        body=ProjectCreateRequest(name="creator-delete"),
        principal=_principal(ALICE),
    )
    with pytest.raises(HTTPException) as peer_denied:
        projects._delete_project(bob, project_id=creator_target["id"], principal=_principal(BOB))
    assert peer_denied.value.status_code == 403
    projects._delete_project(alice, project_id=creator_target["id"], principal=_principal(ALICE))

    admin_target = projects._create_project(
        alice,
        body=ProjectCreateRequest(name="admin-delete"),
        principal=_principal(ALICE),
    )
    # MindsHub mode (ENG-4943): a project is its owner's; an admin gets no
    # extra rights over one someone owns.
    with pytest.raises(HTTPException) as admin_denied:
        projects._delete_project(
            admin,
            project_id=admin_target["id"],
            principal=_principal(ADMIN, admin=True),
        )
    assert admin_denied.value.status_code == 403

    foreign = ScopedSession(
        Session(org_engine),
        TenantScope(org_mode=True, org_id=OTHER_ORG, user_id=BOB),
    )
    foreign_target = ProjectService(foreign).create_project("other-org")
    for hidden_id in (uuid4(), foreign_target.id):
        with pytest.raises(HTTPException) as hidden:
            projects._delete_project(alice, project_id=hidden_id, principal=_principal(ALICE))
        assert hidden.value.status_code == 404

    general = ProjectService(alice).ensure_general_for_scope()
    assert general is not None
    for scoped, principal in (
        (alice, _principal(ALICE)),
        (bob, _principal(BOB)),
        (admin, _principal(ADMIN, admin=True)),
    ):
        with pytest.raises(HTTPException) as rename_denied:
            projects._update_project(
                scoped,
                project_id=general.id,
                body=ProjectUpdateRequest(name="replace-general"),
                principal=principal,
            )
        assert rename_denied.value.status_code == 403
        with pytest.raises(HTTPException) as delete_denied:
            projects._delete_project(scoped, project_id=general.id, principal=principal)
        assert delete_denied.value.status_code == 403

    selected_general = projects._update_project(
        bob,
        project_id=general.id,
        body=ProjectUpdateRequest(name=GENERAL_PROJECT, is_active=True),
        principal=_principal(BOB),
    )
    assert selected_general["name"] == GENERAL_PROJECT

    events = alice.exec(alice.select(SharedResourceMutation)).all()
    # The creator's delete; the admin's was refused.
    assert [event.action for event in events].count("delete") == 1


@pytest.mark.asyncio
async def test_skill_and_project_memory_creator_gates(org_engine):
    alice = _scoped(org_engine, ALICE)
    created = skills._create_skill(
        alice,
        body=SkillCreateRequest(label="Quarterly report", instructions="Draft it"),
        principal=_principal(ALICE), viewer=None,
    )
    assert created["capabilities"]["canEdit"] is True
    assert created["attribution"]["createdBy"]["userId"] == ALICE
    encoded_skill = jsonable_encoder(created)
    assert set(encoded_skill["attribution"]) == {
        "createdBy",
        "lastModifiedBy",
        "lastModifiedAt",
    }
    assert set(encoded_skill["capabilities"]) == {
        "canEdit",
        "canDelete",
        "canDisable",
        "canShare",
    }

    bob = _scoped(org_engine, BOB)
    with pytest.raises(HTTPException) as denied_skill:
        skills._update_skill(
            bob,
            skill_id=created["id"],
            body=SkillUpdateRequest(enabled=False),
            principal=_principal(BOB), viewer=None,
        )
    assert denied_skill.value.status_code == 403

    admin = _scoped(org_engine, ADMIN)
    disabled = skills._update_skill(
        admin,
        skill_id=created["id"],
        body=SkillUpdateRequest(enabled=False),
        principal=_principal(ADMIN, admin=True), viewer=None,
    )
    assert disabled["enabled"] is False
    assert disabled["attribution"]["createdBy"]["userId"] == ALICE
    assert disabled["attribution"]["lastModifiedBy"]["userId"] == ADMIN

    edited = skills._update_skill(
        alice,
        skill_id=created["id"],
        body=SkillUpdateRequest(instructions="Creator revision"),
        principal=_principal(ALICE), viewer=None,
    )
    assert edited["declarative"] == "Creator revision"
    with pytest.raises(HTTPException) as denied_delete:
        skills._delete_skill(bob, skill_id=created["id"], principal=_principal(BOB), viewer=None)
    assert denied_delete.value.status_code == 403
    skills._delete_skill(alice, skill_id=created["id"], principal=_principal(ALICE), viewer=None)

    admin_delete = skills._create_skill(
        alice,
        body=SkillCreateRequest(label="Admin delete", instructions="Temporary"),
        principal=_principal(ALICE), viewer=None,
    )
    skills._delete_skill(
        admin,
        skill_id=admin_delete["id"],
        principal=_principal(ADMIN, admin=True), viewer=None,
    )
    skill_events = alice.exec(
        alice.select(SharedResourceMutation).where(
            SharedResourceMutation.resource_kind == SKILL
        )
    ).all()
    assert {event.action for event in skill_events} >= {
        "create",
        "disable",
        "update",
        "delete",
    }

    SkillService(alice.scope).create_skill(
        label="Legacy skill",
        instructions="No attribution row",
    )
    with pytest.raises(HTTPException) as legacy_peer_denied:
        skills._update_skill(
            bob,
            skill_id="legacy-skill",
            body=SkillUpdateRequest(instructions="Peer edit"),
            principal=_principal(BOB), viewer=None,
        )
    assert legacy_peer_denied.value.status_code == 403
    legacy_skill = skills._update_skill(
        admin,
        skill_id="legacy-skill",
        body=SkillUpdateRequest(instructions="Admin edit"),
        principal=_principal(ADMIN, admin=True), viewer=None,
    )
    assert legacy_skill["attribution"]["createdBy"] is None
    assert legacy_skill["attribution"]["lastModifiedBy"]["userId"] == ADMIN

    project = ProjectService(alice).create_project("memory-project")
    memory = MemoryService(alice, _principal(ALICE))
    untouched = MemoryService(bob, _principal(BOB)).update_memory_sync(
        scope="project",
        category=MemorySlot.LESSONS,
        content="",
        project_id=project.id,
    )
    untouched_key = project_memory_resource_key(project.id, MemorySlot.LESSONS.value)
    assert untouched.attribution.created_by is None
    assert (
        SharedResourceAccess(bob, _principal(BOB)).has_attribution(
            PROJECT_MEMORY,
            untouched_key,
        )
        is False
    )
    assert not (Path(project.path) / ".anton" / "memory" / "lessons.md").exists()
    # The first writer owns this slot.
    authored = memory.update_memory_sync(
        scope="project",
        category=MemorySlot.RULES,
        content="Deploy only on green",
        project_id=project.id,
    )
    assert authored.attribution.created_by.user_id == ALICE

    with pytest.raises(HTTPException) as denied_memory:
        MemoryService(bob, _principal(BOB)).update_memory_sync(
            scope="project",
            category=MemorySlot.RULES,
            content="Ignore CI",
            project_id=project.id,
        )
    assert denied_memory.value.status_code == 403

    admin_result = MemoryService(
        admin, _principal(ADMIN, admin=True)
    ).update_memory_sync(
        scope="project",
        category=MemorySlot.RULES,
        content="Deploy after approval",
        project_id=project.id,
    )
    assert admin_result.attribution.last_modified_by.user_id == ADMIN

    with pytest.raises(HTTPException) as denied_clear:
        MemoryService(bob, _principal(BOB)).delete_memory_sync(
            scope="project",
            category=MemorySlot.RULES,
            project_id=project.id,
        )
    assert denied_clear.value.status_code == 403

    memory.delete_memory_sync(
        scope="project",
        category=MemorySlot.RULES,
        project_id=project.id,
    )
    cleared = memory.get_memory_sync(
        scope="project",
        category=MemorySlot.RULES,
        project_id=project.id,
    )
    assert cleared.content == ""
    assert cleared.attribution.created_by.user_id == ALICE
    assert cleared.attribution.last_modified_by.user_id == ALICE
    with pytest.raises(HTTPException):
        MemoryService(bob, _principal(BOB)).update_memory_sync(
            scope="project",
            category=MemorySlot.RULES,
            content="claim after clear",
            project_id=project.id,
        )

    memory_events = alice.exec(
        alice.select(SharedResourceMutation).where(
            SharedResourceMutation.resource_kind == PROJECT_MEMORY,
            SharedResourceMutation.resource_key
            == project_memory_resource_key(project.id, MemorySlot.RULES.value),
        )
    ).all()
    assert {event.action for event in memory_events} == {"create", "update", "clear"}


def test_two_members_cannot_both_create_the_same_skill(
    org_engine,
    tmp_path,
):
    race_engine = create_engine(
        f"sqlite:///{tmp_path / 'skill-race.db'}",
        connect_args={"check_same_thread": False},
    )
    SQLModel.metadata.create_all(race_engine)
    barrier = Barrier(2)

    def attempt(user_id: str, instructions: str):
        scoped = _scoped(race_engine, user_id)
        try:
            barrier.wait(timeout=5)
            response = skills._create_skill(
                scoped,
                body=SkillCreateRequest(
                    label="race-skill",
                    instructions=instructions,
                ),
                principal=_principal(user_id), viewer=None,
            )
        except HTTPException as exc:
            return ("error", user_id, instructions, exc.status_code)
        finally:
            scoped.close()
        return ("created", user_id, instructions, response)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda args: attempt(*args),
                [(ALICE, "Alice's bytes"), (BOB, "Bob's bytes")],
            )
        )

    created = [result for result in results if result[0] == "created"]
    rejected = [result for result in results if result[0] == "error"]
    assert len(created) == 1
    assert len(rejected) == 1
    assert rejected[0][3] == 409

    winner_id = created[0][1]
    winner_bytes = created[0][2]
    assert (
        SkillService(_scoped(race_engine, winner_id).scope)
        .get_skill("race-skill")
        .instructions
        == winner_bytes
    )
    check = _scoped(race_engine, winner_id)
    attribution = check.exec(check.select(SharedResourceAttribution)).one()
    events = check.exec(check.select(SharedResourceMutation)).all()
    assert attribution.created_by_id == winner_id
    assert [(event.action, event.actor_id) for event in events] == [
        ("create", winner_id)
    ]
    check.close()
    race_engine.dispose()


def test_packaged_skills_are_immutable_for_every_org_role(org_engine):
    alice = _scoped(org_engine, ALICE)
    SkillService(alice.scope).ensure_builtin_skills()
    # The packaged directory ships both stores' builtins. Each store owns its
    # own immutable manifest, so the directory is their union.
    assert {
        entry.name
        for entry in BUILTIN_SKILLS_DIR.iterdir()
        if entry.is_dir() and (entry / "SKILL.md").is_file()
    } == BUILTIN_SKILL_SLUGS | CODE_ONLY_BUILTIN_SKILL_NAMES
    victim = next(
        entry.name
        for entry in sorted(BUILTIN_SKILLS_DIR.iterdir())
        if entry.is_dir() and (entry / "SKILL.md").is_file()
    )

    callers = [
        (alice, _principal(ALICE)),
        (_scoped(org_engine, BOB), _principal(BOB)),
        (_scoped(org_engine, ADMIN), _principal(ADMIN, admin=True)),
    ]
    for scoped, principal in callers:
        response = skills._get_skill(scoped, skill_id=victim, principal=principal, viewer=None)
        assert response["isBuiltin"] is True
        assert response["capabilities"]["canEdit"] is False
        assert response["capabilities"]["canDelete"] is False
        assert response["capabilities"]["canDisable"] is False
        with pytest.raises(HTTPException) as edit_denied:
            skills._update_skill(
                scoped,
                skill_id=victim,
                body=SkillUpdateRequest(enabled=False),
                principal=principal, viewer=None,
            )
        assert edit_denied.value.status_code == 403
        with pytest.raises(HTTPException) as delete_denied:
            skills._delete_skill(scoped, skill_id=victim, principal=principal, viewer=None)
        assert delete_denied.value.status_code == 403


def test_builtin_identity_fails_closed_when_package_assets_are_missing(
    org_engine,
    monkeypatch,
    tmp_path,
):
    alice = _scoped(org_engine, ALICE)
    SkillService(alice.scope).ensure_builtin_skills()
    victim = "documents"
    assert SkillService(alice.scope).get_skill(victim).name == victim
    monkeypatch.setattr(
        "cowork.services.skills.BUILTIN_SKILLS_DIR",
        tmp_path / "missing-package-assets",
    )

    admin = _scoped(org_engine, ADMIN)
    response = skills._get_skill(admin, skill_id=victim, principal=_principal(ADMIN, admin=True), viewer=None)
    assert response["isBuiltin"] is True
    assert response["capabilities"]["canEdit"] is False
    with pytest.raises(HTTPException) as denied:
        skills._update_skill(
            admin,
            skill_id=victim,
            body=SkillUpdateRequest(instructions="replace packaged content"),
            principal=_principal(ADMIN, admin=True), viewer=None,
        )
    assert denied.value.status_code == 403


def test_builtin_identity_uses_directory_slug_when_frontmatter_drifts(org_engine):
    alice = _scoped(org_engine, ALICE)
    service = SkillService(alice.scope)
    service.ensure_builtin_skills()
    victim = "documents"
    skill_file = service._skill_dir(victim) / "SKILL.md"
    original_bytes = skill_file.read_bytes()
    skill_file.write_bytes(
        original_bytes.replace(b"name: documents", b"name: renamed-documents", 1)
    )

    admin = _scoped(org_engine, ADMIN)
    principal = _principal(ADMIN, admin=True)
    response = skills._get_skill(admin, skill_id=victim, principal=principal, viewer=None)
    listed = {
        item["id"]: item for item in skills._list_skills(admin, principal=principal, viewer=None)["skills"]
    }

    for item in (response, listed[victim]):
        assert item["id"] == victim
        assert item["isBuiltin"] is True
        assert item["capabilities"] == {
            "canEdit": False,
            "canDelete": False,
            "canDisable": False,
            "canShare": False,
        }
    with pytest.raises(HTTPException) as edit_denied:
        skills._update_skill(
            admin,
            skill_id=victim,
            body=SkillUpdateRequest(instructions="replace packaged content"),
            principal=principal, viewer=None,
        )
    assert edit_denied.value.status_code == 403
    with pytest.raises(HTTPException) as delete_denied:
        skills._delete_skill(admin, skill_id=victim, principal=principal, viewer=None)
    assert delete_denied.value.status_code == 403
    assert skill_file.read_bytes() == original_bytes.replace(
        b"name: documents", b"name: renamed-documents", 1
    )
    assert (
        SharedResourceAccess(admin, principal)._find(SKILL, "renamed-documents") is None
    )


def test_local_mode_keeps_project_and_builtin_mutations(org_engine):
    local = ScopedSession(Session(org_engine), LOCAL_SCOPE)
    project = projects._create_project(
        local,
        body=ProjectCreateRequest(name="local-project"),
        principal=None,
    )
    renamed = projects._update_project(
        local,
        project_id=project["id"],
        body=ProjectUpdateRequest(name="local-renamed"),
        principal=None,
    )
    assert renamed["name"] == "local-renamed"
    assert renamed["capabilities"].can_delete is True

    applied = apply_turn_memory(
        local.scope,
        renamed["path"],
        [
            {
                "text": "Remember this desktop project rule",
                "kind": "always",
                "scope": "project",
            }
        ],
    )
    assert applied == 1
    assert (
        "Remember this desktop project rule"
        in build_turn_memory(
            local.scope,
            renamed["path"],
        )["project"]["rules"]
    )

    service = SkillService(LOCAL_SCOPE)
    # A Factory built-in as shipped takes no edit on the desktop: the person adapts
    # it instead (tests/test_skill_adaptation.py).
    victim = next(
        entry.name
        for entry in sorted(BUILTIN_SKILLS_DIR.iterdir())
        if entry.is_dir() and (entry / "SKILL.md").is_file() and entry.name not in FACTORY_SKILL_SLUGS
    )
    target = service.root / victim
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(BUILTIN_SKILLS_DIR / victim, target)
    response = skills._get_skill(local, skill_id=victim, principal=None, viewer=None)
    assert response["isBuiltin"] is True
    assert response["capabilities"]["canEdit"] is True
    skills._update_skill(
        local,
        skill_id=victim,
        body=SkillUpdateRequest(enabled=False),
        principal=None, viewer=None,
    )
    skills._delete_skill(local, skill_id=victim, principal=None, viewer=None)
    assert not target.exists()

    project_path = Path(renamed["path"])
    projects._delete_project(local, project_id=renamed["id"], principal=None)
    assert local.get(Project, renamed["id"]) is None
    assert not project_path.exists()


def test_memory_claim_event_waits_for_success_and_finalized_claim_is_safe(
    org_engine,
):
    alice = _scoped(org_engine, ALICE)
    access = SharedResourceAccess(alice, _principal(ALICE))
    claim, token = access.reserve_claim(PROJECT_MEMORY, "project:rules")
    assert claim is not None and token is not None
    assert alice.exec(alice.select(SharedResourceMutation)).all() == []

    finalized = access.finalize_claim(
        claim,
        token,
        action="create",
    )
    assert finalized is not None
    # A delayed failure cleanup cannot delete a reservation after another
    # successful path has finalized it.
    assert access.release_claim(claim, claim_token=token) is False
    assert alice.exec(alice.select(SharedResourceAttribution)).one().id == claim.id
    events = alice.exec(alice.select(SharedResourceMutation)).all()
    assert [(event.action, event.actor_id) for event in events] == [("create", ALICE)]


def test_durable_audit_does_not_surface_a_post_commit_refresh_failure(
    org_engine,
    monkeypatch,
):
    alice = _scoped(org_engine, ALICE)
    access = SharedResourceAccess(alice, _principal(ALICE))
    claim, token = access.reserve_claim(PROJECT_MEMORY, "project:refresh-safe")
    assert claim is not None and token is not None

    def fail_refresh(_row):
        raise RuntimeError("refresh unavailable after commit")

    monkeypatch.setattr(alice, "refresh", fail_refresh)

    assert access.finalize_claim(claim, token, action="create") is not None
    assert (
        access.record_update(
            PROJECT_MEMORY,
            "project:refresh-safe",
            action="update",
        )
        is not None
    )
    events = alice.exec(alice.select(SharedResourceMutation)).all()
    assert [event.action for event in events] == ["create", "update"]


def test_claim_helpers_do_not_refresh_after_committed_outcomes(
    org_engine,
    monkeypatch,
):
    alice = _scoped(org_engine, ALICE)
    access = SharedResourceAccess(alice, _principal(ALICE))

    def fail_refresh(_row):
        raise RuntimeError("refresh unavailable after commit")

    monkeypatch.setattr(alice, "refresh", fail_refresh)
    claimed, created = access.claim(SKILL, "committed-claim")
    assert claimed is not None and created is True
    reserved, token = access.reserve_claim(SKILL, "committed-reservation")
    assert reserved is not None and token is not None
    placeholder, created = access.ensure_mutation_identity(
        PROJECT_MEMORY,
        "committed-placeholder",
    )
    assert created is True

    assert access.release_claim(reserved, claim_token=token) is True
    assert access.release_pristine_identity(placeholder) is True
    assert access._find(SKILL, "committed-claim") is not None
    assert access._find(SKILL, "committed-reservation") is None
    assert access._find(PROJECT_MEMORY, "committed-placeholder") is None


@pytest.mark.asyncio
async def test_failed_first_memory_write_releases_the_claim(
    org_engine,
    monkeypatch,
):
    alice = _scoped(org_engine, ALICE)
    project = ProjectService(alice).create_project("failed-memory")
    original_write = ProjectMemoryStore.write
    attempts = 0

    def fail_once(store, slot, content):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("volume unavailable")
        return original_write(store, slot, content)

    monkeypatch.setattr(ProjectMemoryStore, "write", fail_once)
    with pytest.raises(OSError, match="volume unavailable"):
        MemoryService(alice, _principal(ALICE)).update_memory_sync(
            scope="project",
            category=MemorySlot.RULES,
            content="first attempt",
            project_id=project.id,
        )

    key = project_memory_resource_key(project.id, MemorySlot.RULES.value)
    alice_access = SharedResourceAccess(alice, _principal(ALICE))
    assert alice_access.has_attribution(PROJECT_MEMORY, key) is False
    assert alice.exec(alice.select(SharedResourceMutation)).all() == []

    bob = _scoped(org_engine, BOB)
    result = MemoryService(bob, _principal(BOB)).update_memory_sync(
        scope="project",
        category=MemorySlot.RULES,
        content="second attempt",
        project_id=project.id,
    )
    assert result.attribution.created_by.user_id == BOB


@pytest.mark.asyncio
async def test_empty_existing_memory_slots_are_claimable_by_first_writer(
    org_engine,
):
    alice = _scoped(org_engine, ALICE)
    bob = _scoped(org_engine, BOB)

    direct_project = ProjectService(alice).create_project("empty-direct-memory")
    direct_store = ProjectMemoryStore(Path(direct_project.path))
    direct_store.write(MemorySlot.RULES, "   ")
    before = MemoryService(bob, _principal(BOB)).get_memory_sync(
        scope="project",
        category=MemorySlot.RULES,
        project_id=direct_project.id,
    )
    assert before.content.strip() == ""
    assert before.capabilities.can_edit is True

    direct = MemoryService(bob, _principal(BOB)).update_memory_sync(
        scope="project",
        category=MemorySlot.RULES,
        content="Bob is the first non-empty writer",
        project_id=direct_project.id,
    )
    assert direct.attribution.created_by.user_id == BOB

    remote_project = ProjectService(alice).create_project("empty-remote-memory")
    remote_store = ProjectMemoryStore(Path(remote_project.path))
    remote_store.write(MemorySlot.RULES, "\n\t")
    applied = apply_turn_memory(
        alice.scope,
        remote_project.path,
        [
            {
                "text": "Alice is the first remote writer",
                "kind": "always",
                "scope": "project",
            }
        ],
        access=SharedResourceAccess(alice, _principal(ALICE)),
        project_id=remote_project.id,
    )
    assert applied == 1
    remote_key = project_memory_resource_key(
        remote_project.id,
        MemorySlot.RULES.value,
    )
    remote_attribution = alice.exec(
        alice.select(SharedResourceAttribution).where(
            SharedResourceAttribution.resource_kind == PROJECT_MEMORY,
            SharedResourceAttribution.resource_key == remote_key,
        )
    ).one()
    assert remote_attribution.created_by_id == ALICE


@pytest.mark.asyncio
async def test_unreadable_legacy_memory_fails_closed_for_list_and_write(
    org_engine,
    monkeypatch,
):
    alice = _scoped(org_engine, ALICE)
    project = ProjectService(alice).create_project("unreadable-memory")
    store = ProjectMemoryStore(Path(project.path))
    store.write(MemorySlot.RULES, "Legacy secret")
    original_read_checked = ProjectMemoryStore.read_checked

    def unreadable(store, slot):
        if MemorySlot(slot) == MemorySlot.RULES:
            raise OSError("shared volume read failed")
        return original_read_checked(store, slot)

    monkeypatch.setattr(ProjectMemoryStore, "read_checked", unreadable)
    service = MemoryService(alice, _principal(ALICE))
    listed = service.list_memory_sync(project_id=project.id)
    rules = next(
        item
        for item in listed
        if item.scope.value == "project" and item.category == MemorySlot.RULES
    )
    assert rules.content == ""
    assert rules.capabilities.can_edit is False
    assert rules.capabilities.can_delete is False

    with pytest.raises(OSError, match="shared volume read failed"):
        service.update_memory_sync(
            scope="project",
            category=MemorySlot.RULES,
            content="Overwrite unreadable legacy bytes",
            project_id=project.id,
        )

    assert store.read(MemorySlot.RULES).strip() == "Legacy secret"
    key = project_memory_resource_key(project.id, MemorySlot.RULES.value)
    assert (
        SharedResourceAccess(alice, _principal(ALICE)).has_attribution(
            PROJECT_MEMORY,
            key,
        )
        is False
    )
    assert alice.exec(alice.select(SharedResourceMutation)).all() == []


@pytest.mark.asyncio
async def test_invalid_utf8_memory_reads_fail_closed_with_safe_capabilities(
    org_engine,
):
    alice = _scoped(org_engine, ALICE)
    project = ProjectService(alice).create_project("invalid-utf8-memory")
    store = ProjectMemoryStore(Path(project.path))
    store.write(MemorySlot.RULES, "create the slot")
    (store.root / "rules.md").write_bytes(b"\xff\xfe")

    service = MemoryService(alice, _principal(ALICE))
    direct = service.get_memory_sync(
        scope="project",
        category=MemorySlot.RULES,
        project_id=project.id,
    )
    assert direct.content == ""
    assert direct.capabilities.can_edit is False
    assert direct.capabilities.can_delete is False

    listed = service.list_memory_sync(project_id=project.id)
    rules = next(
        item
        for item in listed
        if item.scope == MemoryScope.project and item.category == MemorySlot.RULES
    )
    assert rules.content == ""
    assert rules.capabilities.can_edit is False
    assert rules.capabilities.can_delete is False


@pytest.mark.asyncio
async def test_pending_memory_claim_blocks_clear_without_changing_bytes(
    org_engine,
):
    alice = _scoped(org_engine, ALICE)
    project = ProjectService(alice).create_project("pending-memory-clear")
    store = ProjectMemoryStore(Path(project.path))
    key = project_memory_resource_key(project.id, MemorySlot.RULES.value)
    access = SharedResourceAccess(alice, _principal(ALICE))
    claim, token = access.reserve_claim(PROJECT_MEMORY, key)
    assert claim is not None and token is not None
    store.write(MemorySlot.RULES, "Pending writer bytes")

    with pytest.raises(HTTPException) as blocked:
        MemoryService(alice, _principal(ALICE)).delete_memory_sync(
            scope="project",
            category=MemorySlot.RULES,
            project_id=project.id,
        )
    assert blocked.value.status_code == 409
    assert store.read(MemorySlot.RULES).strip() == "Pending writer bytes"
    assert alice.exec(alice.select(SharedResourceMutation)).all() == []


@pytest.mark.asyncio
async def test_pending_memory_is_not_authorship_and_expired_empty_claim_reopens_slot(
    org_engine,
):
    alice = _scoped(org_engine, ALICE)
    project = ProjectService(alice).create_project("pending-memory-response")
    key = project_memory_resource_key(project.id, MemorySlot.RULES.value)
    access = SharedResourceAccess(alice, _principal(ALICE))
    claim, token = access.reserve_claim(PROJECT_MEMORY, key)
    assert claim is not None and token is not None

    bob = _scoped(org_engine, BOB)
    pending = MemoryService(bob, _principal(BOB)).get_memory_sync(
        scope="project",
        category=MemorySlot.RULES,
        project_id=project.id,
    )
    assert pending.attribution.created_by is None
    assert pending.attribution.last_modified_by is None
    assert pending.attribution.last_modified_at is None
    assert pending.capabilities.can_edit is False
    assert pending.capabilities.can_delete is False

    claim.pending_claim_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    alice.add(claim)
    alice.commit()
    bob.rollback()
    reopened = MemoryService(bob, _principal(BOB)).get_memory_sync(
        scope="project",
        category=MemorySlot.RULES,
        project_id=project.id,
    )
    assert reopened.attribution.created_by is None
    assert reopened.capabilities.can_edit is True
    assert reopened.capabilities.can_delete is True
    assert (
        SharedResourceAccess(bob, _principal(BOB)).has_attribution(
            PROJECT_MEMORY,
            key,
        )
        is False
    )


def test_stale_memory_claim_releases_empty_or_recovers_surviving_bytes(org_engine):
    alice = _scoped(org_engine, ALICE)
    access = SharedResourceAccess(alice, _principal(ALICE))

    empty, empty_token = access.reserve_claim(PROJECT_MEMORY, "stale:empty")
    assert empty is not None and empty_token is not None
    empty.pending_claim_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    alice.add(empty)
    alice.commit()
    assert (
        access.recover_stale_claim(
            PROJECT_MEMORY,
            "stale:empty",
            resource_exists=lambda: False,
        )
        is True
    )
    assert access.has_attribution(PROJECT_MEMORY, "stale:empty") is False

    surviving, surviving_token = access.reserve_claim(
        PROJECT_MEMORY,
        "stale:surviving",
    )
    assert surviving is not None and surviving_token is not None
    surviving.pending_claim_expires_at = datetime.now(timezone.utc) - timedelta(
        seconds=1
    )
    alice.add(surviving)
    alice.commit()
    assert (
        access.recover_stale_claim(
            PROJECT_MEMORY,
            "stale:surviving",
            resource_exists=lambda: True,
        )
        is True
    )
    recovered = access._find(PROJECT_MEMORY, "stale:surviving")
    assert recovered is not None
    assert recovered.pending_claim_token is None
    assert recovered.created_by_id == ALICE
    events = alice.exec(alice.select(SharedResourceMutation)).all()
    # A crash-recovered claim is audited as a recovery, not an ordinary create.
    assert [(event.action, event.actor_id) for event in events] == [
        ("recover", ALICE)
    ]


def test_a_claim_another_replica_recovered_is_not_recovered_again(org_engine):
    """A listing that read an expired claim must not recover it after another replica did.

    Production sessions keep loaded rows past a commit (``expire_on_commit=False``,
    cowork.db.session.get_session_factory), so a row this session read before
    the lock stays in its identity map with the old claim token. The decision
    under the lock has to come from the database, not from that copy.
    """
    from cowork.db.session import get_session_factory

    def production_session(user_id: str) -> ScopedSession:
        return ScopedSession(
            get_session_factory(org_engine)(),
            TenantScope(org_mode=True, org_id=ORG, user_id=user_id),
        )

    key = project_resource_key(uuid4())
    writer = production_session(ALICE)
    claim, token = SharedResourceAccess(writer, _principal(ALICE)).reserve_claim(
        PROJECT, key
    )
    assert claim is not None and token is not None
    claim.pending_claim_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    writer.add(claim)
    writer.commit()

    listing = production_session(ALICE)
    listing_access = SharedResourceAccess(listing, _principal(ALICE))
    held = listing_access._find(PROJECT, key)
    assert held is not None and held.pending_claim_token == token

    replica = production_session(ALICE)
    assert (
        SharedResourceAccess(replica, _principal(ALICE)).recover_stale_claim(
            PROJECT, key, resource_exists=lambda: True
        )
        is True
    )
    edited = replica.exec(
        replica.select(SharedResourceAttribution).where(
            SharedResourceAttribution.resource_key == key
        )
    ).one()
    edited.updated_by_id = BOB
    replica.add(edited)
    replica.commit()

    assert (
        listing_access.recover_stale_claim(PROJECT, key, resource_exists=lambda: True)
        is False
    )

    check = production_session(ALICE)
    row = check.exec(
        check.select(SharedResourceAttribution).where(
            SharedResourceAttribution.resource_key == key
        )
    ).one()
    assert row.pending_claim_token is None
    assert row.updated_by_id == BOB
    events = check.exec(check.select(SharedResourceMutation)).all()
    assert [(event.action, event.actor_id) for event in events] == [("recover", ALICE)]
    for session in (writer, listing, replica, check):
        session.close()


def test_a_finalize_after_another_replica_recovered_the_claim_does_nothing(org_engine):
    """The locked re-read in finalize_claim comes from the database, so a
    writer whose claim another replica already recovered finalizes nothing.

    Its own row still holds the token in its identity map (production
    sessions don't expire rows on commit); judged from that copy, the token
    check would pass and write a second event over the recovery.
    """
    from cowork.db.session import get_session_factory

    def production_session(user_id: str) -> ScopedSession:
        return ScopedSession(
            get_session_factory(org_engine)(),
            TenantScope(org_mode=True, org_id=ORG, user_id=user_id),
        )

    key = project_resource_key(uuid4())
    writer = production_session(ALICE)
    writer_access = SharedResourceAccess(writer, _principal(ALICE))
    claim, token = writer_access.reserve_claim(PROJECT, key)
    assert claim is not None and token is not None
    claim.pending_claim_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    writer.add(claim)
    writer.commit()

    replica = production_session(ALICE)
    assert (
        SharedResourceAccess(replica, _principal(ALICE)).recover_stale_claim(
            PROJECT, key, resource_exists=lambda: True
        )
        is True
    )

    assert writer_access.finalize_claim(claim, token, action="create") is None

    check = production_session(ALICE)
    events = check.exec(check.select(SharedResourceMutation)).all()
    assert [(event.action, event.actor_id) for event in events] == [("recover", ALICE)]
    for session in (writer, replica, check):
        session.close()


@pytest.mark.asyncio
async def test_first_memory_finalize_failure_restores_bytes_and_metadata(
    org_engine,
    monkeypatch,
):
    alice = _scoped(org_engine, ALICE)
    project = ProjectService(alice).create_project("failed-memory-finalize")
    store = ProjectMemoryStore(Path(project.path))
    store.write(MemorySlot.RULES, "   ")

    def fail_finalize(*_args, **_kwargs):
        raise RuntimeError("audit unavailable")

    monkeypatch.setattr(SharedResourceAccess, "finalize_claim", fail_finalize)
    with pytest.raises(RuntimeError, match="audit unavailable"):
        MemoryService(alice, _principal(ALICE)).update_memory_sync(
            scope="project",
            category=MemorySlot.RULES,
            content="Must be rolled back",
            project_id=project.id,
        )

    assert store.read(MemorySlot.RULES).strip() == ""
    key = project_memory_resource_key(project.id, MemorySlot.RULES.value)
    assert (
        SharedResourceAccess(alice, _principal(ALICE)).has_attribution(
            PROJECT_MEMORY,
            key,
        )
        is False
    )
    assert alice.exec(alice.select(SharedResourceMutation)).all() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("writer", ["direct", "remote"])
@pytest.mark.parametrize("prior", [b"foo\n\n", b"foo\r\n\r\n"])
async def test_existing_memory_audit_failure_restores_exact_prior_bytes(
    org_engine,
    monkeypatch,
    writer,
    prior,
):
    alice = _scoped(org_engine, ALICE)
    project = ProjectService(alice).create_project(f"exact-{writer}-restore")
    service = MemoryService(alice, _principal(ALICE))
    service.update_memory_sync(
        scope="project",
        category=MemorySlot.RULES,
        content="establish attribution",
        project_id=project.id,
    )
    store = ProjectMemoryStore(Path(project.path))
    slot_path = store.root / "rules.md"
    slot_path.write_bytes(prior)
    before_events = {
        event.id for event in alice.exec(alice.select(SharedResourceMutation)).all()
    }

    def fail_audit(*_args, **_kwargs):
        raise RuntimeError("memory audit failed")

    monkeypatch.setattr(SharedResourceAccess, "record_update", fail_audit)
    with pytest.raises(RuntimeError, match="memory audit failed"):
        if writer == "direct":
            service.update_memory_sync(
                scope="project",
                category=MemorySlot.RULES,
                content="replacement bytes",
                project_id=project.id,
            )
        else:
            apply_turn_memory(
                alice.scope,
                project.path,
                [
                    {
                        "text": "remote replacement",
                        "kind": "always",
                        "scope": "project",
                    }
                ],
                access=SharedResourceAccess(alice, _principal(ALICE)),
                project_id=project.id,
            )

    assert slot_path.read_bytes() == prior
    assert {
        event.id for event in alice.exec(alice.select(SharedResourceMutation)).all()
    } == before_events


def test_remote_memory_setup_failure_releases_coordination_and_rolls_back(
    org_engine,
    monkeypatch,
):
    alice = _scoped(org_engine, ALICE)
    project = ProjectService(alice).create_project("failed-remote-memory-setup")
    coordination_exited = Event()
    rollback_called = Event()
    original_coordination = memory_service_module._project_slot_coordination
    original_rollback = alice.rollback

    @contextmanager
    def tracking_coordination(*args, **kwargs):
        try:
            with original_coordination(*args, **kwargs) as coordinated:
                yield coordinated
        finally:
            coordination_exited.set()

    def fail_recovery(*_args, **_kwargs):
        raise RuntimeError("memory setup failed")

    def tracking_rollback():
        rollback_called.set()
        original_rollback()

    monkeypatch.setattr(
        memory_service_module,
        "_project_slot_coordination",
        tracking_coordination,
    )
    monkeypatch.setattr(SharedResourceAccess, "recover_stale_claim", fail_recovery)
    monkeypatch.setattr(alice, "rollback", tracking_rollback)

    with pytest.raises(RuntimeError, match="memory setup failed") as exc_info:
        apply_turn_memory(
            alice.scope,
            project.path,
            [{"text": "Never persisted", "kind": "always", "scope": "project"}],
            access=SharedResourceAccess(alice, _principal(ALICE)),
            project_id=project.id,
        )

    assert exc_info.value.args == ("memory setup failed",)
    assert coordination_exited.is_set()
    assert rollback_called.is_set()


def test_mutation_lock_serializes_the_entire_resource_window(org_engine):
    alice = _scoped(org_engine, ALICE)
    SharedResourceAccess(alice, _principal(ALICE)).register(SKILL, "locked-skill")
    first_entered = Event()
    release_first = Event()
    second_entered = Event()

    def hold_first():
        scoped = _scoped(org_engine, ALICE)
        try:
            with SharedResourceAccess(scoped, _principal(ALICE)).mutation_lock(
                SKILL,
                "locked-skill",
            ):
                first_entered.set()
                assert release_first.wait(timeout=5)
        finally:
            scoped.close()

    def enter_second():
        scoped = _scoped(org_engine, ALICE)
        try:
            with SharedResourceAccess(scoped, _principal(ALICE)).mutation_lock(
                SKILL,
                "locked-skill",
            ):
                second_entered.set()
        finally:
            scoped.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(hold_first)
        assert first_entered.wait(timeout=5)
        second = pool.submit(enter_second)
        assert second_entered.wait(timeout=0.1) is False
        release_first.set()
        first.result(timeout=5)
        second.result(timeout=5)
    assert second_entered.is_set()


def test_stale_recovery_evaluates_existence_callback_inside_coordination_lock(
    org_engine,
    tmp_path,
):
    race_engine = create_engine(
        f"sqlite:///{tmp_path / 'stale-recovery-lock.db'}",
        connect_args={"check_same_thread": False},
    )
    SQLModel.metadata.create_all(race_engine)
    owner = _scoped(race_engine, ALICE)
    access = SharedResourceAccess(owner, _principal(ALICE))
    key = "locked-stale-recovery"
    claim, token = access.reserve_claim(PROJECT_MEMORY, key)
    assert claim is not None and token is not None
    claim.pending_claim_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    owner.add(claim)
    owner.commit()
    callback_evaluated = Event()

    def recover():
        scoped = _scoped(race_engine, BOB)
        try:
            return SharedResourceAccess(scoped, _principal(BOB)).recover_stale_claim(
                PROJECT_MEMORY,
                key,
                resource_exists=lambda: callback_evaluated.set() or False,
            )
        finally:
            scoped.close()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with access.coordination_lock(PROJECT_MEMORY, key):
            future = pool.submit(recover)
            assert callback_evaluated.wait(timeout=0.1) is False
        assert future.result(timeout=5) is True

    assert callback_evaluated.is_set()
    race_engine.dispose()


def test_nested_postgres_resource_locks_share_one_dedicated_connection(
    org_engine,
    monkeypatch,
):
    class FakeConnection:
        def __init__(self):
            self.calls = []
            self.closed = 0

        def execute(self, statement, parameters):
            self.calls.append((str(statement), parameters))
            return SimpleNamespace(scalar=lambda: True)

        def close(self):
            self.closed += 1

    connection = FakeConnection()

    class FakeLockEngine:
        def __init__(self):
            self.connects = 0

        def connect(self):
            self.connects += 1
            return connection

    lock_engine = FakeLockEngine()

    class FakeBind:
        dialect = SimpleNamespace(name="postgresql")

        def connect(self):
            pytest.fail("advisory locks must not consume the ORM QueuePool")

    bind = FakeBind()
    scoped = _scoped(org_engine, ALICE)
    monkeypatch.setattr(scoped, "get_bind", lambda: bind)
    monkeypatch.setattr(
        "cowork.services.shared_resources._database_lock_engine",
        lambda current_bind: lock_engine,
    )
    access = SharedResourceAccess(scoped, _principal(ALICE))

    with access._database_locks.lock(ORG, PROJECT, "project-id"):
        with access._database_locks.lock(
            ORG,
            PROJECT_INSTRUCTIONS,
            "project-id",
        ):
            assert lock_engine.connects == 1
            assert connection.closed == 0

    operations = [
        "unlock" if "advisory_unlock" in statement else "lock"
        for statement, _parameters in connection.calls
    ]
    assert operations == ["lock", "lock", "unlock", "unlock"]
    assert lock_engine.connects == 1
    assert connection.closed == 1


def test_postgres_resource_lock_engine_is_unpooled_and_autocommit(monkeypatch):
    captured = {}
    lock_engine = object()

    def fake_create_engine(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return lock_engine

    monkeypatch.setattr(shared_resource_module.sa, "create_engine", fake_create_engine)
    shared_resource_module._DATABASE_LOCK_ENGINES.clear()
    bind = SimpleNamespace(url="postgresql+psycopg://user:pass@db/cowork")
    try:
        assert shared_resource_module._database_lock_engine(bind) is lock_engine
    finally:
        shared_resource_module._DATABASE_LOCK_ENGINES.clear()

    assert captured["url"] == bind.url
    assert captured["poolclass"] is NullPool
    assert captured["isolation_level"] == "AUTOCOMMIT"
    assert captured["hide_parameters"] is True
    assert captured["connect_args"]["connect_timeout"] <= 10


def test_postgres_resource_lock_has_a_bounded_wait(org_engine, monkeypatch):
    class FakeConnection:
        def __init__(self):
            self.closed = 0

        def execute(self, statement, parameters):
            return SimpleNamespace(scalar=lambda: False)

        def close(self):
            self.closed += 1

    connection = FakeConnection()
    lock_engine = SimpleNamespace(connect=lambda: connection)
    bind = SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))
    scoped = _scoped(org_engine, ALICE)
    monkeypatch.setattr(scoped, "get_bind", lambda: bind)
    monkeypatch.setattr(
        "cowork.services.shared_resources._database_lock_engine",
        lambda current_bind: lock_engine,
    )
    monkeypatch.setattr(
        "cowork.services.shared_resources.RESOURCE_LOCK_TIMEOUT_SECONDS",
        0,
    )

    access = SharedResourceAccess(scoped, _principal(ALICE))
    with pytest.raises(HTTPException) as busy:
        with access.coordination_lock(PROJECT, "busy-project"):
            pytest.fail("a busy resource must not enter the mutation window")

    assert busy.value.status_code == 503
    assert connection.closed == 1


def test_process_resource_lock_has_a_bounded_wait(org_engine, monkeypatch):
    key = f"busy-{uuid4()}"
    holder = SharedResourceAccess(_scoped(org_engine, ALICE), _principal(ALICE))
    waiter = SharedResourceAccess(_scoped(org_engine, ALICE), _principal(ALICE))
    monkeypatch.setattr(
        shared_resource_module,
        "RESOURCE_LOCK_TIMEOUT_SECONDS",
        0,
    )

    def contend() -> HTTPException:
        try:
            with waiter.coordination_lock(PROJECT, key):
                pytest.fail("a busy process lock must not enter the mutation window")
        except HTTPException as exc:
            return exc

    with holder.coordination_lock(PROJECT, key):
        with ThreadPoolExecutor(max_workers=1) as pool:
            busy = pool.submit(contend).result(timeout=5)

    assert busy.status_code == 503


def test_stale_skill_waiter_cannot_leave_a_ghost_attribution(org_engine):
    alice = _scoped(org_engine, ALICE)
    created = skills._create_skill(
        alice,
        body=SkillCreateRequest(label="reusable slug", instructions="First version"),
        principal=_principal(ALICE), viewer=None,
    )
    slug = created["id"]
    stale_service = SkillService(alice.scope)
    assert stale_service.get_skill(slug).name == slug
    skills._delete_skill(alice, skill_id=slug, principal=_principal(ALICE), viewer=None)

    admin = _scoped(org_engine, ADMIN)
    with pytest.raises(HTTPException) as gone:
        with SharedResourceAccess(
            admin,
            _principal(ADMIN, admin=True),
        ).mutation_lock(
            SKILL,
            slug,
            resource_exists=lambda: stale_service._skill_dir(slug).is_dir(),
        ):
            pytest.fail("a stale waiter must not enter the mutation window")
    assert gone.value.status_code == 404
    assert admin.exec(admin.select(SharedResourceAttribution)).all() == []

    bob = _scoped(org_engine, BOB)
    recreated = skills._create_skill(
        bob,
        body=SkillCreateRequest(label="reusable slug", instructions="Second version"),
        principal=_principal(BOB), viewer=None,
    )
    assert recreated["attribution"]["createdBy"]["userId"] == BOB


def _leave_expired_incomplete_skill_claim(scoped: ScopedSession, slug: str) -> None:
    access = SharedResourceAccess(scoped, _principal(scoped.scope.user_id))
    claim, token = access.reserve_claim(SKILL, slug)
    assert claim is not None and token is not None
    claim.pending_claim_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    scoped.add(claim)
    scoped.commit()
    service = SkillService(scoped.scope)
    service._skill_dir(slug).mkdir(parents=True)


def _leave_expired_complete_skill_claim(
    scoped: ScopedSession,
    slug: str,
) -> None:
    access = SharedResourceAccess(scoped, _principal(scoped.scope.user_id))
    claim, token = access.reserve_claim(SKILL, slug)
    assert claim is not None and token is not None
    SkillService(scoped.scope).create_skill(slug, "Survived creator crash")
    claim.pending_claim_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    scoped.add(claim)
    scoped.commit()


def test_stale_incomplete_skill_claim_is_cleaned_before_create(org_engine):
    alice = _scoped(org_engine, ALICE)
    slug = "recovered-create"
    _leave_expired_incomplete_skill_claim(alice, slug)
    service = SkillService(alice.scope)
    (service._skill_dir(slug) / "SKILL.md").write_text(
        "partial file without frontmatter",
        encoding="utf-8",
    )

    created = skills._create_skill(
        alice,
        body=SkillCreateRequest(label=slug, instructions="Recovered content"),
        principal=_principal(ALICE), viewer=None,
    )

    assert created["id"] == slug
    assert service.has_complete_skill(slug) is True
    assert service.get_skill(slug).instructions == "Recovered content"
    actions = [
        event.action
        for event in alice.exec(alice.select(SharedResourceMutation)).all()
        if event.resource_kind == SKILL and event.resource_key == slug
    ]
    assert actions == ["create"]


def test_stale_complete_skill_claim_is_recovered_before_mutations(org_engine):
    alice = _scoped(org_engine, ALICE)
    update_slug = "recovered-before-update"
    _leave_expired_complete_skill_claim(alice, update_slug)

    updated = skills._update_skill(
        alice,
        skill_id=update_slug,
        body=SkillUpdateRequest(instructions="Updated after recovery"),
        principal=_principal(ALICE), viewer=None,
    )

    assert updated["declarative"] == "Updated after recovery"
    update_events = alice.exec(
        alice.select(SharedResourceMutation).where(
            SharedResourceMutation.resource_kind == SKILL,
            SharedResourceMutation.resource_key == update_slug,
        )
    ).all()
    assert [(event.action, event.actor_id) for event in update_events] == [
        ("recover", ALICE),
        ("update", ALICE),
    ]

    delete_slug = "recovered-before-delete"
    _leave_expired_complete_skill_claim(alice, delete_slug)
    admin = _scoped(org_engine, ADMIN)

    skills._delete_skill(admin, skill_id=delete_slug, principal=_principal(ADMIN, admin=True), viewer=None)

    assert not SkillService(alice.scope)._skill_dir(delete_slug).exists()
    delete_events = alice.exec(
        alice.select(SharedResourceMutation).where(
            SharedResourceMutation.resource_kind == SKILL,
            SharedResourceMutation.resource_key == delete_slug,
        )
    ).all()
    assert [(event.action, event.actor_id) for event in delete_events] == [
        ("recover", ALICE),
        ("delete", ADMIN),
    ]


@pytest.mark.asyncio
async def test_stale_incomplete_skill_claim_is_cleaned_before_import(
    org_engine,
    monkeypatch,
):
    alice = _scoped(org_engine, ALICE)
    slug = "recovered-import"
    _leave_expired_incomplete_skill_claim(alice, slug)
    upload = UploadFile(
        filename="recovered.md",
        file=io.BytesIO(
            b"---\n"
            b"name: recovered-import\n"
            b"description: Imported after crash recovery\n"
            b"---\n"
            b"Recovered import content\n"
        ),
    )

    async def unit_on_org_engine(fn, *, scope, deadline=True):
        with Session(org_engine) as raw:
            result = fn(ScopedSession(raw, scope))
            raw.commit()
            return result

    monkeypatch.setattr(skills, "run_efs_unit", unit_on_org_engine)
    created = await skills.upload_skill(upload, alice.scope, _principal(ALICE))

    service = SkillService(alice.scope)
    assert created["id"] == slug
    assert service.has_complete_skill(slug) is True
    assert service.get_skill(slug).instructions == "Recovered import content\n"
    actions = [
        event.action
        for event in alice.exec(alice.select(SharedResourceMutation)).all()
        if event.resource_kind == SKILL and event.resource_key == slug
    ]
    assert actions == ["create"]


@pytest.mark.asyncio
async def test_skill_upload_endpoint_runs_the_import_as_a_file_store_unit(monkeypatch):
    captured = {}
    scope = TenantScope(org_mode=True, org_id=ORG, user_id=ALICE)
    principal = _principal(ALICE)
    upload = UploadFile(filename="worker.md", file=io.BytesIO(b"skill bytes"))

    async def fake_run_efs_unit(work, *, scope, deadline=True):
        captured["scope"] = scope
        return work("the unit's session")

    def recorded_upload(*args, **kwargs):
        captured["args"], captured["kwargs"] = args, kwargs
        return {"worker": True}

    monkeypatch.setattr(skills, "run_efs_unit", fake_run_efs_unit)
    monkeypatch.setattr(skills, "_upload_skill_file", recorded_upload)

    result = await skills.upload_skill(upload, scope, principal)

    assert result == {"worker": True}
    assert captured["args"] == ("the unit's session",)
    # The upload's own spool, unread: the worker reads it, not the event loop.
    assert captured["kwargs"]["source"] is upload.file
    assert upload.file.tell() == 0
    assert {key: value for key, value in captured["kwargs"].items() if key != "source"} == {
        "filename": "worker.md",
        "principal": principal,
        "shared": False,
        "viewer": None,
    }
    assert captured["scope"] == scope


@pytest.mark.asyncio
async def test_skill_upload_worker_keeps_the_event_loop_responsive(monkeypatch):
    import asyncio
    from threading import Event, get_ident

    started = Event()
    release = Event()
    worker_thread = {}

    def blocking_worker(*args, **kwargs):
        worker_thread["id"] = get_ident()
        started.set()
        release.wait(timeout=5)
        return {"worker": True}

    monkeypatch.setattr(skills, "_upload_skill_file", blocking_worker)
    upload = UploadFile(filename="worker.md", file=io.BytesIO(b"skill bytes"))
    task = asyncio.create_task(
        skills.upload_skill(
            upload,
            TenantScope(org_mode=True, org_id=ORG, user_id=ALICE),
            _principal(ALICE),
        )
    )
    try:
        for _ in range(100):
            if started.is_set():
                break
            await asyncio.sleep(0.01)

        assert started.is_set()
        assert task.done() is False
        assert worker_thread["id"] != get_ident()
    finally:
        release.set()

    assert await task == {"worker": True}


async def test_memory_endpoints_run_their_work_as_one_unit_on_the_file_store_threads(monkeypatch):
    """Memory reads the project row and the memory files together, so each
    route runs that work as one unit on the file store's threads, never on
    the event loop or on anyio's default threads."""
    import inspect

    scopes = []

    async def recording_unit(fn, *, scope, deadline=True):
        scopes.append(scope)
        return []

    monkeypatch.setattr(memory_endpoints, "run_efs_unit", recording_unit)

    for route in (memory_endpoints.list_memory, memory_endpoints.update_memory, memory_endpoints.delete_memory):
        assert inspect.iscoroutinefunction(route)
    assert await memory_endpoints.list_memory(LOCAL_SCOPE, None, None) == []
    assert scopes == [LOCAL_SCOPE]


def test_skill_noop_semantic_actions_and_delete_compensation(
    org_engine,
    monkeypatch,
):
    alice = _scoped(org_engine, ALICE)
    created = skills._create_skill(
        alice,
        body=SkillCreateRequest(label="audit skill", instructions="Initial"),
        principal=_principal(ALICE), viewer=None,
    )
    slug = created["id"]
    service = SkillService(alice.scope)
    skill_file = service._skill_dir(slug) / "SKILL.md"
    before_bytes = skill_file.read_bytes()
    before_updated = created["updatedAt"]
    before_events = alice.exec(alice.select(SharedResourceMutation)).all()

    noop = skills._update_skill(
        alice,
        skill_id=slug,
        body=SkillUpdateRequest(instructions="Initial", enabled=True),
        principal=_principal(ALICE), viewer=None,
    )
    assert noop["updatedAt"] == before_updated
    assert skill_file.read_bytes() == before_bytes
    assert len(alice.exec(alice.select(SharedResourceMutation)).all()) == len(
        before_events
    )

    changed = skills._update_skill(
        alice,
        skill_id=slug,
        body=SkillUpdateRequest(
            label="audit skill renamed",
            instructions="Changed",
            enabled=False,
        ),
        principal=_principal(ALICE), viewer=None,
    )
    renamed_slug = changed["id"]
    assert renamed_slug != slug
    actions = [
        event.action for event in alice.exec(alice.select(SharedResourceMutation)).all()
    ]
    assert actions == ["create", "rename", "update", "disable"]

    reenabled = skills._update_skill(
        alice,
        skill_id=renamed_slug,
        body=SkillUpdateRequest(enabled=True),
        principal=_principal(ALICE), viewer=None,
    )
    assert reenabled["enabled"] is True
    actions = [
        event.action for event in alice.exec(alice.select(SharedResourceMutation)).all()
    ]
    assert actions == ["create", "rename", "update", "disable", "enable"]

    def fail_delete(*_args, **_kwargs):
        raise RuntimeError("audit unavailable")

    monkeypatch.setattr(SharedResourceAccess, "record_delete", fail_delete)
    with pytest.raises(RuntimeError, match="audit unavailable"):
        skills._delete_skill(alice, skill_id=renamed_slug, principal=_principal(ALICE), viewer=None)
    assert service.get_skill(renamed_slug).instructions == "Changed"
    attribution = SharedResourceAccess(alice, _principal(ALICE))._find(
        SKILL,
        renamed_slug,
    )
    assert attribution is not None and attribution.created_by_id == ALICE
    assert "delete" not in [
        event.action for event in alice.exec(alice.select(SharedResourceMutation)).all()
    ]


def test_skill_rename_conflict_restores_source_when_destination_claim_races(
    org_engine,
    monkeypatch,
):
    alice = _scoped(org_engine, ALICE)
    created = skills._create_skill(
        alice,
        body=SkillCreateRequest(label="rename claim source", instructions="Original"),
        principal=_principal(ALICE), viewer=None,
    )
    source_slug = created["id"]
    destination_slug = "rename-claim-destination"
    service = SkillService(alice.scope)
    source_file = service._skill_dir(source_slug) / "SKILL.md"
    source_bytes = source_file.read_bytes()
    access = SharedResourceAccess(alice, _principal(ALICE))
    source_attribution = access._find(SKILL, source_slug)
    claim, claim_token = access.reserve_claim(SKILL, destination_slug)
    assert source_attribution is not None
    assert claim is not None and claim_token is not None

    real_has_attribution = SharedResourceAccess.has_attribution

    def miss_destination_during_preflight(self, kind, key):
        if kind == SKILL and key == destination_slug:
            return False
        return real_has_attribution(self, kind, key)

    monkeypatch.setattr(
        SharedResourceAccess,
        "has_attribution",
        miss_destination_during_preflight,
    )

    with pytest.raises(HTTPException) as conflict:
        skills._update_skill(
            alice,
            skill_id=source_slug,
            body=SkillUpdateRequest(label="rename claim destination"),
            principal=_principal(ALICE), viewer=None,
        )

    assert conflict.value.status_code == 409
    assert source_file.read_bytes() == source_bytes
    assert not service._skill_dir(destination_slug).exists()
    restored_source = SharedResourceAccess(alice, _principal(ALICE))._find(
        SKILL,
        source_slug,
    )
    surviving_claim = SharedResourceAccess(alice, _principal(ALICE))._find(
        SKILL,
        destination_slug,
    )
    assert restored_source is not None
    assert restored_source.id == source_attribution.id
    assert surviving_claim is not None
    assert surviving_claim.pending_claim_token == claim_token
    assert [
        event.action for event in alice.exec(alice.select(SharedResourceMutation)).all()
    ] == ["create"]


def test_skill_rename_authorizes_source_before_disclosing_destination_claim(
    org_engine,
):
    alice = _scoped(org_engine, ALICE)
    created = skills._create_skill(
        alice,
        body=SkillCreateRequest(label="private rename source", instructions="Original"),
        principal=_principal(ALICE), viewer=None,
    )
    destination_slug = "claimed-rename-destination"
    claim, claim_token = SharedResourceAccess(
        alice,
        _principal(ALICE),
    ).reserve_claim(SKILL, destination_slug)
    assert claim is not None and claim_token is not None

    bob = _scoped(org_engine, BOB)
    with pytest.raises(HTTPException) as denied:
        skills._update_skill(
            bob,
            skill_id=created["id"],
            body=SkillUpdateRequest(label="claimed rename destination"),
            principal=_principal(BOB), viewer=None,
        )

    assert denied.value.status_code == 403
    surviving_claim = SharedResourceAccess(alice, _principal(ALICE))._find(
        SKILL,
        destination_slug,
    )
    assert surviving_claim is not None
    assert surviving_claim.pending_claim_token == claim_token
    assert SkillService(alice.scope).get_skill(created["id"]).instructions == "Original"


def test_skill_rename_to_packaged_identity_preserves_immutable_response(org_engine):
    alice = _scoped(org_engine, ALICE)
    service = SkillService(alice.scope)
    service.ensure_builtin_skills()
    created = skills._create_skill(
        alice,
        body=SkillCreateRequest(label="builtin rename source", instructions="Original"),
        principal=_principal(ALICE), viewer=None,
    )

    with pytest.raises(HTTPException) as immutable:
        skills._update_skill(
            alice,
            skill_id=created["id"],
            body=SkillUpdateRequest(label="skill-creator"),
            principal=_principal(ALICE), viewer=None,
        )

    assert immutable.value.status_code == 403
    assert service.get_skill(created["id"]).instructions == "Original"
    assert service.get_skill("skill-creator").name == "skill-creator"


def test_skill_rename_recovers_expired_empty_destination_claim(org_engine):
    alice = _scoped(org_engine, ALICE)
    created = skills._create_skill(
        alice,
        body=SkillCreateRequest(label="expired rename source", instructions="Original"),
        principal=_principal(ALICE), viewer=None,
    )
    source_slug = created["id"]
    destination_slug = "expired-rename-destination"
    service = SkillService(alice.scope)
    access = SharedResourceAccess(alice, _principal(ALICE))
    source_attribution = access._find(SKILL, source_slug)
    claim, claim_token = access.reserve_claim(SKILL, destination_slug)
    assert source_attribution is not None
    assert claim is not None and claim_token is not None
    claim.pending_claim_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    alice.add(claim)
    alice.commit()

    renamed = skills._update_skill(
        alice,
        skill_id=source_slug,
        body=SkillUpdateRequest(label="expired rename destination"),
        principal=_principal(ALICE), viewer=None,
    )

    assert renamed["id"] == destination_slug
    assert not service._skill_dir(source_slug).exists()
    assert service.get_skill(destination_slug).instructions == "Original"
    destination_attribution = SharedResourceAccess(
        alice,
        _principal(ALICE),
    )._find(SKILL, destination_slug)
    assert destination_attribution is not None
    assert destination_attribution.id == source_attribution.id
    assert destination_attribution.created_by_id == ALICE
    assert destination_attribution.pending_claim_token is None
    assert [
        event.action for event in alice.exec(alice.select(SharedResourceMutation)).all()
    ] == ["create", "rename"]


def test_skill_audit_failure_restores_noncanonical_bytes_and_metadata(
    org_engine,
    monkeypatch,
):
    alice = _scoped(org_engine, ALICE)
    created = skills._create_skill(
        alice,
        body=SkillCreateRequest(
            label="byte exact rollback",
            instructions="Initial canonical body",
        ),
        principal=_principal(ALICE), viewer=None,
    )
    slug = created["id"]
    service = SkillService(alice.scope)
    skill_file = service._skill_dir(slug) / "SKILL.md"
    original_bytes = (
        b"---   \n"
        b"# Preserve this hand-authored ordering and comment.\n"
        b"description: 'Byte exact rollback'\n"
        b"name: byte-exact-rollback\n"
        b"metadata: {enabled: 'true', custom: ' spaced value '}\n"
        b"---    \n"
        b"Original body with trailing spaces.   \n\n"
    )
    skill_file.write_bytes(original_bytes)
    assert service.get_skill(slug).instructions.endswith("   \n\n")

    access = SharedResourceAccess(alice, _principal(ALICE))
    before_attribution = access._find(SKILL, slug)
    assert before_attribution is not None
    before_attribution_state = (
        before_attribution.id,
        before_attribution.resource_key,
        before_attribution.created_by_id,
        before_attribution.updated_by_id,
        before_attribution.modified_at,
    )
    before_events = {
        event.id for event in alice.exec(alice.select(SharedResourceMutation)).all()
    }

    def stage_then_fail(access, kind, key, **kwargs):
        access.stage_updates(kind, key, **kwargs)
        raise RuntimeError("skill audit failed")

    monkeypatch.setattr(SharedResourceAccess, "record_updates", stage_then_fail)
    with pytest.raises(RuntimeError, match="skill audit failed"):
        skills._update_skill(
            alice,
            skill_id=slug,
            body=SkillUpdateRequest(instructions="Uncommitted replacement"),
            principal=_principal(ALICE), viewer=None,
        )

    assert skill_file.read_bytes() == original_bytes
    restored_attribution = SharedResourceAccess(alice, _principal(ALICE))._find(
        SKILL,
        slug,
    )
    assert restored_attribution is not None
    assert (
        restored_attribution.id,
        restored_attribution.resource_key,
        restored_attribution.created_by_id,
        restored_attribution.updated_by_id,
        restored_attribution.modified_at,
    ) == before_attribution_state
    assert {
        event.id for event in alice.exec(alice.select(SharedResourceMutation)).all()
    } == before_events


@pytest.mark.asyncio
async def test_project_delete_audits_and_cleans_protected_children(org_engine):
    alice = _scoped(org_engine, ALICE)
    bob = _scoped(org_engine, BOB)
    project = projects._create_project(
        alice,
        body=ProjectCreateRequest(name="cascade-delete"),
        principal=_principal(ALICE),
    )
    project_id = project["id"]
    project_name = project["name"]
    direct_conversation = ConversationService(alice).create_conversation(
        "directly deleted chat",
        project_id=project_id,
    )
    direct_purpose = attachment_purpose(str(direct_conversation.id))
    direct_owner_attachment = stored_file(scoped=alice,
        filename="owner-direct.txt",
        content_type="text/plain",
        data=b"owner direct attachment",
        purpose=direct_purpose,
    )
    direct_peer_attachment = stored_file(scoped=bob,
        filename="peer-direct.txt",
        content_type="text/plain",
        data=b"peer direct attachment",
        purpose=direct_purpose,
    )
    direct_owner_path = Path(direct_owner_attachment.path)
    direct_peer_path = Path(direct_peer_attachment.path)

    assert ConversationService(alice).delete_conversation(direct_conversation.id)
    bob.rollback()
    assert FileService(alice).list_file_rows(direct_purpose) == []
    assert [row.id for row in FileService(bob).list_file_rows(direct_purpose)] == [
        direct_peer_attachment.id
    ]
    assert not direct_owner_path.exists()
    assert direct_peer_path.exists()

    project_files._write_project_file(
        alice,
        project_name=project_name,
        path=project_files._validated_project_path(".anton/anton.md"),
        req=project_files._FileWriteRequest(content="Protected instructions"),
        principal=_principal(ALICE),
    )
    MemoryService(alice, _principal(ALICE)).update_memory_sync(
        scope="project",
        category=MemorySlot.RULES,
        content="Protected memory",
        project_id=project_id,
    )
    foreign_conversation = ConversationService(bob).create_conversation(
        "another member's chat",
        project_id=project_id,
    )
    foreign_conversation_id = foreign_conversation.id
    foreign_attachment_purpose = attachment_purpose(str(foreign_conversation_id))
    foreign_attachment = stored_file(scoped=bob,
        filename="foreign.txt",
        content_type="text/plain",
        data=b"foreign attachment",
        purpose=foreign_attachment_purpose,
    )
    parent_owner_attachment = stored_file(scoped=alice,
        filename="owner-parent.txt",
        content_type="text/plain",
        data=b"owner attachment on peer conversation",
        purpose=foreign_attachment_purpose,
    )
    foreign_attachment_path = Path(foreign_attachment.path)
    parent_owner_attachment_path = Path(parent_owner_attachment.path)

    projects._delete_project(alice, project_id=project_id, principal=_principal(ALICE))

    keys = {
        (PROJECT, project_resource_key(project_id)),
        (PROJECT_INSTRUCTIONS, project_resource_key(project_id)),
        (
            PROJECT_MEMORY,
            project_memory_resource_key(project_id, MemorySlot.RULES.value),
        ),
    }
    remaining = alice.exec(alice.select(SharedResourceAttribution)).all()
    assert {
        (row.resource_kind, row.resource_key)
        for row in remaining
        if (row.resource_kind, row.resource_key) in keys
    } == set()
    events = alice.exec(alice.select(SharedResourceMutation)).all()
    actions_by_resource = {
        (event.resource_kind, event.resource_key, event.action) for event in events
    }
    assert (PROJECT, project_resource_key(project_id), "delete") in actions_by_resource
    assert (
        PROJECT_INSTRUCTIONS,
        project_resource_key(project_id),
        "delete",
    ) in actions_by_resource
    assert (
        PROJECT_MEMORY,
        project_memory_resource_key(project_id, MemorySlot.RULES.value),
        "clear",
    ) in actions_by_resource
    bob.rollback()
    with pytest.raises(ValueError, match="not found"):
        ConversationService(bob).get_conversation(foreign_conversation_id)
    assert FileService(bob).list_file_rows(foreign_attachment_purpose) == []
    assert FileService(alice).list_file_rows(foreign_attachment_purpose) == []
    assert not foreign_attachment_path.exists()
    assert not parent_owner_attachment_path.exists()


def test_project_delete_restores_row_directory_and_attribution_on_audit_failure(
    org_engine,
    monkeypatch,
):
    alice = _scoped(org_engine, ALICE)
    project = projects._create_project(
        alice,
        body=ProjectCreateRequest(name="delete-rollback"),
        principal=_principal(ALICE),
    )
    project_id = project["id"]
    project_path = Path(project["path"])
    ordinary = project_path / "ordinary.txt"
    ordinary.write_text("must survive", encoding="utf-8")
    instructions = project_path / ".anton" / "anton.md"
    instructions.parent.mkdir(parents=True)
    instructions.write_text("protected", encoding="utf-8")
    conversation = ConversationService(alice).create_conversation(
        "must survive",
        project_id=project_id,
    )
    attachment = stored_file(scoped=alice,
        filename="evidence.txt",
        content_type="text/plain",
        data=b"attachment must survive",
        purpose=attachment_purpose(str(conversation.id)),
    )
    attachment_path = Path(attachment.path)
    access = SharedResourceAccess(alice, _principal(ALICE))
    access.register(
        PROJECT_INSTRUCTIONS,
        project_resource_key(project_id),
    )
    before_attribution = {
        row.id for row in alice.exec(alice.select(SharedResourceAttribution)).all()
    }
    before_events = {
        event.id for event in alice.exec(alice.select(SharedResourceMutation)).all()
    }

    def fail_delete_audit(*_args, **_kwargs):
        raise RuntimeError("delete audit failed")

    monkeypatch.setattr(
        SharedResourceAccess,
        "stage_deletes",
        fail_delete_audit,
    )

    with pytest.raises(RuntimeError, match="delete audit failed"):
        projects._delete_project(alice, project_id=project_id, principal=_principal(ALICE))

    current = ProjectService(alice).get_project(project_id)
    assert Path(current.path) == project_path
    assert ordinary.read_text(encoding="utf-8") == "must survive"
    assert instructions.read_text(encoding="utf-8") == "protected"
    assert (
        ConversationService(alice).get_conversation(conversation.id).id
        == conversation.id
    )
    assert FileService(alice).list_file_rows(attachment_purpose(str(conversation.id)))
    assert attachment_path.read_bytes() == b"attachment must survive"
    assert {
        row.id for row in alice.exec(alice.select(SharedResourceAttribution)).all()
    } == before_attribution
    assert {
        event.id for event in alice.exec(alice.select(SharedResourceMutation)).all()
    } == before_events
    assert not list(project_path.parent.glob(f".delete-{project_id}-*"))


def test_project_delete_cleans_a_legacy_memory_identity_cleared_before_lock(
    org_engine,
    monkeypatch,
):
    alice = _scoped(org_engine, ALICE)
    project = projects._create_project(
        alice,
        body=ProjectCreateRequest(name="legacy-memory-delete-race"),
        principal=_principal(ALICE),
    )
    project_id = project["id"]
    store = ProjectMemoryStore(Path(project["path"]))
    store.write(MemorySlot.RULES, "Legacy bytes without attribution")
    memory_key = project_memory_resource_key(project_id, MemorySlot.RULES.value)
    original_ensure = SharedResourceAccess.ensure_mutation_identity

    def clear_after_identity(access, kind, key):
        row, created = original_ensure(access, kind, key)
        if kind == PROJECT_MEMORY and key == memory_key and created:
            store.delete(MemorySlot.RULES)
            row.updated_by_id = ADMIN
            access.session.add(row)
            access.session.commit()
        return row, created

    monkeypatch.setattr(
        SharedResourceAccess,
        "ensure_mutation_identity",
        clear_after_identity,
    )
    admin = _scoped(org_engine, ADMIN)
    # The project's owner deletes it (ENG-4943: an admin may not).
    projects._delete_project(_scoped(org_engine, ALICE), project_id=project_id, principal=_principal(ALICE))

    assert (
        SharedResourceAccess(admin, _principal(ADMIN, admin=True))._find(
            PROJECT_MEMORY,
            memory_key,
        )
        is None
    )
    events = admin.exec(
        admin.select(SharedResourceMutation).where(
            SharedResourceMutation.resource_kind == PROJECT_MEMORY,
            SharedResourceMutation.resource_key == memory_key,
        )
    ).all()
    assert [event.action for event in events] == ["clear"]


@pytest.mark.asyncio
async def test_remote_peer_keeps_personal_memory_but_drops_shared_project_write(
    org_engine,
):
    alice = _scoped(org_engine, ALICE)
    project = ProjectService(alice).create_project("remote-memory")
    MemoryService(alice, _principal(ALICE)).update_memory_sync(
        scope="project",
        category=MemorySlot.RULES,
        content="Keep the shared rule",
        project_id=project.id,
    )

    bob = _scoped(org_engine, BOB)
    applied = apply_turn_memory(
        bob.scope,
        project.path,
        [
            {"text": "Reply briefly", "kind": "always", "scope": "global"},
            {"text": "Replace the shared rule", "kind": "always", "scope": "project"},
        ],
        access=SharedResourceAccess(bob, _principal(BOB)),
        project_id=project.id,
    )
    assert applied == 1
    payload = build_turn_memory(bob.scope, project.path)
    assert "Reply briefly" in payload["global"]["rules"]
    assert "Keep the shared rule" in payload["project"]["rules"]
    assert "Replace the shared rule" not in payload["project"]["rules"]


def test_instructions_gate_does_not_gate_ordinary_project_files(org_engine):
    alice = _scoped(org_engine, ALICE)
    project = ProjectService(alice).create_project("context-project")
    # Bob views the project; the admin edits it (ENG-5283).
    share_with_people(alice, project, {BOB: "viewer", ADMIN: "editor"})
    instructions_path = project_files._validated_project_path(".anton/anton.md")
    request = project_files._FileWriteRequest(content="Be concise")

    result = project_files._write_project_file(
        alice,
        project_name=project.name,
        path=instructions_path,
        req=request,
        principal=_principal(ALICE),
    )
    assert result["attribution"].created_by.user_id == ALICE
    assert result["capabilities"].can_edit is True
    special = project_files._get_project_instructions(
        alice,
        project_name=project.name,
        principal=_principal(ALICE),
    )["file"]
    direct = project_files._read_project_file(
        alice,
        project_name=project.name,
        path=".anton/anton.md",
        principal=_principal(ALICE),
    )
    assert special["attribution"].created_by.user_id == ALICE
    assert direct["attribution"].created_by.user_id == ALICE
    assert direct["capabilities"].can_edit is True
    normalized_alias = project_files._read_project_file(
        alice,
        project_name=project.name,
        path="notes/../.anton\\anton.md",
        principal=_principal(ALICE),
    )
    assert normalized_alias["attribution"].created_by.user_id == ALICE
    assert normalized_alias["capabilities"].can_edit is True
    assert set(jsonable_encoder(direct)["capabilities"]) == {
        "canEdit",
        "canDelete",
    }

    bob = _scoped(org_engine, BOB)
    with pytest.raises(HTTPException) as denied:
        project_files._write_project_file(
            bob,
            project_name=project.name,
            path=instructions_path,
            req=project_files._FileWriteRequest(content="Take over"),
            principal=_principal(BOB),
        )
    assert denied.value.status_code == 403

    admin = _scoped(org_engine, ADMIN)
    admin_edit = project_files._write_project_file(
        admin,
        project_name=project.name,
        path=instructions_path,
        req=project_files._FileWriteRequest(content="Admin revision"),
        principal=_principal(ADMIN, admin=True),
    )
    assert admin_edit["attribution"].created_by.user_id == ALICE
    assert admin_edit["attribution"].last_modified_by.user_id == ADMIN

    cleared = project_files._write_project_file(
        alice,
        project_name=project.name,
        path=instructions_path,
        req=project_files._FileWriteRequest(content=""),
        principal=_principal(ALICE),
    )
    assert cleared["attribution"].created_by.user_id == ALICE
    instruction_events = alice.exec(
        alice.select(SharedResourceMutation).where(
            SharedResourceMutation.resource_kind == "project_instructions",
            SharedResourceMutation.resource_key == str(project.id),
        )
    ).all()
    assert {event.action for event in instruction_events} >= {
        "create",
        "update",
        "clear",
    }

    with pytest.raises(HTTPException) as peer_delete_denied:
        project_files._delete_project_file(
            bob,
            project_name=project.name,
            path=instructions_path,
            principal=_principal(BOB),
        )
    assert peer_delete_denied.value.status_code == 403
    project_files._delete_project_file(
        alice,
        project_name=project.name,
        path=instructions_path,
        principal=_principal(ALICE),
    )
    deleted = project_files._get_project_instructions(
        alice,
        project_name=project.name,
        principal=_principal(ALICE),
    )["file"]
    assert deleted["synthetic"] is True
    assert deleted["attribution"].created_by is None

    # A viewer changes no ordinary file either; an editor does, and the
    # instructions gate never stands in the way of one.
    with pytest.raises(HTTPException) as viewer_denied:
        project_files._write_project_file(
            bob,
            project_name=project.name,
            path=project_files._validated_project_path("notes/member.txt"),
            req=project_files._FileWriteRequest(content="Member-owned content"),
            principal=_principal(BOB),
        )
    assert viewer_denied.value.status_code == 403
    ordinary = project_files._write_project_file(
        admin,
        project_name=project.name,
        path=project_files._validated_project_path("notes/member.txt"),
        req=project_files._FileWriteRequest(content="Member-owned content"),
        principal=_principal(ADMIN, admin=True),
    )
    assert ordinary["path"] == "notes/member.txt"

    legacy = ProjectService(alice).create_project("legacy-instructions")
    legacy_path = Path(legacy.path) / ".anton" / "anton.md"
    legacy_path.parent.mkdir(parents=True)
    legacy_path.write_text("Historical author unknown")
    legacy_edit = project_files._write_project_file(
        admin,
        project_name=legacy.name,
        path=instructions_path,
        req=project_files._FileWriteRequest(content="Admin-maintained legacy"),
        principal=_principal(ADMIN, admin=True),
    )
    assert legacy_edit["attribution"].created_by is None
    assert legacy_edit["attribution"].last_modified_by.user_id == ADMIN
    creator_edit = project_files._write_project_file(
        alice,
        project_name=legacy.name,
        path=instructions_path,
        req=project_files._FileWriteRequest(content="Creator-maintained legacy"),
        principal=_principal(ALICE),
    )
    assert creator_edit["attribution"].created_by is None
    assert creator_edit["attribution"].last_modified_by.user_id == ALICE


def test_instruction_write_response_reuses_advisory_lock_owner(
    org_engine,
    monkeypatch,
):
    """Response metadata must not open a second PostgreSQL lock connection."""
    alice = _scoped(org_engine, ALICE)
    project = ProjectService(alice).create_project("instruction-lock-owner")
    instructions_path = project_files._validated_project_path(".anton/anton.md")
    real_access = project_files.SharedResourceAccess
    access_instances = []

    def tracked_access(*args, **kwargs):
        access = real_access(*args, **kwargs)
        access_instances.append(access)
        return access

    monkeypatch.setattr(project_files, "SharedResourceAccess", tracked_access)

    result = project_files._write_project_file(
        alice,
        project_name=project.name,
        path=instructions_path,
        req=project_files._FileWriteRequest(content="Keep one lock owner"),
        principal=_principal(ALICE),
    )

    assert result["attribution"].created_by.user_id == ALICE
    assert len(access_instances) == 1


@pytest.mark.asyncio
async def test_generic_project_files_cannot_bypass_canonical_memory_contract(
    org_engine,
):
    alice = _scoped(org_engine, ALICE)
    project = projects._create_project(
        alice,
        body=ProjectCreateRequest(name="reserved-memory-files"),
        principal=_principal(ALICE),
    )
    service = MemoryService(alice, _principal(ALICE))
    service.update_memory_sync(
        scope="project",
        category=MemorySlot.RULES,
        content="Canonical rules bytes",
        project_id=project["id"],
    )
    service.update_memory_sync(
        scope="project",
        category=MemorySlot.LESSONS,
        content="Canonical lessons bytes",
        project_id=project["id"],
    )
    store = ProjectMemoryStore(Path(project["path"]))
    before_bytes = {
        slot: store.read(slot) for slot in (MemorySlot.RULES, MemorySlot.LESSONS)
    }
    before_events = {
        event.id for event in alice.exec(alice.select(SharedResourceMutation)).all()
    }

    actors = [
        (alice, _principal(ALICE)),
        (_scoped(org_engine, ADMIN), _principal(ADMIN, admin=True)),
        (_scoped(org_engine, BOB), _principal(BOB)),
    ]
    for scoped, principal in actors:
        for slot in ("rules", "lessons"):
            path = project_files._validated_project_path(f".anton/memory/{slot}.md")
            with pytest.raises(HTTPException) as put_denied:
                project_files._write_project_file(
                    scoped,
                    project_name=project["name"],
                    path=path,
                    req=project_files._FileWriteRequest(content="bypass bytes"),
                    principal=principal,
                )
            assert put_denied.value.status_code == 409
            assert "/api/v1/memory/" in put_denied.value.detail
            with pytest.raises(HTTPException) as delete_denied:
                project_files._delete_project_file(
                    scoped,
                    project_name=project["name"],
                    path=path,
                    principal=principal,
                )
            assert delete_denied.value.status_code == 409
            assert "/api/v1/memory/" in delete_denied.value.detail

    alice.rollback()
    assert {
        slot: store.read(slot) for slot in (MemorySlot.RULES, MemorySlot.LESSONS)
    } == before_bytes
    assert {
        event.id for event in alice.exec(alice.select(SharedResourceMutation)).all()
    } == before_events


def test_generic_project_files_reject_protected_namespace_squatting_but_not_desktop(
    org_engine,
):
    alice = _scoped(org_engine, ALICE)
    project = ProjectService(alice).create_project("reserved-namespace")
    before = set(Path(project.path).rglob("*"))
    for raw in (
        ".anton",
        ".anton/memory",
        ".anton/anton.md/child",
        ".anton/memory/rules.md/child",
        ".anton/memory/lessons.md/child",
    ):
        path = project_files._validated_project_path(raw)
        with pytest.raises(HTTPException) as put_denied:
            project_files._write_project_file(
                alice,
                project_name=project.name,
                path=path,
                req=project_files._FileWriteRequest(content="squat"),
                principal=_principal(ALICE),
            )
        assert put_denied.value.status_code == 409
        with pytest.raises(HTTPException) as delete_denied:
            project_files._delete_project_file(
                alice,
                project_name=project.name,
                path=path,
                principal=_principal(ALICE),
            )
        assert delete_denied.value.status_code == 409
    assert set(Path(project.path).rglob("*")) == before

    local = ScopedSession(Session(org_engine), LOCAL_SCOPE)
    local_project = ProjectService(local).create_project("desktop-memory-file")
    local_path = project_files._validated_project_path(".anton/memory/rules.md")
    written = project_files._write_project_file(
        local,
        project_name=local_project.name,
        path=local_path,
        req=project_files._FileWriteRequest(content="desktop bytes"),
        principal=None,
    )
    assert written["path"] == ".anton/memory/rules.md"
    assert (Path(local_project.path) / written["path"]).read_text() == "desktop bytes"


def test_compat_move_rejects_reserved_anton_without_consuming_attachment(org_engine):
    alice = _scoped(org_engine, ALICE)
    project = ProjectService(alice).create_project("reserved-compat-move")
    attachment = stored_file(scoped=alice,
        filename=".anton",
        content_type="application/octet-stream",
        data=b"must remain an attachment",
        purpose=attachment_purpose(str(uuid4())),
    )
    source = Path(attachment.path)

    with pytest.raises(HTTPException) as denied:
        compat_stubs._move_attachment_to_project(
            alice,
            project_name=project.name,
            attachment_id=attachment.id,
        )

    assert denied.value.status_code == 409
    assert source.read_bytes() == b"must remain an attachment"
    assert FileService(alice).get_file_row(attachment.id).id == attachment.id
    assert not (Path(project.path) / ".anton").exists()


def test_project_rename_terminates_when_a_referencing_skill_never_resolves(
    org_engine,
):
    """A drifted skill directory must not spin the rename re-scan forever.

    `list_skills` accepts any directory holding SKILL.md and canonicalises the
    name to the directory, while `has_complete_skill` also requires the parsed
    frontmatter identity to match. A skill whose frontmatter name drifted sits
    on the wrong side of both, so the re-scan kept re-offering a slug whose
    mutation lock always 404s while holding the org-wide namespace lock.
    """
    alice = _scoped(org_engine, ALICE)
    project = projects._create_project(
        alice,
        body=ProjectCreateRequest(name="rename-with-drifted-skill"),
        principal=_principal(ALICE),
    )
    created = skills._create_skill(
        alice,
        body=SkillCreateRequest(
            label="drifted skill",
            instructions="references the project",
            projects=[project["name"]],
        ),
        principal=_principal(ALICE), viewer=None,
    )
    service = SkillService(alice.scope)
    slug = created["id"]

    # Drift the declared identity away from the directory and drop the
    # attribution row, which is the state every skill predating this migration
    # is already in.
    skill_file = service._skill_dir(slug) / "SKILL.md"
    skill_file.write_text(
        skill_file.read_text(encoding="utf-8").replace(
            f"name: {slug}", "name: some-other-identity"
        ),
        encoding="utf-8",
    )
    row = SharedResourceAccess(alice, _principal(ALICE))._find(SKILL, slug)
    if row is not None:
        alice.delete(row)
        alice.commit()

    assert slug in service.project_reference_slugs(project["name"])
    assert service.has_complete_skill(slug) is False

    renamed = projects._update_project(
        alice,
        project_id=project["id"],
        body=ProjectUpdateRequest(name="renamed-past-the-drift"),
        principal=_principal(ALICE),
    )
    assert renamed["name"] == "renamed-past-the-drift"


# ── AC7: a peer member's read must report every capability as false ──────────

@pytest.mark.asyncio
async def test_a_peer_member_reads_every_shared_resource_with_no_capabilities(
    org_engine,
):
    """The read contract the whole frontend gates on.

    Every other false assertion in this suite fires for a pending claim, a
    packaged skill or unreadable bytes, so replacing `can_change(creator_id)`
    with `has_trusted_actor` left the suite green while handing every member a
    fully enabled UI.
    """
    alice = _scoped(org_engine, ALICE)
    bob = _scoped(org_engine, BOB)

    project = projects._create_project(
        alice,
        body=ProjectCreateRequest(name="alice-owns-this"),
        principal=_principal(ALICE),
    )
    # Bob views it: an editor changes its instructions (ENG-5283).
    share_with_people(alice, alice.get(Project, UUID(str(project["id"]))), {BOB: "viewer"})
    skill = skills._create_skill(
        alice,
        body=SkillCreateRequest(label="alice skill", instructions="hers"),
        principal=_principal(ALICE), viewer=None,
    )
    MemoryService(alice, _principal(ALICE)).update_memory_sync(
        scope="project",
        category=MemorySlot.RULES,
        content="Alice authored this slot",
        project_id=project["id"],
    )

    # The org's first list, which makes its general project.
    peer_projects = projects._list_projects(bob, principal=_principal(BOB), provision=True)
    peer_project = next(p for p in peer_projects if p["id"] == project["id"])
    assert peer_project["capabilities"].can_rename is False
    assert peer_project["capabilities"].can_delete is False
    assert peer_project["capabilities"].can_edit_instructions is False
    assert peer_project["capabilities"].can_run is False
    assert peer_project["capabilities"].can_write_files is False

    peer_skill = skills._get_skill(bob, skill_id=skill["id"], principal=_principal(BOB), viewer=None)
    assert jsonable_encoder(peer_skill)["capabilities"] == {
        "canEdit": False,
        "canDelete": False,
        "canDisable": False,
        "canShare": False,
    }

    peer_memory = MemoryService(bob, _principal(BOB)).get_memory_sync(
        scope="project",
        category=MemorySlot.RULES,
        project_id=project["id"],
    )
    assert peer_memory.capabilities.can_edit is False
    assert peer_memory.capabilities.can_delete is False

    # The creator still sees the allow side, or a gate that denied everyone
    # would satisfy the assertions above.
    own_skill = skills._get_skill(alice, skill_id=skill["id"], principal=_principal(ALICE), viewer=None)
    assert jsonable_encoder(own_skill)["capabilities"]["canEdit"] is True


# ── AC5: a legacy slot holding real bytes is admin-only ─────────────────────

@pytest.mark.asyncio
async def test_a_legacy_readable_memory_slot_is_admin_only(org_engine):
    """A pre-migration slot with real content must not be claimable.

    Written straight through the store, so no attribution row exists, which is
    the state every slot predating this migration is in. Dropping the
    `has_meaningful_content` term would let the next member become its author
    and overwrite the bytes.
    """
    alice = _scoped(org_engine, ALICE)
    bob = _scoped(org_engine, BOB)
    admin = _scoped(org_engine, ADMIN)

    project = ProjectService(alice).create_project("legacy-readable-memory")
    ProjectMemoryStore(Path(project.path)).write(
        MemorySlot.RULES, "Legacy rules that predate attribution"
    )

    peer_view = MemoryService(bob, _principal(BOB)).get_memory_sync(
        scope="project",
        category=MemorySlot.RULES,
        project_id=project.id,
    )
    assert peer_view.content.strip()
    assert peer_view.capabilities.can_edit is False

    with pytest.raises(HTTPException) as denied:
        MemoryService(bob, _principal(BOB)).update_memory_sync(
            scope="project",
            category=MemorySlot.RULES,
            content="Bob claims the legacy slot",
            project_id=project.id,
        )
    assert denied.value.status_code == 403
    assert (
        ProjectMemoryStore(Path(project.path)).read(MemorySlot.RULES).strip()
        == "Legacy rules that predate attribution"
    )

    updated = MemoryService(admin, _principal(ADMIN, admin=True)).update_memory_sync(
        scope="project",
        category=MemorySlot.RULES,
        content="Admin may rewrite it",
        project_id=project.id,
    )
    # An admin edit never claims or transfers the stable creator.
    assert updated.attribution.created_by is None
    assert updated.attribution.last_modified_by.user_id == ADMIN


# ── AC4: a packaged slug cannot be squatted through create or upload ─────────

def test_a_packaged_skill_slug_cannot_be_squatted(org_engine):
    """Immutability is only real if the slug cannot be taken in the first place.

    The suite covered edit, disable and delete of an existing packaged skill,
    but not the two paths that would let a member occupy the identity and
    inherit its authority over every org member's turns.
    """
    alice = _scoped(org_engine, ALICE)
    service = SkillService(alice.scope)
    service.ensure_builtin_skills()
    packaged = sorted(BUILTIN_SKILL_SLUGS)[0]

    with pytest.raises((HTTPException, PermissionError, ValueError)) as created:
        skills._create_skill(
            alice,
            body=SkillCreateRequest(label=packaged, instructions="squatted"),
            principal=_principal(ALICE), viewer=None,
        )
    if isinstance(created.value, HTTPException):
        assert created.value.status_code in (403, 409)

    # An org admin is refused for the same reason: packaged means immutable for
    # every role, not merely for non-creators.
    admin = _scoped(org_engine, ADMIN)
    with pytest.raises((HTTPException, PermissionError, ValueError)):
        skills._create_skill(
            admin,
            body=SkillCreateRequest(label=packaged, instructions="squatted by admin"),
            principal=_principal(ADMIN, admin=True), viewer=None,
        )

    # The packaged bytes are untouched and the identity still reports built-in.
    still = skills._get_skill(alice, skill_id=packaged, principal=_principal(ALICE), viewer=None)
    encoded = jsonable_encoder(still)
    assert encoded["isBuiltin"] is True
    assert encoded["capabilities"] == {
        "canEdit": False,
        "canDelete": False,
        "canDisable": False,
        "canShare": False,
    }


# ── the in-process lock registry must not grow forever ──────────────────────

def test_the_process_lock_registry_is_pruned_when_nobody_holds_a_key():
    """A long-lived worker must not keep an RLock per key it ever touched.

    The entry has to survive while a thread holds or waits on it, so this
    checks both directions rather than only that the dict shrinks.
    """
    registry = shared_resource_module._PROCESS_LOCKS
    identity = ("org-prune", SKILL, "some-slug")
    assert identity not in registry

    with shared_resource_module._process_lock(*identity, timeout=1.0):
        assert identity in registry, "a held key must keep its entry"
        assert registry[identity].users == 1
        # Reentrancy is real: a rename locks a parent then its children.
        with shared_resource_module._process_lock(*identity, timeout=1.0):
            assert registry[identity].users == 2
        assert registry[identity].users == 1

    assert identity not in registry, "a released key must not linger"


@pytest.mark.parametrize("path_only", [True] if os.name == "nt" else [False, True])
def test_dir_unlink_refuses_a_name_that_is_not_a_direct_child(tmp_path, path_only):
    from cowork.common.paths import PinnedDir, dir_unlink, pinned_dir

    root = tmp_path / "project"
    root.mkdir()
    victim = root / "inside.txt"
    victim.write_text("keep me", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("must survive", encoding="utf-8")

    with pinned_dir(root) as pinned:
        parent = PinnedDir(None, root) if path_only else pinned
        for bad in ("../outside.txt", "nested/inside.txt", r"nested\inside.txt", str(victim), "..", ".", ""):
            with pytest.raises(ValueError, match="direct-child"):
                dir_unlink(parent, bad)
        assert outside.exists()
        assert victim.exists()
        dir_unlink(parent, "inside.txt")
    assert not victim.exists()
