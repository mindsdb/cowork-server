"""Artifact files reached through the generic project-file routes.

In org mode one project's `.anton/artifacts` tree holds every member's
artifacts. Writing or deleting one artifact's files there must get the answer
the artifact API gives (owner only, plus an org admin deleting one nobody owns),
and an artifact its owner kept "Only me" must stay out of co-members' reads.
"""
from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

from _project_sharing import projects_shared_with_the_org  # noqa: F401
from cowork.api.v1.endpoints import project_files, projects
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import ScopedSession, TenantScope
from cowork.models.artifact_identity import ArtifactIdentity
from cowork.models.artifact_owner_choice import ArtifactOwnerChoice
from cowork.models.conversation import Conversation
from cowork.principal import ORG_MANAGE_ROLE, Principal
from cowork.schemas.projects import ProjectCreateRequest
from cowork.services.artifact_identity import ensure_full_id
from cowork.services import folder_listing
from cowork.services.artifact_ownership import (
    project_root_source,
    record_artifact_owner,
    resolve_artifact_owner,
)

ORG = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
ALICE = "11111111-1111-4111-8111-111111111111"
BOB = "22222222-2222-4222-8222-222222222222"
ADMIN = "33333333-3333-4333-8333-333333333333"

ARTIFACT_FILE = ".anton/artifacts/report/index.html"

pytestmark = pytest.mark.usefixtures("projects_shared_with_the_org")


@pytest.fixture()
def org_engine(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setenv("COWORK_SKILLS_DIR", str(tmp_path / "skills"))
    monkeypatch.setenv("COWORK_MEMORY_DIR", str(tmp_path / "memory"))
    get_app_settings.cache_clear()
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    SQLModel.metadata.create_all(engine)
    yield engine
    get_app_settings.cache_clear()


def _principal(user_id: str, *, admin: bool = False) -> Principal:
    return Principal(
        user_id=user_id,
        org_id=ORG,
        email=f"{user_id[0]}@example.com",
        roles=frozenset({ORG_MANAGE_ROLE}) if admin else frozenset(),
    )


def _scoped(engine, user_id: str) -> ScopedSession:
    return ScopedSession(Session(engine), TenantScope(org_mode=True, org_id=ORG, user_id=user_id))


def _project_with_artifact(engine, *, owner: str | None = ALICE):
    alice = _scoped(engine, ALICE)
    project = projects._create_project(
        alice, body=ProjectCreateRequest(name="shared"), principal=_principal(ALICE)
    )
    base = Path(project["path"])
    folder = base / ".anton" / "artifacts" / "report"
    folder.mkdir(parents=True)
    (folder / "index.html").write_text("<p>original</p>")
    (folder / "metadata.json").write_text(json.dumps({"slug": "report", "name": "report"}))
    if owner is not None:
        record_artifact_owner(alice, UUID(str(project["id"])), "report", owner, action="create")
        alice.commit()
    return project, base, folder


def _keep_to_owner(engine, folder: Path, owner: str) -> None:
    artifact_id, _metadata = ensure_full_id(folder)
    with Session(engine) as session:
        session.add(
            ArtifactIdentity(
                org_id=ORG,
                owner_keycloak_id=owner,
                local_artifact_id=UUID(artifact_id).hex,
                canonical_artifact_id="canonical-report",
            )
        )
        session.add(
            ArtifactOwnerChoice(
                org_id=UUID(ORG),
                artifact_key="canonical-report",
                access_mode="restricted",
                published=False,
                owner_user_id=UUID(owner),
                owner_only=True,
            )
        )
        session.commit()


def _write(engine, user_id, project, path=ARTIFACT_FILE, content="<p>changed</p>", *, admin=False):
    return project_files._write_project_file(
        _scoped(engine, user_id),
        project_name=project["name"],
        path=project_files._validated_project_path(path),
        req=project_files._FileWriteRequest(content=content),
        principal=_principal(user_id, admin=admin),
    )


def _owner(engine, project, name):
    alice = _scoped(engine, ALICE)
    project_row = project_files._project_for_name(project["name"], alice)
    return resolve_artifact_owner(alice, project_root_source(project_row), name)


def _delete(engine, user_id, project, path=ARTIFACT_FILE, *, admin=False):
    return project_files._delete_project_file(
        _scoped(engine, user_id),
        project_name=project["name"],
        path=project_files._validated_project_path(path),
        principal=_principal(user_id, admin=admin),
    )


def test_a_co_member_cannot_overwrite_another_members_artifact(org_engine):
    project, _base, folder = _project_with_artifact(org_engine)

    with pytest.raises(HTTPException) as denied:
        _write(org_engine, BOB, project)

    assert denied.value.status_code == 403
    assert denied.value.detail == "Only the artifact owner can change this draft"
    assert (folder / "index.html").read_text() == "<p>original</p>"


def test_a_co_member_cannot_add_a_file_to_another_members_artifact(org_engine):
    project, _base, folder = _project_with_artifact(org_engine)

    with pytest.raises(HTTPException) as denied:
        _write(org_engine, BOB, project, path=".anton/artifacts/report/extra.js")

    assert denied.value.status_code == 403
    assert not (folder / "extra.js").exists()


def test_a_co_member_cannot_delete_another_members_artifact_file(org_engine):
    project, _base, folder = _project_with_artifact(org_engine)

    with pytest.raises(HTTPException) as denied:
        _delete(org_engine, BOB, project)

    assert denied.value.status_code == 403
    assert (folder / "index.html").exists()


def test_the_owner_still_writes_and_deletes_their_artifact_files(org_engine):
    project, _base, folder = _project_with_artifact(org_engine)

    _write(org_engine, ALICE, project)
    assert (folder / "index.html").read_text() == "<p>changed</p>"

    _delete(org_engine, ALICE, project)
    assert not (folder / "index.html").exists()


def test_an_admin_cannot_change_an_artifact_someone_owns(org_engine):
    project, _base, folder = _project_with_artifact(org_engine)

    with pytest.raises(HTTPException) as denied:
        _delete(org_engine, ADMIN, project, admin=True)

    assert denied.value.status_code == 403
    assert (folder / "index.html").exists()


def test_only_an_admin_deletes_a_file_of_an_artifact_nobody_owns(org_engine):
    project, _base, folder = _project_with_artifact(org_engine, owner=None)

    for attempt in (lambda: _delete(org_engine, BOB, project), lambda: _write(org_engine, BOB, project)):
        with pytest.raises(HTTPException) as denied:
            attempt()
        assert denied.value.status_code == 403
        assert denied.value.detail == "Artifact owner is unknown"
    with pytest.raises(HTTPException) as denied:
        _write(org_engine, ADMIN, project, admin=True)
    assert denied.value.status_code == 403

    _delete(org_engine, ADMIN, project, admin=True)
    assert not (folder / "index.html").exists()


def test_a_case_variant_path_does_not_claim_an_ownerless_artifact(org_engine):
    project, _base, _folder = _project_with_artifact(org_engine, owner=None)

    try:
        _write(org_engine, BOB, project, path=".Anton/artifacts/report/extra.js")
    except HTTPException:
        pass

    assert _owner(org_engine, project, "report").unknown
    with pytest.raises(HTTPException) as denied:
        _write(org_engine, BOB, project)
    assert denied.value.status_code == 403
    assert denied.value.detail == "Artifact owner is unknown"


def test_a_new_artifact_folder_belongs_to_its_first_writer(org_engine):
    project, base, _folder = _project_with_artifact(org_engine)

    _write(org_engine, BOB, project, path=".anton/artifacts/fresh/index.html", content="bob")

    assert _owner(org_engine, project, "fresh").owner_user_id == BOB
    with pytest.raises(HTTPException) as denied:
        _write(org_engine, ALICE, project, path=".anton/artifacts/fresh/index.html")
    assert denied.value.status_code == 403
    assert (base / ".anton/artifacts/fresh/index.html").read_text() == "bob"


def test_a_failed_write_releases_the_new_folders_owner(org_engine, monkeypatch):
    project, base, _folder = _project_with_artifact(org_engine)

    def fail(*_args, **_kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as patched:
        patched.setattr(project_files, "_write_project_bytes", fail)
        with pytest.raises(HTTPException):
            _write(org_engine, BOB, project, path=".anton/artifacts/fresh/index.html")

    assert _owner(org_engine, project, "fresh").owner_user_id is None
    _write(org_engine, ALICE, project, path=".anton/artifacts/fresh/index.html", content="alice")
    assert _owner(org_engine, project, "fresh").owner_user_id == ALICE
    assert (base / ".anton/artifacts/fresh/index.html").read_text() == "alice"


def test_a_loose_file_in_the_artifacts_root_claims_no_name(org_engine):
    project, base, _folder = _project_with_artifact(org_engine)

    _write(org_engine, BOB, project, path=".anton/artifacts/fresh", content="loose")
    _delete(org_engine, ADMIN, project, path=".anton/artifacts/fresh", admin=True)

    _write(org_engine, ALICE, project, path=".anton/artifacts/fresh/index.html", content="alice")
    assert _owner(org_engine, project, "fresh").owner_user_id == ALICE
    assert (base / ".anton/artifacts/fresh/index.html").read_text() == "alice"


def test_an_only_me_artifact_is_not_found_by_a_co_members_write_or_delete(org_engine):
    project, _base, folder = _project_with_artifact(org_engine)
    _keep_to_owner(org_engine, folder, ALICE)

    for attempt in (
        lambda: _write(org_engine, BOB, project),
        lambda: _write(org_engine, BOB, project, path=".anton/artifacts/report/extra.js"),
        lambda: _delete(org_engine, BOB, project),
    ):
        with pytest.raises(HTTPException) as hidden:
            attempt()
        assert hidden.value.status_code == 404
    assert (folder / "index.html").read_text() == "<p>original</p>"
    assert not (folder / "extra.js").exists()


def test_ordinary_project_files_stay_writable_by_every_member(org_engine):
    project, base, _folder = _project_with_artifact(org_engine)

    _write(org_engine, BOB, project, path="notes.txt", content="bob's notes")
    assert (base / "notes.txt").read_text() == "bob's notes"
    _delete(org_engine, ALICE, project, path="notes.txt")
    assert not (base / "notes.txt").exists()


def test_the_owner_writes_an_artifact_in_their_own_conversation_root(org_engine):
    project, base, _folder = _project_with_artifact(org_engine)
    conversation_id = uuid4()
    alice = _scoped(org_engine, ALICE)
    alice.add(
        Conversation(
            id=conversation_id,
            topic="chat",
            project_id=UUID(str(project["id"])),
            org_id=ORG,
            created_by=ALICE,
        )
    )
    alice.commit()
    legacy = base / "conversations" / str(conversation_id) / ".anton" / "artifacts" / "old"
    legacy.mkdir(parents=True)
    (legacy / "index.html").write_text("old")
    path = f"conversations/{conversation_id}/.anton/artifacts/old/index.html"

    _write(org_engine, ALICE, project, path=path, content="new")

    assert (legacy / "index.html").read_text() == "new"


def _read(engine, user_id, project, path=ARTIFACT_FILE):
    return project_files._read_project_file(
        _scoped(engine, user_id),
        project_name=project["name"],
        path=path,
        principal=_principal(user_id),
    )


def _listed(engine, user_id, project) -> set[str]:
    listing = project_files._list_project_files(
        _scoped(engine, user_id), project_name=project["name"], principal=_principal(user_id)
    )
    return {entry["path"] for entry in listing["files"]}


def test_an_only_me_artifact_is_not_found_by_a_co_member(org_engine):
    project, _base, folder = _project_with_artifact(org_engine)
    _keep_to_owner(org_engine, folder, ALICE)

    for read in (
        lambda: _read(org_engine, BOB, project),
        lambda: project_files._download_project_file(
            _scoped(org_engine, BOB), project_name=project["name"], path=ARTIFACT_FILE
        ),
        lambda: project_files._preview_mount_file(
            _scoped(org_engine, BOB),
            req=project_files._PreviewMountRequest(name=project["name"], path=ARTIFACT_FILE),
        ),
    ):
        with pytest.raises(HTTPException) as hidden:
            read()
        assert hidden.value.status_code == 404
    assert not any(path.startswith(".anton/artifacts/report") for path in _listed(org_engine, BOB, project))


def test_hidden_artifact_files_do_not_use_up_the_listing_cap(org_engine, monkeypatch):
    project, base, folder = _project_with_artifact(org_engine)
    for i in range(5):
        (folder / f"asset{i}.js").write_text("x")
    deep = base / "notes" / "a" / "b" / "c"
    deep.mkdir(parents=True)
    (deep / "one.txt").write_text("1")
    (deep / "two.txt").write_text("2")
    _keep_to_owner(org_engine, folder, ALICE)
    everything = project_files._list_project_files(
        _scoped(org_engine, BOB), project_name=project["name"], principal=_principal(BOB)
    )
    visible = [f for f in everything["files"] if not f.get("synthetic")]
    monkeypatch.setattr(folder_listing, "MAX_LISTED_FILES", len(visible))

    listing = project_files._list_project_files(
        _scoped(org_engine, BOB), project_name=project["name"], principal=_principal(BOB)
    )

    paths = {f["path"] for f in listing["files"]}
    assert {"notes/a/b/c/one.txt", "notes/a/b/c/two.txt"} <= paths
    assert not any(path.startswith(".anton/artifacts/report") for path in paths)
    assert not listing.get("truncated")


def test_the_owner_still_reads_and_lists_their_only_me_artifact(org_engine):
    project, _base, folder = _project_with_artifact(org_engine)
    _keep_to_owner(org_engine, folder, ALICE)

    assert _read(org_engine, ALICE, project)["content"] == "<p>original</p>"
    assert ARTIFACT_FILE in _listed(org_engine, ALICE, project)


def test_a_shared_artifact_stays_readable_by_co_members(org_engine):
    project, _base, _folder = _project_with_artifact(org_engine)

    assert _read(org_engine, BOB, project)["content"] == "<p>original</p>"
    assert ARTIFACT_FILE in _listed(org_engine, BOB, project)


def test_a_root_preview_mount_does_not_reach_into_an_artifact_folder(org_engine):
    project, base, folder = _project_with_artifact(org_engine)
    _keep_to_owner(org_engine, folder, ALICE)
    (base / "page.html").write_text("<p>page</p>")
    bob = _scoped(org_engine, BOB)
    mounted = project_files._preview_mount_file(
        bob, req=project_files._PreviewMountRequest(name=project["name"], path="page.html")
    )

    with pytest.raises(HTTPException) as hidden:
        project_files._preview_asset(token=mounted["token"], rel_path=ARTIFACT_FILE, scope=bob.scope)

    assert hidden.value.status_code == 404


def test_desktop_writes_artifact_files_without_any_owner_record(tmp_path, monkeypatch):
    from cowork.db.scoped import LOCAL_SCOPE

    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    try:
        engine = create_engine(
            "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
        )
        SQLModel.metadata.create_all(engine)
        local = ScopedSession(Session(engine), LOCAL_SCOPE)
        project = projects._create_project(
            local, body=ProjectCreateRequest(name="desk"), principal=None
        )
        folder = Path(project["path"]) / ".anton" / "artifacts" / "report"
        folder.mkdir(parents=True)
        (folder / "index.html").write_text("<p>original</p>")

        project_files._write_project_file(
            local,
            project_name=project["name"],
            path=project_files._validated_project_path(ARTIFACT_FILE),
            req=project_files._FileWriteRequest(content="<p>changed</p>"),
            principal=None,
        )
        assert (folder / "index.html").read_text() == "<p>changed</p>"
        project_files._delete_project_file(
            local,
            project_name=project["name"],
            path=project_files._validated_project_path(ARTIFACT_FILE),
            principal=None,
        )
        assert not (folder / "index.html").exists()
    finally:
        get_app_settings.cache_clear()
