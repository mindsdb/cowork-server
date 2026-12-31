"""An artifact whose own sharing doesn't include the caller, reached through the generic
project-file routes.

In org mode one project's `.anton/artifacts` tree holds every member's
artifacts. One never shared, kept "Only me" or put behind a password is not found by co-members: read,
download, listing and preview answer as for a missing file, and write and
delete as for a missing artifact folder. Who may change a visible artifact is
test_project_files_artifact_owner's rule.
"""
from __future__ import annotations

import json
import os
import types
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from uuid import UUID, uuid4

import anyio
import pytest
from _project_sharing import projects_shared_with_the_org  # noqa: F401
from fastapi import HTTPException
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine, select

from cowork.api.v1.endpoints import project_files, projects
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import ScopedSession, TenantScope
from cowork.db.units import run_efs
from cowork.models.artifact_identity import ArtifactIdentity
from cowork.models.artifact_owner_choice import AccessMode, ArtifactOwnerChoice
from cowork.models.conversation import Conversation
from cowork.principal import Principal
from cowork.schemas.projects import ProjectCreateRequest
from cowork.services import artifact_owner_choice, artifact_visibility, folder_listing
from cowork.services.artifact_identity import ensure_full_id
from cowork.services.artifact_ownership import record_artifact_owner
from cowork.services.artifact_permissions import _OWNER_ONLY, _OWNER_UNKNOWN
from tests.support.pinned_responses import served_body

ORG = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
ALICE = "11111111-1111-4111-8111-111111111111"
BOB = "22222222-2222-4222-8222-222222222222"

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


def _principal(user_id: str) -> Principal:
    return Principal(
        user_id=user_id, org_id=ORG, email=f"{user_id[0]}@example.com", roles=frozenset()
    )


def _scoped(engine, user_id: str) -> ScopedSession:
    return ScopedSession(Session(engine), TenantScope(org_mode=True, org_id=ORG, user_id=user_id))


def _artifact(engine, project, base: Path, slug: str, owner: str = ALICE) -> Path:
    folder = base / ".anton" / "artifacts" / slug
    folder.mkdir(parents=True)
    (folder / "index.html").write_text("<p>original</p>")
    (folder / "metadata.json").write_text(json.dumps({"slug": slug, "name": slug}))
    alice = _scoped(engine, ALICE)
    record_artifact_owner(alice, UUID(str(project["id"])), slug, owner, action="create")
    alice.commit()
    return folder


def _project_with_artifact(engine):
    project = projects._create_project(
        _scoped(engine, ALICE), body=ProjectCreateRequest(name="shared"), principal=_principal(ALICE)
    )
    base = Path(project["path"])
    return project, base, _artifact(engine, project, base, "report")


def _keep_to_owner(engine, folder: Path, owner: str, mode: str = "restricted") -> None:
    _record_choice(engine, folder, owner, mode=mode, owner_only=mode == "restricted")


def _record_choice(engine, folder: Path, owner: str, *, mode: str, owner_only: bool = False) -> None:
    artifact_id, _metadata = ensure_full_id(folder)
    with Session(engine) as session:
        session.add(
            ArtifactIdentity(
                org_id=ORG,
                owner_keycloak_id=owner,
                local_artifact_id=UUID(artifact_id).hex,
                canonical_artifact_id=f"canonical-{folder.name}",
            )
        )
        session.add(
            ArtifactOwnerChoice(
                org_id=UUID(ORG),
                artifact_key=f"canonical-{folder.name}",
                access_mode=mode,
                published=mode != "restricted",
                owner_user_id=UUID(owner),
                owner_only=owner_only,
            )
        )
        session.commit()


def _write(engine, user_id, project, path=ARTIFACT_FILE):
    return project_files._write_project_file(
        _scoped(engine, user_id),
        project_name=project["name"],
        path=project_files._validated_project_path(path),
        req=project_files._FileWriteRequest(content="<p>changed</p>"),
        principal=_principal(user_id),
    )


def _delete(engine, user_id, project, path=ARTIFACT_FILE):
    return project_files._delete_project_file(
        _scoped(engine, user_id),
        project_name=project["name"],
        path=project_files._validated_project_path(path),
        principal=_principal(user_id),
    )


def _read(engine, user_id, project, path=ARTIFACT_FILE):
    return project_files._read_project_file(
        _scoped(engine, user_id), project_name=project["name"], path=path, principal=_principal(user_id)
    )


def _download(engine, user_id, project, path=ARTIFACT_FILE) -> bytes:
    response = project_files._download_project_file(
        _scoped(engine, user_id), project_name=project["name"], path=path
    )
    return anyio.run(served_body, response)


def _mount(engine, user_id, project, path) -> str:
    return project_files._preview_mount_file(
        _scoped(engine, user_id), req=project_files._PreviewMountRequest(name=project["name"], path=path)
    )["token"]


def _asset(engine, user_id, token, rel_path) -> bytes:
    response = project_files._preview_asset(
        token=token, rel_path=rel_path, scope=_scoped(engine, user_id).scope
    )
    return anyio.run(served_body, response)


@pytest.fixture(autouse=True)
def open_units(org_engine, monkeypatch) -> list[str]:
    """The project-file routes' units, run on this test's database. Holds one
    entry while a unit runs."""
    running: list[str] = []

    async def run_unit(fn, *, scope):
        running.append("unit")
        try:
            return await run_efs(lambda: fn(ScopedSession(Session(org_engine), scope)), scope=scope)
        finally:
            running.pop()

    monkeypatch.setattr(project_files, "run_efs_unit", run_unit)
    return running


def _listed(engine, user_id, project) -> set[str]:
    listing = anyio.run(
        lambda: project_files.list_project_files(
            project["name"], _scoped(engine, user_id).scope, _principal(user_id)
        )
    )
    return {entry["path"] for entry in listing["files"]}


@pytest.mark.parametrize("mode", ["restricted", "password"])
def test_a_co_members_write_or_delete_of_an_owner_only_artifact_answers_as_for_a_missing_one(org_engine, mode):
    project, _base, folder = _project_with_artifact(org_engine)
    _keep_to_owner(org_engine, folder, ALICE, mode)

    for attempt in (
        lambda: _write(org_engine, BOB, project),
        lambda: _write(org_engine, BOB, project, path=".anton/artifacts/report/extra.js"),
        lambda: _delete(org_engine, BOB, project),
        lambda: _write(org_engine, BOB, project, path=".anton/artifacts/missing/index.html"),
        lambda: _delete(org_engine, BOB, project, path=".anton/artifacts/missing/index.html"),
    ):
        with pytest.raises(HTTPException) as refused:
            attempt()
        assert (refused.value.status_code, refused.value.detail) == (403, _OWNER_UNKNOWN)
    assert (folder / "index.html").read_text() == "<p>original</p>"
    assert not (folder / "extra.js").exists()


def test_a_co_members_write_of_a_visible_artifact_still_gets_the_owner_refusal(org_engine):
    project, _base, folder = _project_with_artifact(org_engine)
    _record_choice(org_engine, folder, ALICE, mode="public")

    with pytest.raises(HTTPException) as refused:
        _write(org_engine, BOB, project)

    assert (refused.value.status_code, refused.value.detail) == (403, _OWNER_ONLY)
    assert (folder / "index.html").read_text() == "<p>original</p>"


@pytest.mark.parametrize("mode", ["restricted", "password"])
def test_an_owner_only_artifact_is_not_found_by_a_co_members_reads(org_engine, mode):
    project, _base, folder = _project_with_artifact(org_engine)
    _keep_to_owner(org_engine, folder, ALICE, mode)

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
    assert not any(p.startswith(".anton/artifacts/report") for p in _listed(org_engine, BOB, project))


def test_an_artifact_never_shared_is_not_found_by_a_co_member(org_engine):
    project, _base, folder = _project_with_artifact(org_engine)
    ensure_full_id(folder)

    with pytest.raises(HTTPException) as hidden:
        _read(org_engine, BOB, project)

    assert hidden.value.status_code == 404
    assert ARTIFACT_FILE not in _listed(org_engine, BOB, project)
    assert _read(org_engine, ALICE, project)["content"] == "<p>original</p>"
    assert ARTIFACT_FILE in _listed(org_engine, ALICE, project)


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
    assert not any(p.startswith(".anton/artifacts/report") for p in paths)
    assert not listing.get("truncated")


def test_a_failed_scan_of_the_artifacts_root_still_hides_only_me_folders(org_engine, monkeypatch):
    project, base, folder = _project_with_artifact(org_engine)
    _keep_to_owner(org_engine, folder, ALICE)
    # Listed first (the walk is sorted), so a cache built from its row alone
    # would miss the hidden folder.
    _record_choice(org_engine, _artifact(org_engine, project, base, "a-public"), ALICE, mode="public")
    root = base / ".anton" / "artifacts"

    def scandir(path="."):
        if Path(path) == root:
            raise OSError(24, "Too many open files")
        return os.scandir(path)

    monkeypatch.setattr(
        project_files, "os", types.SimpleNamespace(**{**vars(os), "scandir": scandir})
    )

    paths = _listed(org_engine, BOB, project)

    assert ".anton/artifacts/a-public/index.html" in paths
    assert not any(p.startswith(".anton/artifacts/report") for p in paths)


@pytest.mark.parametrize("mode", ["restricted", "password"])
def test_the_owner_still_reads_and_lists_their_owner_only_artifact(org_engine, mode):
    project, _base, folder = _project_with_artifact(org_engine)
    _keep_to_owner(org_engine, folder, ALICE, mode)

    assert _read(org_engine, ALICE, project)["content"] == "<p>original</p>"
    assert ARTIFACT_FILE in _listed(org_engine, ALICE, project)


@pytest.mark.parametrize("mode", ["restricted", "password"])
def test_the_owner_downloads_previews_changes_and_deletes_their_owner_only_artifact(org_engine, mode):
    project, _base, folder = _project_with_artifact(org_engine)
    (folder / "style.css").write_text("body{}")
    _keep_to_owner(org_engine, folder, ALICE, mode)

    assert _download(org_engine, ALICE, project) == b"<p>original</p>"
    token = _mount(org_engine, ALICE, project, ARTIFACT_FILE)
    assert _asset(org_engine, ALICE, token, "style.css") == b"body{}"

    _write(org_engine, ALICE, project)
    assert (folder / "index.html").read_text() == "<p>changed</p>"
    _delete(org_engine, ALICE, project)
    assert not (folder / "index.html").exists()


def test_a_preview_mounted_inside_a_shared_artifact_serves_its_sibling_assets(org_engine):
    project, _base, folder = _project_with_artifact(org_engine)
    (folder / "chart.png").write_bytes(b"png")
    _record_choice(org_engine, folder, ALICE, mode="public")

    token = _mount(org_engine, BOB, project, ARTIFACT_FILE)

    assert _asset(org_engine, BOB, token, "chart.png") == b"png"


def test_a_shared_artifact_stays_readable_by_co_members(org_engine):
    project, base, folder = _project_with_artifact(org_engine)
    _keep_to_owner(org_engine, folder, ALICE)
    _record_choice(org_engine, _artifact(org_engine, project, base, "a-public"), ALICE, mode="public")
    shared = ".anton/artifacts/a-public/index.html"

    assert _read(org_engine, BOB, project, path=shared)["content"] == "<p>original</p>"
    assert shared in _listed(org_engine, BOB, project)


@pytest.mark.parametrize("mode", ["public", "website"])
def test_a_public_artifact_stays_readable_by_co_members(org_engine, mode):
    project, _base, folder = _project_with_artifact(org_engine)
    _record_choice(org_engine, folder, ALICE, mode=mode)

    assert _read(org_engine, BOB, project)["content"] == "<p>original</p>"
    assert ARTIFACT_FILE in _listed(org_engine, BOB, project)


@pytest.mark.parametrize("mode", ["restricted", "password"])
def test_a_root_preview_mount_serves_visible_artifacts_but_not_owner_only_ones(org_engine, mode):
    project, base, folder = _project_with_artifact(org_engine)
    _keep_to_owner(org_engine, folder, ALICE, mode)
    _record_choice(org_engine, _artifact(org_engine, project, base, "chart"), ALICE, mode="public")
    (base / ".anton" / "artifacts" / "chart" / "plot.png").write_bytes(b"png")
    (base / "page.html").write_text("<p>page</p>")

    alices = _mount(org_engine, ALICE, project, "page.html")
    assert _asset(org_engine, ALICE, alices, ARTIFACT_FILE) == b"<p>original</p>"
    assert _asset(org_engine, ALICE, alices, ".anton/artifacts/chart/plot.png") == b"png"

    bobs = _mount(org_engine, BOB, project, "page.html")
    assert _asset(org_engine, BOB, bobs, ".anton/artifacts/chart/plot.png") == b"png"
    with pytest.raises(HTTPException) as hidden:
        _asset(org_engine, BOB, bobs, ARTIFACT_FILE)
    assert hidden.value.status_code == 404


def test_only_me_hides_nothing_outside_org_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    for name in ("shared", "projects", "skills", "memory"):
        monkeypatch.setenv(f"COWORK_{name.upper()}_DIR", str(tmp_path / name))
    get_app_settings.cache_clear()
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    try:
        local = ScopedSession(Session(engine), TenantScope())
        project = projects._create_project(local, body=ProjectCreateRequest(name="mine"), principal=None)
        base = Path(project["path"])
        folder = base / ".anton" / "artifacts" / "report"
        folder.mkdir(parents=True)
        (folder / "index.html").write_text("<p>original</p>")
        (folder / "metadata.json").write_text(json.dumps({"slug": "report", "name": "report"}))
        (base / "page.html").write_text("<p>page</p>")
        _keep_to_owner(engine, folder, ALICE)

        def scoped():
            return ScopedSession(Session(engine), TenantScope())

        name = project["name"]
        assert project_files._read_project_file(
            scoped(), project_name=name, path=ARTIFACT_FILE, principal=None
        )["content"] == "<p>original</p>"
        listing = project_files._list_project_files(scoped(), project_name=name, principal=None)
        assert ARTIFACT_FILE in {entry["path"] for entry in listing["files"]}
        token = project_files._preview_mount_file(
            scoped(), req=project_files._PreviewMountRequest(name=name, path="page.html")
        )["token"]
        served = project_files._preview_asset(token=token, rel_path=ARTIFACT_FILE, scope=TenantScope())
        assert anyio.run(served_body, served) == b"<p>original</p>"
        project_files._write_project_file(
            scoped(),
            project_name=name,
            path=project_files._validated_project_path(ARTIFACT_FILE),
            req=project_files._FileWriteRequest(content="<p>changed</p>"),
            principal=None,
        )
        assert (folder / "index.html").read_text() == "<p>changed</p>"
    finally:
        get_app_settings.cache_clear()


@pytest.fixture()
def alices_save(org_engine, monkeypatch):
    @contextmanager
    def session_for(scope):
        with Session(org_engine) as raw:
            yield ScopedSession(raw, scope)

    monkeypatch.setattr(artifact_owner_choice, "authorization_session", session_for)
    return {"key": "canonical-report", "scope": _scoped(org_engine, ALICE).scope}


@pytest.mark.parametrize("owner_only", [True, False], ids=["only-me", "specific-people"])
def test_a_password_artifact_stays_hidden_until_its_narrower_choice_is_confirmed(
    org_engine, alices_save, owner_only, monkeypatch
):
    project, _base, folder = _project_with_artifact(org_engine)
    _keep_to_owner(org_engine, folder, ALICE, "password")
    # MindsHub's rule names Bob from the moment the save writes it.
    monkeypatch.setattr(artifact_visibility, "allowed_artifacts", lambda keys, *, scope: set(keys))
    chosen = artifact_owner_choice.OwnerChoice(AccessMode.RESTRICTED, published=True)

    artifact_owner_choice.narrow_before_save(chosen=chosen, **alices_save)
    assert ARTIFACT_FILE not in _listed(org_engine, BOB, project)
    assert ARTIFACT_FILE in _listed(org_engine, ALICE, project)

    artifact_owner_choice.record_owner_choice(choice=chosen, owner_only=owner_only, **alices_save)
    assert (ARTIFACT_FILE not in _listed(org_engine, BOB, project)) is owner_only


@pytest.mark.parametrize(("mode", "marked"), [("password", False), ("public", False), ("restricted", True)])
def test_a_refused_save_puts_back_whether_the_artifact_was_only_me(org_engine, alices_save, mode, marked):
    _project, _base, folder = _project_with_artifact(org_engine)
    _record_choice(org_engine, folder, ALICE, mode=mode, owner_only=marked)
    with Session(org_engine) as session:
        session.exec(select(ArtifactOwnerChoice)).one().published = True
        session.commit()

    narrowing = artifact_owner_choice.narrow_before_save(
        chosen=artifact_owner_choice.OwnerChoice(AccessMode.RESTRICTED, published=False), **alices_save
    )
    artifact_owner_choice.restore_after_refused_save(narrowing=narrowing, scope=alices_save["scope"])

    with Session(org_engine) as session:
        row = session.exec(select(ArtifactOwnerChoice)).one()
    assert (row.access_mode, row.published, row.owner_only) == (mode, True, marked)


@pytest.mark.parametrize("shared", [True, False])
def test_mindshub_is_asked_once_and_while_no_unit_runs(org_engine, open_units, monkeypatch, shared):
    """A unit holds a database connection and a file store slot, which must
    not wait on MindsHub."""
    project, _base, folder = _project_with_artifact(org_engine)
    _record_choice(org_engine, folder, ALICE, mode="restricted")
    with Session(org_engine) as session:
        session.exec(select(ArtifactOwnerChoice)).one().published = True
        session.commit()
    asked = []

    def allowed(names, *, scope):
        asked.append((set(names), list(open_units)))
        return set(names) if shared else set()

    monkeypatch.setattr(artifact_visibility, "allowed_artifacts", allowed)
    scope, path = _scoped(org_engine, BOB).scope, project_files._validated_project_path(ARTIFACT_FILE)
    once = [({"canonical-report"}, [])]

    def answer(route, *args):
        asked.clear()
        try:
            response = anyio.run(partial(route, project["name"], *args))
        except HTTPException as refused:
            assert asked == once
            return refused.status_code, refused.detail
        assert asked == once
        assert anyio.run(served_body, response) == b"<p>original</p>"
        return 200, None

    seen = (200, None) if shared else (404, "File not found")
    assert answer(project_files.download_project_file, ARTIFACT_FILE, scope) == seen
    body = project_files._FileWriteRequest(content="<p>changed</p>")
    refusal = (403, _OWNER_ONLY if shared else _OWNER_UNKNOWN)
    assert answer(project_files.write_project_file, path, body, scope, _principal(BOB)) == refusal
    assert answer(project_files.delete_project_file, path, scope, _principal(BOB)) == refusal
    asked.clear()
    assert (ARTIFACT_FILE in _listed(org_engine, BOB, project)) is shared
    assert asked == once
    assert (folder / "index.html").read_text() == "<p>original</p>"


def test_the_files_of_an_artifact_a_running_turn_makes_are_found_by_that_turns_person_only(org_engine):
    project = projects._create_project(
        _scoped(org_engine, ALICE), body=ProjectCreateRequest(name="shared"), principal=_principal(ALICE)
    )
    conversation = uuid4()
    with Session(org_engine) as session:
        session.add(
            Conversation(
                id=conversation, topic="t", project_id=UUID(str(project["id"])), org_id=ORG, created_by=BOB
            )
        )
        session.commit()
    folder = Path(project["path"]) / ".anton" / "artifacts" / "report"
    folder.mkdir(parents=True)
    (folder / "index.html").write_text("<p>original</p>")
    (folder / "metadata.json").write_text(
        json.dumps(
            {"slug": "report", "provenance": [{"action": "create", "conversation": str(conversation)}]}
        )
    )
    ensure_full_id(folder)

    assert ARTIFACT_FILE in _listed(org_engine, BOB, project)
    assert ARTIFACT_FILE not in _listed(org_engine, ALICE, project)


def test_an_artifact_whose_metadata_no_longer_parses_is_its_owners_alone(org_engine):
    project, _base, folder = _project_with_artifact(org_engine)
    (folder / "metadata.json").write_text("{")

    assert ARTIFACT_FILE in _listed(org_engine, ALICE, project)
    assert ARTIFACT_FILE not in _listed(org_engine, BOB, project)
    with pytest.raises(HTTPException) as refused:
        _read(org_engine, BOB, project)
    assert refused.value.status_code == 404
