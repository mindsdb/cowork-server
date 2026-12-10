"""Upgrading a desktop keeps Code projects, tasks' identities and the original catalogue."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import json
import subprocess
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from sqlmodel import SQLModel, Session, select

from cowork.coding import project_import as importer
from cowork.coding import project_identity as identity
from cowork.coding.contracts import utc_now
from cowork.coding.project_models import RepositoryResource
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.db.session import get_engine
from cowork.factory.models import CodeProjectAlias, CodeProjectImportFile, CodeProjectImportState
from cowork.models.project import Project
from cowork.services.project_repositories import ProjectRepositoryService, code_settings


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setenv("COWORK_CODING_DIR", str(tmp_path / "coding"))
    monkeypatch.setenv("DATABASE_URI", f"sqlite:///{tmp_path / 'cowork.db'}")
    get_app_settings.cache_clear()
    engine = get_engine(get_app_settings().database.uri)
    from cowork.factory.models import FACTORY_METADATA

    SQLModel.metadata.create_all(engine)
    FACTORY_METADATA.create_all(engine)
    catalogue = tmp_path / "coding" / "projects"
    catalogue.mkdir(parents=True)
    control = tmp_path / "coding" / "control"
    control.mkdir()
    (control / "local-computer-id").write_text("my-mac")
    yield catalogue, engine
    get_app_settings.cache_clear()


def folder(identifier, path, computer="my-mac"):
    return {"id": identifier, "name": identifier, "kind": "local_folder", "path": str(path), "computer_id": computer}


def remote(identifier, name):
    return {"id": identifier, "name": name, "kind": "repository", "source_url": f"https://github.com/example/{name}"}


def record(identifier, name, resources, **fields):
    return {"schema_version": 2, "id": identifier, "name": name, "resources": resources, **fields}


def write(catalogue, project):
    path = catalogue / f"{project['id']}.json"
    path.write_text(json.dumps(project))
    return path


def snapshot(catalogue):
    return {path.name: (path.read_bytes(), path.stat().st_mode) for path in catalogue.iterdir()}


def test_upgrade_and_relaunch_use_the_journal_without_touching_files(home, tmp_path, monkeypatch, caplog):
    catalogue, engine = home
    checkout = tmp_path / "alpha"
    checkout.mkdir()
    alpha_id = uuid4()
    legacy_id = str(uuid4())
    repo = {**remote("src", "alpha"), "local_path": str(checkout), "default_branch": "staging"}
    original = record(legacy_id, "alpha-code", [repo], default_model="original-model")
    with Session(engine) as db:
        db.add(Project(id=alpha_id, name="alpha", display_name="Alpha", path=str(checkout)))
        db.commit()
    write(catalogue, {**original, "default_model": "partly-updated"})
    (catalogue / ".transaction.json").write_text(json.dumps({
        "schema_version": 1, "entries": [{"project_id": legacy_id, "before": original, "stage": ".staged.tmp"}],
    }))
    write(catalogue, record("portable", "Remote only", [remote("up", "portable")]))
    (catalogue / "broken.json").write_text('{"id":')
    before = snapshot(catalogue)
    assert importer.import_code_projects() == 2
    assert any(getattr(record, "project_file", None) == "broken.json" for record in caplog.records)
    with Session(engine) as db:
        session = ScopedSession(db, LOCAL_SCOPE)
        assert identity.resolve_project_id(session, legacy_id) == alpha_id
        assert code_settings(db.get(Project, alpha_id)).default_model == "original-model"
        added = db.get(Project, identity.resolve_project_id(session, "portable"))
        assert Path(added.path).parent == tmp_path / "projects"
        assert Path(added.path).is_dir()
        assert identity.preferred_project_alias(session, alpha_id).legacy_id == legacy_id
        assert {row.filename: row.imported for row in db.exec(select(CodeProjectImportFile))} == {
            f"{legacy_id}.json": True, "portable.json": True, "broken.json": False
        }
    with ThreadPoolExecutor(max_workers=2) as workers:
        assert sorted(workers.map(lambda _: importer.consume_import_notice(), range(2))) == [0, 2]
    monkeypatch.setattr(importer, "_read_sources", lambda *args: pytest.fail("second boot touched the catalogue"))
    assert importer.import_code_projects() == 0
    assert importer.consume_import_notice() == 0
    assert snapshot(catalogue) == before


def test_folder_union_keeps_overflow_resources_commands_and_old_resource_ids(home, tmp_path):
    catalogue, engine = home
    checkout = tmp_path / "shared"
    checkout.mkdir()
    new_id = str(uuid4())
    now = utc_now()
    for index, (identifier, group) in enumerate([(new_id, "new"), ("old-name", "old")]):
        resources = [folder(f"{group}-src", checkout)]
        resources.extend(remote(f"r{n}", f"{group}-{n}") for n in range(12))
        write(catalogue, record(identifier, group, resources, default_model=f"{group}-model",
                               updated_at=(now - timedelta(days=index)).isoformat()))
    assert importer.import_code_projects() == 2
    with Session(engine) as db:
        session = ScopedSession(db, LOCAL_SCOPE)
        merged = db.exec(select(Project)).one()
        assert merged.id == UUID(new_id)
        assert Path(merged.path) == checkout.resolve()
        assert code_settings(merged).default_model == "new-model"
        resources = ProjectRepositoryService(session).code_project_for(merged).resources
        assert len(resources) == 25
        assert len({item.id for item in resources}) == 25
        alias = identity.lookup_project_alias(session, "old-name")
        assert alias.project_id == merged.id
        assert alias.resource_ids["old-src"] == "new-src"
        assert alias.resource_ids["r0"] != "r0"


def test_newest_code_settings_join_existing_repository_ids(home, tmp_path):
    catalogue, engine = home
    checkout = tmp_path / "alpha"
    checkout.mkdir()
    extra_checkout = tmp_path / "extra"
    extra_checkout.mkdir()
    project_id = uuid4()
    with Session(engine) as db:
        project = Project(id=project_id, name="alpha", path=str(checkout))
        db.add(project)
        db.flush()
        service = ProjectRepositoryService(ScopedSession(db, LOCAL_SCOPE))
        service.stage_resources(project, [
            RepositoryResource(**remote("stable", "alpha"), local_path=str(checkout), default_branch="main"),
            RepositoryResource(**remote("extra", "extra"), local_path=str(extra_checkout), computer_id="my-mac"),
            RepositoryResource(**remote("untouched", "untouched")),
        ])
        db.commit()

    now = utc_now()
    for index, identifier in enumerate(["new", "old"]):
        command = {"id": "check", "label": "Check", "argv": ["check", identifier], "phase": "validate"}
        source = {
            "kind": "repository", "id": identifier, "name": identifier, "local_path": str(checkout),
            "computer_id": "my-mac", "default_branch": "release" if index == 0 else "obsolete",
            "commands": [command],
        }
        write(catalogue, record(identifier, identifier, [source, remote("portable", "extra")],
                                updated_at=(now - timedelta(days=index)).isoformat()))

    assert importer.import_code_projects() == 2
    assert importer.import_code_projects() == 0
    with Session(engine) as db:
        session = ScopedSession(db, LOCAL_SCOPE)
        resources = ProjectRepositoryService(session).list_resources(db.get(Project, project_id))
        assert [item.id for item in resources] == ["stable", "extra", "untouched"]
        merged, extra, untouched = resources
        assert merged.name == "new"
        assert merged.default_branch == "release"
        assert [cmd.argv for cmd in merged.commands] == [["check", "new"]]
        assert merged.source_url == remote("stable", "alpha")["source_url"]
        assert (extra.local_path, extra.computer_id) == (str(extra_checkout), "my-mac")
        assert untouched.name == "untouched"
        for identifier in ["new", "old"]:
            alias = identity.lookup_project_alias(session, identifier)
            assert alias.project_id == project_id
            assert alias.resource_ids == {identifier: "stable", "portable": "extra"}


def test_malformed_v1_folders_leave_valid_neighbors_imported(home, tmp_path, caplog):
    catalogue, engine = home
    write(catalogue, {"id": "missing-path", "name": "Missing path", "folders": [{"id": "src", "name": "Source"}]})
    write(catalogue, {"id": "null-folder", "name": "Null folder", "folders": [None]})
    valid = {"id": "src", "name": "Source", "path": str(tmp_path / "checkout")}
    write(catalogue, {"id": "valid", "name": "Valid", "folders": [valid]})
    before = snapshot(catalogue)

    assert importer.import_code_projects() == 1
    assert importer.consume_import_notice() == 1
    assert importer.import_code_projects() == importer.consume_import_notice() == 0
    assert snapshot(catalogue) == before
    assert {r.project_file for r in caplog.records if getattr(r, "event", None) == "code_project_import_skipped"} == {
        "missing-path.json", "null-folder.json",
    }
    with Session(engine) as db:
        assert db.exec(select(Project)).one().display_name == "Valid"
        assert {row.filename: row.imported for row in db.exec(select(CodeProjectImportFile))} == {
            "missing-path.json": False, "null-folder.json": False, "valid.json": True,
        }


def test_foreign_folder_missing_folder_and_busy_folder_never_become_project_path(home, tmp_path):
    catalogue, engine = home
    used = tmp_path / "taken"
    use = tmp_path / "free"
    managed = tmp_path / "projects" / "managed"
    for path in [used, use, managed]:
        path.mkdir(parents=True)
    with Session(engine) as db:
        db.add(Project(name="alpha", display_name="alpha", path=str(used)))
        db.commit()
    write(catalogue, record("multi", "alpha", [
        folder("other-computer", tmp_path / "private", "other"),
        folder("missing", tmp_path / "gone"),
        folder("taken", used), folder("managed", managed), folder("free", use),
    ]))
    assert importer.import_code_projects() == 1
    with Session(engine) as db:
        session = ScopedSession(db, LOCAL_SCOPE)
        project = db.get(Project, identity.resolve_project_id(session, "multi"))
        assert project.name == "alpha-2"
        assert Path(project.path) == use.resolve()
        assert len(ProjectRepositoryService(session).list_resources(project)) == 5


def test_unrelated_uuid_collision_preserves_chat_and_preexisting_tasks(home, tmp_path):
    catalogue, engine = home
    existing = uuid4()
    with Session(engine) as db:
        db.add(Project(id=existing, name="chat", path=str(tmp_path / "chat")))
        db.commit()
    old_task = utc_now()
    write(catalogue, record(str(existing), "code", [remote("up", "code")]))
    assert importer.import_code_projects() == 1
    with Session(engine) as db:
        session = ScopedSession(db, LOCAL_SCOPE)
        unique = identity.resolve_project_id(session, str(existing), legacy=True)
        assert unique != existing
        assert db.get(Project, unique).name == "code"
        assert identity.resolve_project_id(session, str(existing)) == existing
        assert identity.resolve_saved_project_id(session, str(existing), old_task) == unique
        assert identity.resolve_saved_project_id(session, str(existing), utc_now()) == existing


def test_v1_folders_and_retired_local_ids_match_this_desktop(home, tmp_path):
    catalogue, engine = home
    path = tmp_path / "work"
    path.mkdir()
    directory = tmp_path / "coding" / "control" / "computers"
    directory.mkdir()
    (directory / "retired.json").write_text(json.dumps({"id": "retired", "is_local": True}))
    write(catalogue, {"id": "v1", "name": "old", "folders": [{"id": "folder", "name": "Source", "path": str(path)}]})
    write(catalogue, record("v2", "current", [folder("local", path, "retired")]))
    assert importer.import_code_projects() == 2
    with Session(engine) as db:
        project = db.exec(select(Project)).one()
        assert Path(project.path) == path.resolve()
        assert ProjectRepositoryService(ScopedSession(db, LOCAL_SCOPE)).list_resources(project)[0].computer_id == "my-mac"


def test_failed_import_rolls_back_and_retries(home, tmp_path, monkeypatch):
    catalogue, engine = home
    write(catalogue, record("ok", "ok", [remote("up", "ok")]))
    before = snapshot(catalogue)
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            raise RuntimeError("simulated interruption")
        patch.setattr(ProjectRepositoryService, "stage_code_project", fail)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            importer.import_code_projects()
    with Session(engine) as db:
        for model in (Project, CodeProjectAlias, CodeProjectImportFile, CodeProjectImportState):
            assert not db.exec(select(model)).all()
    assert not list((tmp_path / "projects").iterdir())
    assert importer.import_code_projects() == 1
    assert snapshot(catalogue) == before


def test_empty_home_and_tenant_deployment(home, monkeypatch):
    catalogue, _ = home
    with monkeypatch.context() as patch:
        write(catalogue, record("local", "local", [remote("up", "private")]))
        patch.setattr(importer, "tenant_scope_required", lambda: True)
        patch.setattr(importer, "get_engine", lambda *args: pytest.fail("tenant deployment opened the local database"))
        patch.setattr(importer, "_read_sources", lambda *args: pytest.fail("tenant deployment read local files"))
        assert importer.import_code_projects() == importer.consume_import_notice() == 0
    (catalogue / "local.json").unlink()
    assert importer.import_code_projects() == importer.consume_import_notice() == 0


def test_valid_legacy_model_and_engine_ids_round_trip_in_full(home):
    catalogue, engine = home
    write(catalogue, record("long", "Legacy settings", [remote("src", "legacy")],
                            default_model="m" * 256, default_engine_id="e" * 384))
    assert importer.import_code_projects() == 1
    with Session(engine) as raw:
        session = ScopedSession(raw, LOCAL_SCOPE)
        project = raw.exec(select(Project)).one()
        code = ProjectRepositoryService(session).code_project_for(project)
        assert code.default_engine_id == "e" * 384
        assert code.default_model == "m" * 256


def test_v1_git_checkout_recovers_the_repository_and_an_uppercase_uuid_alias(home, tmp_path):
    catalogue, engine = home
    checkout = tmp_path / "v1-checkout"
    checkout.mkdir()
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    subprocess.run(["git", "-C", str(checkout), "remote", "add", "origin", "https://github.com/example/v1"], check=True)
    old_id = uuid4()
    write(catalogue, {"id": old_id.hex.upper(), "name": "v1",
                     "folders": [{"id": "legacy", "name": "v1", "path": str(checkout), "base_branch": "staging"}]})
    with Session(engine) as raw:
        alpha = Project(name="chat", path=str(checkout))
        raw.add(alpha)
        raw.commit()
        canonical = alpha.id
    assert importer.import_code_projects() == 1
    with Session(engine) as raw:
        session = ScopedSession(raw, LOCAL_SCOPE)
        assert identity.resolve_project_id(session, str(old_id)) == canonical
        resource = ProjectRepositoryService(session).code_project_for(raw.get(Project, canonical)).resources[0]
        assert resource.source_url == "https://github.com/example/v1"
        assert resource.default_branch == "staging"


def test_later_import_can_claim_another_alias_uuid(home, tmp_path):
    catalogue, engine = home
    checkout = tmp_path / "existing"
    checkout.mkdir()
    retained = uuid4()
    compact = retained.hex
    with Session(engine) as raw:
        existing = Project(name="chat", path=str(checkout))
        raw.add(existing)
        raw.commit()
        existing_id = existing.id
    write(catalogue, record(compact, "same folder", [folder("src", checkout)]))
    write(catalogue, record(str(retained), "remote", [remote("repo", "test")]))
    assert importer.import_code_projects() == 2
    with Session(engine) as raw:
        session = ScopedSession(raw, LOCAL_SCOPE)
        alias = identity.lookup_project_alias(session, compact)
        assert alias.collision
        assert identity.resolve_saved_project_id(session, compact, alias.imported_at) == existing_id
        assert identity.resolve_saved_project_id(session, compact, alias.imported_at + timedelta(days=1)) == retained


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("resources", [None, []], ids=["null", "empty"])
def test_legacy_folder_fallback_survives_empty_resource_fields(home, tmp_path, version, resources):
    catalogue, engine = home
    checkout = tmp_path / "source"
    checkout.mkdir()
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    url = "https://github.com/example/legacy"
    subprocess.run(["git", "-C", str(checkout), "remote", "add", "origin", url], check=True)
    legacy_folder = {"id": "src", "name": "Source", "path": str(checkout), "base_branch": "staging"}
    write(catalogue, {
        "schema_version": version, "id": "older", "name": "Older",
        "resources": resources, "folders": [legacy_folder],
    })
    before = snapshot(catalogue)
    assert importer.import_code_projects() == 1
    with Session(engine) as raw:
        session = ScopedSession(raw, LOCAL_SCOPE)
        project = raw.get(Project, identity.resolve_project_id(session, "older"))
        resource, = ProjectRepositoryService(session).code_project_for(project).resources
        assert Path(project.path) == Path(resource.local_path) == checkout.resolve()
        assert (resource.id, resource.default_branch) == ("src", "staging")
        if version == 1:
            assert resource.source_url == url
            assert resource.computer_id is None  # A repository with a remote is portable.
        else:
            assert resource.computer_id == "my-mac"
    assert snapshot(catalogue) == before


@pytest.mark.parametrize("memory", [True, False], ids=["memory", "public-file"])
def test_database_without_factory_tables_keeps_ordinary_projects(tmp_path, monkeypatch, memory):
    from sqlalchemy import create_engine, inspect
    from cowork.coding.project_store import CodeProjectStore
    from cowork.services.projects import ProjectService

    uri = "sqlite://" if memory else f"sqlite:///{tmp_path / 'public.db'}"
    # A unit holds its connection throughout. Schema inspection must use that
    # connection too, even when every other pool slot is occupied.
    pool_options = {} if memory else {"pool_size": 1, "max_overflow": 0, "pool_timeout": 0.1}
    engine = create_engine(uri, **pool_options)
    SQLModel.metadata.create_all(engine)
    monkeypatch.setattr(importer, "get_engine", lambda *_: engine)
    monkeypatch.setattr(importer, "_read_sources", lambda *_: pytest.fail("opened a desktop catalogue"))
    try:
        assert not inspect(engine).has_table(CodeProjectAlias.__tablename__)
        assert importer.import_code_projects() == importer.consume_import_notice() == 0
        with Session(engine) as raw:
            session = ScopedSession(raw, LOCAL_SCOPE)
            project = Project(name="public", path=str(tmp_path / "source"))
            session.add(project)
            session.commit()
            assert [row.id for row in ProjectService(session).list_visible_projects()] == [project.id]
            assert identity.lookup_project_alias(session, "legacy") is None
            assert identity.preferred_project_alias(session, project.id) is None
            assert identity.resolve_project_id(session, str(project.id)) == project.id
            ref = (str(project.id), utc_now())
            assert CodeProjectStore(tmp_path).saved_ids([ref], session=session) == {ref: str(project.id)}
            assert ProjectService(session).delete_project(project.id)
    finally:
        engine.dispose()
