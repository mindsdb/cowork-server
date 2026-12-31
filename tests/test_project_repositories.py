"""A project's repositories and local folders, and Code mode's settings for it.

The rows keep CodeProject's rules (an id and a location once per project, at
most MAX_PROJECT_RESOURCES), and a body that names this machine (a local
folder, a local checkout, a local source_url or a command) is taken only over
loopback on a single-user server, where a change from off loopback may not
leave a row that names it either. Org mode and a server that trusts identity
headers refuse such a body however it arrives. Every route answers only in the
caller's own partition. The Postgres side (the revision both ways, the cascade with
foreign keys on, and the project lock) is in
tests/test_project_repositories_postgres.py.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from _project_sharing import projects_shared_with_the_org  # noqa: F401
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from pydantic import TypeAdapter
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, select

from cowork.coding.project_models import (
    MAX_PROJECT_RESOURCES,
    CodeProject,
    LocalFolderResource,
    PlaybookReference,
    ProjectCodeSettings,
    ProjectCommand,
    ProjectConnection,
    ProjectEnvironment,
    ProjectResource,
    RepositoryResource,
)
from cowork.coding.contracts import PermissionMode, WorkspaceMode
from cowork.coding.skill_models import ProjectSkillSource
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.connection_rules import APP_RULES, install_connection_rules
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.db.session import get_engine
from cowork.models.project import Project
from cowork.models.project_repository import ProjectRepository
from cowork.schemas.project_repositories import ProjectResourcePatch
from cowork.services.project_repositories import (
    LOCAL_RESOURCE_REFUSAL,
    ProjectRepositoryService,
    apply_patch,
    carries_local_data,
    code_settings,
    store_code_settings,
    with_machine_paths,
)

pytestmark = pytest.mark.usefixtures("cleanup_tmp_projects")

RESOURCE = TypeAdapter(ProjectResource)
COMPUTER = "mac-1"
ORG_A = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
ORG_B = "0f7f0b6a-3f0f-4c58-9e0c-6dbb3ac0f0a1"
USER_A = "11111111-1111-4111-8111-111111111111"
USER_B = "22222222-2222-4222-8222-222222222222"
USER_A_PEER = "33333333-3333-4333-8333-333333333333"
USER_A_ADMIN = "44444444-4444-4444-8444-444444444444"
TOKEN = "personal-deployment-test-token"
DEPLOYMENT = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
_ALEMBIC_DIR = Path(__file__).resolve().parent.parent / "cowork" / "db" / "alembic"
PREVIOUS_HEAD = "c33e840ac409"


def _command() -> dict:
    return {"id": "test", "label": "Test", "argv": ["make", "test"], "phase": "validate"}


def _remote(resource_id: str = "remote", url: str = "https://github.com/example/widgets") -> dict:
    return {"kind": "repository", "id": resource_id, "name": resource_id, "source_url": url}


def _checkout(path: str, resource_id: str = "checkout") -> dict:
    return {
        "kind": "repository",
        "id": resource_id,
        "name": "Checkout",
        "source_url": "https://github.com/example/checkout",
        "local_path": path,
        "computer_id": COMPUTER,
        "default_branch": "staging",
        "commands": [_command()],
    }


def _folder(path: str, resource_id: str = "notes") -> dict:
    return {
        "kind": "local_folder",
        "id": resource_id,
        "name": "Notes",
        "path": path,
        "computer_id": COMPUTER,
        "commands": [_command()],
    }


def _rows(project_id: str) -> list[ProjectRepository]:
    with Session(get_engine(get_app_settings().database.uri)) as raw:
        statement = select(ProjectRepository).where(ProjectRepository.project_id == UUID(project_id))
        return list(raw.exec(statement).all())


# -- the service, with no HTTP -------------------------------------------------


@pytest.fixture()
def db(tmp_path, monkeypatch):
    """An in-memory database with the desktop's connection rules, foreign keys on among them."""
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    install_connection_rules(engine, rules=APP_RULES)
    SQLModel.metadata.create_all(engine)
    yield engine
    get_app_settings.cache_clear()


def _project_row(engine, **columns) -> Project:
    project = Project(name="alpha", display_name=columns.pop("display_name", "Alpha"), path="/projects/alpha", **columns)
    with Session(engine, expire_on_commit=False) as raw:
        raw.add(project)
        raw.commit()
    return project


def _service(engine) -> ProjectRepositoryService:
    return ProjectRepositoryService(ScopedSession(Session(engine, expire_on_commit=False), LOCAL_SCOPE))


def test_the_settings_defaults_are_code_projects_own():
    built = CodeProject(id="p", name="p", resources=[RESOURCE.validate_python(_remote())])
    defaults = ProjectCodeSettings()
    for name in ProjectCodeSettings.model_fields:
        assert getattr(defaults, name) == getattr(built, name), name
    assert set(ProjectCodeSettings.model_fields) <= set(CodeProject.model_fields)


def test_the_settings_keep_code_projects_rules():
    """Settings that CodeProject would refuse are refused when stored, so a
    project's stored settings always build a CodeProject."""
    with pytest.raises(ValueError, match="same connection"):
        ProjectCodeSettings(connections=[ProjectConnection(provider="github", name="gh")] * 2)
    with pytest.raises(ValueError, match="same skill source"):
        ProjectCodeSettings(skill_sources=[ProjectSkillSource(source_id="team")] * 2)
    assert ProjectCodeSettings(default_engine_id="x" * 256).default_engine_id == "x" * 256
    assert ProjectCodeSettings(default_model="x" * 256).default_model == "x" * 256
    assert ProjectCodeSettings(default_model="gpt-5.6-sol").default_model == "gpt"

    settings = ProjectCodeSettings(
        connections=[ProjectConnection(provider="github", name="gh"), ProjectConnection(provider="linear", name="gh")],
        skill_sources=[ProjectSkillSource(source_id="team"), ProjectSkillSource(source_id="mine")],
    )
    built = CodeProject(id="p", name="p", resources=[RESOURCE.validate_python(_remote())], **settings.model_dump())
    assert (built.connections, built.skill_sources) == (settings.connections, settings.skill_sources)


def test_null_settings_read_as_the_defaults_and_stored_ones_read_back(db):
    project = _project_row(db)
    assert code_settings(project) == ProjectCodeSettings()
    with db.connect() as connection:
        nulls = connection.execute(
            text(
                "SELECT code_connections IS NULL, code_environment IS NULL, "
                "code_skill_sources IS NULL, code_playbook IS NULL FROM projects"
            )
        ).one()
    assert all(nulls), "a new project's JSON settings hold SQL NULL, as upgraded rows do"

    chosen = ProjectCodeSettings(
        connections=[ProjectConnection(provider="github", name="gh")],
        environment=ProjectEnvironment(variables={"MODE": "dev"}),
        skill_sources=[ProjectSkillSource(source_id="team")],
        playbook=PlaybookReference(repository="https://github.com/example/playbook"),
        default_engine_id="claude",
        default_model="sonnet",
        default_reasoning_effort="high",
        permission_mode=PermissionMode.workspace,
        default_workspace_mode=WorkspaceMode.worktree,
    )
    store_code_settings(project, chosen)
    with Session(db, expire_on_commit=False) as raw:
        raw.add(project)
        raw.commit()
    with Session(db) as raw:
        assert code_settings(raw.get(Project, project.id)) == chosen


def test_a_project_with_rows_and_settings_builds_a_code_project(db):
    project = _project_row(db, code_default_engine_id="claude", code_permission_mode="workspace")
    service = _service(db)
    remote = RESOURCE.validate_python(_remote())
    folder = RESOURCE.validate_python(_folder("/Users/me/notes"))
    service.add_resource(project, remote)
    service.add_resource(project, folder)

    built = service.code_project_for(project)

    assert built is not None
    assert built.id == str(project.id)
    assert built.name == "Alpha"
    assert built.max_project_resources == MAX_PROJECT_RESOURCES
    assert built.resources == [remote, folder]
    assert [folder.id for folder in built.folders] == ["remote", "notes"]
    assert built.default_engine_id == "claude"
    assert built.permission_mode is PermissionMode.workspace
    assert built.default_model == "gpt"


def test_imported_branch_remote_survives_older_settings_saves_and_clears_on_manual_edit(db):
    project = _project_row(db)
    service = _service(db)
    imported = RepositoryResource(**_remote(), default_branch="release", default_branch_remote="upstream")
    service.add_resource(project, imported)
    old_client = RepositoryResource.model_validate(imported.model_dump(exclude={"default_branch_remote"}))
    service.stage_resources(project, [old_client.model_copy(update={"name": "renamed"})])
    service.session.flush()
    [kept] = service.list_resources(project)
    assert kept.default_branch_remote == "upstream"
    changed = apply_patch(kept, ProjectResourcePatch(default_branch="develop"))
    assert changed.default_branch_remote is None

    service.stage_resources(project, [kept.model_copy(update={"default_branch": "develop", "default_branch_remote": None})])
    service.session.flush()
    [changed] = service.list_resources(project)
    assert changed.default_branch_remote is None


@pytest.mark.parametrize("branch", ["develop", "release"])
def test_a_picked_branch_keeps_the_remote_the_pick_names(db, branch):
    project = _project_row(db)
    service = _service(db)
    typed = RepositoryResource(**_remote(), default_branch="release")
    service.add_resource(project, typed)
    service.stage_resources(
        project, [typed.model_copy(update={"default_branch": branch, "default_branch_remote": "origin"})],
    )
    service.session.flush()
    [picked] = service.list_resources(project)
    assert (picked.default_branch, picked.default_branch_remote) == (branch, "origin")


def test_a_row_moved_to_another_checkout_drops_the_remote_it_carried(db):
    project = _project_row(db)
    service = _service(db)
    imported = RepositoryResource(**_remote(), default_branch="release", default_branch_remote="origin")
    service.add_resource(project, imported)
    service.stage_resources(project, [imported.model_copy(update={"local_path": "/work/other", "computer_id": "local"})])
    service.session.flush()
    [moved] = service.list_resources(project)
    assert moved.default_branch_remote is None


def test_the_code_project_preserves_the_full_display_name(db):
    project = _project_row(db, display_name="x" * 255)
    service = _service(db)
    service.add_resource(project, RESOURCE.validate_python(_remote()))

    assert service.code_project_for(project).name == "x" * 255


def test_a_project_with_no_rows_is_a_chat_only_code_project(db):
    assert _service(db).code_project_for(_project_row(db)).resources == []


def test_a_code_projects_times_are_utc_and_move_with_every_row_write(db):
    project = _project_row(db)
    service = _service(db)
    service.add_resource(project, RESOURCE.validate_python(_remote("one", "https://github.com/example/one")))
    service.add_resource(project, RESOURCE.validate_python(_remote("two", "https://github.com/example/two")))
    with db.begin() as connection:
        connection.execute(
            text("UPDATE projects SET modified_at = '2020-01-01 00:00:00.000000' WHERE id = :id"),
            {"id": project.id.hex},
        )
    before = datetime.now(timezone.utc)

    # A removal leaves no row to carry a stamp, so the project's own carries it.
    service.remove_resource(project, resource_id="two")

    with Session(db) as raw:
        built = _service(db).code_project_for(raw.get(Project, project.id))
    assert built.created_at.utcoffset() == timedelta(0)
    assert built.updated_at.utcoffset() == timedelta(0)
    assert built.updated_at >= before - timedelta(seconds=1)


def test_a_new_source_url_derives_the_repository_again():
    current = RESOURCE.validate_python(_remote(url="https://github.com/example/widgets"))
    assert current.repository == "example/widgets"

    moved = apply_patch(current, ProjectResourcePatch(source_url="https://gitlab.com/example/gadgets"))

    assert (moved.provider, moved.repository) == ("gitlab", "example/gadgets")


def test_the_same_source_url_sent_again_keeps_the_provider():
    """A form that sends the whole row back sends the same URL. A GitHub
    Enterprise row keeps the provider its owner chose."""
    url = "https://github.example.com/example/widgets"
    current = RESOURCE.validate_python({**_remote(url=url), "provider": "github", "repository": "example/widgets"})

    for resent in (url, f" {url} "):
        kept = apply_patch(current, ProjectResourcePatch(source_url=resent, name="Widgets"))
        assert (kept.provider, kept.repository, kept.name) == ("github", "example/widgets", "Widgets")


@pytest.mark.parametrize(
    ("given", "stored"),
    [
        ("/Users/me/repo/", "/Users/me/repo"),
        ("/Users/me/./repo", "/Users/me/repo"),
        ("/Users/me/x/../repo", "/Users/me/repo"),
        ("//Users/me/repo", "/Users/me/repo"),
        ("C:\\work\\repo\\", "C:\\work\\repo"),
        ("C:/work/./repo", "C:\\work\\repo"),
        ("\\\\nas\\share\\repo\\", "\\\\nas\\share\\repo"),
    ],
)
def test_a_folder_path_is_stored_one_way(given, stored):
    assert with_machine_paths(RESOURCE.validate_python(_folder(given))).path == stored
    assert with_machine_paths(RESOURCE.validate_python(_checkout(given))).local_path == stored


@pytest.mark.parametrize("given", ["relative/dir", "~/repo", "./repo"])
def test_a_relative_folder_path_is_refused(given):
    with pytest.raises(ValueError, match="must be absolute"):
        with_machine_paths(RESOURCE.validate_python(_folder(given)))


def test_a_change_to_a_field_the_kind_lacks_is_refused():
    with pytest.raises(ValueError, match="has no path"):
        apply_patch(RESOURCE.validate_python(_remote()), ProjectResourcePatch(path="/tmp/x"))
    with pytest.raises(ValueError, match="has no local_path"):
        apply_patch(RESOURCE.validate_python(_folder("/tmp/n")), ProjectResourcePatch(local_path="/tmp/x"))


@pytest.mark.parametrize(
    ("body", "local"),
    [
        (RESOURCE.validate_python(_remote()), False),
        (RESOURCE.validate_python({**_remote(), "computer_id": COMPUTER, "default_branch": "main"}), False),
        (RESOURCE.validate_python({**_remote(), "commands": [_command()]}), True),
        (RESOURCE.validate_python({**_remote(), "local_path": "/Users/me/w", "computer_id": COMPUTER}), True),
        (RESOURCE.validate_python({**_remote(), "source_url": "/Users/me/w", "computer_id": COMPUTER}), True),
        (RESOURCE.validate_python({**_remote(), "source_url": "C:\\work\\w"}), True),
        (RESOURCE.validate_python(_folder("/Users/me/notes")), True),
        (ProjectResourcePatch(default_branch="main", name="w"), False),
        (ProjectResourcePatch(commands=[]), False),
        (ProjectResourcePatch(local_path=None), False),
        (ProjectResourcePatch(source_url="git@github.com:example/w.git"), False),
        (ProjectResourcePatch(commands=[ProjectCommand(**_command())]), True),
        (ProjectResourcePatch(local_path="/Users/me/w"), True),
        (ProjectResourcePatch(source_url="/Users/me/w"), True),
        (ProjectResourcePatch(path="/Users/me/notes"), True),
    ],
)
def test_what_counts_as_naming_this_machine(body, local):
    assert carries_local_data(body) is local


# -- a single-user server, over loopback and off it ----------------------------


@pytest.fixture()
def local_api(tmp_path, monkeypatch):
    """The real app in single-user mode, called from this machine: a loopback
    peer, a loopback socket and a loopback Host."""
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    from cowork.server import create_app

    client = TestClient(create_app(), base_url="http://127.0.0.1:26866", client=("127.0.0.1", 54321))
    yield client
    client.close()


@pytest.fixture()
def remote_api(tmp_path, monkeypatch):
    """The same server, called from another machine on its network."""
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    from cowork.server import create_app

    client = TestClient(create_app(), base_url="http://192.168.1.20:26866", client=("192.168.1.30", 40000))
    yield client
    client.close()


def _create_project(client, name: str, *, headers=None, path: str | None = None) -> dict:
    body = {"name": name} if path is None else {"name": name, "path": path}
    response = client.post("/api/v1/projects/", json=body, headers=headers or {})
    assert response.status_code == 201, response.text
    return response.json()


def _repositories(client, project_id: str, *, headers=None) -> list[dict]:
    response = client.get(f"/api/v1/projects/{project_id}/repositories", headers=headers or {})
    assert response.status_code == 200, response.text
    return response.json()


def test_a_project_starts_with_no_repositories(local_api):
    project = _create_project(local_api, "empty")
    assert _repositories(local_api, project["id"]) == []


def test_a_caller_lists_adds_changes_and_removes_each_kind(local_api, tmp_path):
    checkout = tmp_path / "alpha"
    checkout.mkdir()
    project = _create_project(local_api, "alpha", path=str(checkout))
    url = f"/api/v1/projects/{project['id']}/repositories"
    bodies = [_remote(), _checkout(str(checkout)), _folder(str(tmp_path / "notes"))]

    for body in bodies:
        response = local_api.post(url, json=body)
        assert response.status_code == 201, response.text

    listed = _repositories(local_api, project["id"])
    assert [RESOURCE.validate_python(item) for item in listed] == [RESOURCE.validate_python(b) for b in bodies]
    assert [type(RESOURCE.validate_python(item)) for item in listed] == [
        RepositoryResource,
        RepositoryResource,
        LocalFolderResource,
    ]
    assert listed[0]["provider"] == "github" and listed[0]["repository"] == "example/widgets"

    changed = local_api.patch(f"{url}/checkout", json={"default_branch": "main"})
    assert changed.status_code == 200, changed.text
    assert changed.json()["default_branch"] == "main"
    assert _repositories(local_api, project["id"])[1]["default_branch"] == "main"
    assert _repositories(local_api, project["id"])[1]["commands"] == [_command()]

    assert local_api.delete(f"{url}/notes").status_code == 204
    assert [item["id"] for item in _repositories(local_api, project["id"])] == ["remote", "checkout"]


def test_a_repeated_location_in_another_case_is_refused_and_adds_nothing(local_api):
    project = _create_project(local_api, "beta")
    url = f"/api/v1/projects/{project['id']}/repositories"
    assert local_api.post(url, json=_remote()).status_code == 201

    again = local_api.post(url, json=_remote("other", "HTTPS://GITHUB.COM/EXAMPLE/WIDGETS"))

    assert again.status_code == 422, again.text
    assert [item["id"] for item in _repositories(local_api, project["id"])] == ["remote"]


def test_a_repeated_id_is_refused_and_adds_nothing(local_api):
    project = _create_project(local_api, "beta")
    url = f"/api/v1/projects/{project['id']}/repositories"
    assert local_api.post(url, json=_remote()).status_code == 201

    again = local_api.post(url, json=_remote("remote", "https://github.com/example/gadgets"))

    assert again.status_code == 422, again.text
    assert len(_repositories(local_api, project["id"])) == 1


def test_one_past_the_project_resource_limit_is_refused_and_adds_nothing(local_api):
    project = _create_project(local_api, "beta")
    url = f"/api/v1/projects/{project['id']}/repositories"
    for index in range(MAX_PROJECT_RESOURCES):
        response = local_api.post(url, json=_remote(f"r{index}", f"https://github.com/example/r{index}"))
        assert response.status_code == 201, response.text

    extra = local_api.post(url, json=_remote("overflow", "https://github.com/example/overflow"))

    assert extra.status_code == 422, extra.text
    assert len(_repositories(local_api, project["id"])) == MAX_PROJECT_RESOURCES


def test_a_change_onto_a_location_another_row_holds_is_refused(local_api):
    project = _create_project(local_api, "beta")
    url = f"/api/v1/projects/{project['id']}/repositories"
    local_api.post(url, json=_remote("one", "https://github.com/example/one"))
    local_api.post(url, json=_remote("two", "https://github.com/example/two"))

    clash = local_api.patch(f"{url}/two", json={"source_url": "https://github.com/Example/One"})

    assert clash.status_code == 422, clash.text
    assert _repositories(local_api, project["id"])[1]["source_url"] == "https://github.com/example/two"


def test_one_folder_under_another_spelling_is_refused(local_api, tmp_path):
    project = _create_project(local_api, "beta")
    url = f"/api/v1/projects/{project['id']}/repositories"
    folder = tmp_path / "repo"

    added = local_api.post(url, json=_folder(f"{folder}/", "one"))
    assert added.status_code == 201, added.text
    assert added.json()["path"] == str(folder)

    for spelling in (str(folder), f"{folder}/./", str(tmp_path / "x" / ".." / "repo")):
        again = local_api.post(url, json=_folder(spelling, "two"))
        assert again.status_code == 422, again.text
    for relative in ("relative/dir", "~/repo"):
        refused = local_api.post(url, json=_folder(relative, "three"))
        assert refused.status_code == 422, refused.text
        assert "must be absolute" in refused.json()["detail"]
    assert [item["path"] for item in _repositories(local_api, project["id"])] == [str(folder)]


def test_a_change_that_breaks_its_kinds_rules_answers_as_a_bad_body_does(local_api):
    project = _create_project(local_api, "beta")
    url = f"/api/v1/projects/{project['id']}/repositories"
    assert local_api.post(url, json=_remote()).status_code == 201

    # Without its URL, the repository has neither a remote nor a checkout.
    broken = local_api.patch(f"{url}/remote", json={"source_url": None})

    assert broken.status_code == 422, broken.text
    detail = broken.json()["detail"]
    assert isinstance(detail, list) and detail
    assert set(detail[0]) == {"loc", "msg", "type"}
    assert detail[0]["loc"][0] == "body"
    assert "remote URL or local checkout" in detail[0]["msg"]
    assert _repositories(local_api, project["id"])[0]["source_url"] == "https://github.com/example/widgets"


def test_a_bad_body_lists_each_error_once(local_api):
    project = _create_project(local_api, "beta")
    url = f"/api/v1/projects/{project['id']}/repositories"
    assert local_api.post(url, json=_remote()).status_code == 201

    bad_add = local_api.post(url, json={**_remote("other"), "name": ""})
    bad_change = local_api.patch(f"{url}/remote", json={"name": ""})

    for refused in (bad_add, bad_change):
        assert refused.status_code == 422, refused.text
        locations = [tuple(error["loc"]) for error in refused.json()["detail"]]
        assert locations and len(locations) == len(set(locations)), locations
    assert [item["name"] for item in _repositories(local_api, project["id"])] == ["remote"]


def test_a_change_may_not_carry_an_id_or_kind(local_api):
    project = _create_project(local_api, "beta")
    url = f"/api/v1/projects/{project['id']}/repositories"
    local_api.post(url, json=_remote())

    assert local_api.patch(f"{url}/remote", json={"id": "renamed"}).status_code == 422
    assert local_api.patch(f"{url}/remote", json={"kind": "local_folder"}).status_code == 422
    assert [item["id"] for item in _repositories(local_api, project["id"])] == ["remote"]


def test_a_missing_project_or_resource_answers_404(local_api):
    missing = uuid4()
    url = f"/api/v1/projects/{missing}/repositories"
    assert local_api.get(url).status_code == 404
    assert local_api.post(url, json=_remote()).status_code == 404
    assert local_api.patch(f"{url}/remote", json={"name": "x"}).status_code == 404
    assert local_api.delete(f"{url}/remote").status_code == 404

    project = _create_project(local_api, "beta")
    url = f"/api/v1/projects/{project['id']}/repositories"
    assert local_api.patch(f"{url}/absent", json={"name": "x"}).status_code == 404
    assert local_api.delete(f"{url}/absent").status_code == 404


def test_a_project_with_only_a_remote_repository_keeps_its_allocated_folder(local_api):
    project = _create_project(local_api, "beta")
    before = {item["id"]: item for item in local_api.get("/api/v1/projects/").json()}[project["id"]]

    assert local_api.post(f"/api/v1/projects/{project['id']}/repositories", json=_remote()).status_code == 201

    after = {item["id"]: item for item in local_api.get("/api/v1/projects/").json()}[project["id"]]
    assert after["path"] == project["path"]
    assert set(after) == set(before)
    assert not any(key.startswith("code_") or key in {"repositories", "type"} for key in after)


def test_deleting_a_project_deletes_its_rows_with_foreign_keys_on(local_api):
    """The app's SQLite enforces foreign keys, so the project's rows must be
    gone before its own row, or the delete fails."""
    with get_engine(get_app_settings().database.uri).connect() as connection:
        assert connection.execute(text("PRAGMA foreign_keys")).scalar() == 1
    project = _create_project(local_api, "doomed")
    url = f"/api/v1/projects/{project['id']}/repositories"
    local_api.post(url, json=_remote("one", "https://github.com/example/one"))
    local_api.post(url, json=_remote("two", "https://github.com/example/two"))
    assert len(_rows(project["id"])) == 2

    assert local_api.delete(f"/api/v1/projects/{project['id']}").status_code == 204

    assert _rows(project["id"]) == []


def test_off_loopback_a_body_naming_this_machine_is_refused(remote_api, local_api, tmp_path):
    project = _create_project(local_api, "alpha")
    url = f"/api/v1/projects/{project['id']}/repositories"
    assert local_api.post(url, json=_remote()).status_code == 201

    for body in (
        _folder(str(tmp_path / "notes")),
        _checkout(str(tmp_path / "alpha"), resource_id="checkout"),
        {**_remote("cmd", "https://github.com/example/cmd"), "commands": [_command()]},
        {**_remote("path", "/Users/me/alpha"), "computer_id": COMPUTER},
    ):
        refused = remote_api.post(url, json=body)
        assert refused.status_code == 403, refused.text
        assert refused.json()["detail"] == "local requests only"
    for change in ({"commands": [_command()]}, {"local_path": "/Users/me/alpha"}, {"source_url": "/Users/me/alpha"}):
        refused = remote_api.patch(f"{url}/remote", json=change)
        assert refused.status_code == 403, refused.text

    assert [RESOURCE.validate_python(item) for item in _repositories(local_api, project["id"])] == [
        RESOURCE.validate_python(_remote())
    ]
    assert remote_api.post(url, json=_remote("plain", "https://github.com/example/plain")).status_code == 201


def test_off_loopback_a_change_may_not_leave_a_row_naming_this_machine(remote_api, local_api, tmp_path):
    """A change whose own body names nothing local can still point a stored
    command at another repository or computer. Off loopback, the service
    judges the row the change leaves, so that change is refused too."""
    project = _create_project(local_api, "alpha")
    url = f"/api/v1/projects/{project['id']}/repositories"
    for body in (
        {**_remote("app", "https://github.com/example/app"), "commands": [_command()]},
        _checkout(str(tmp_path / "alpha")),
        _folder(str(tmp_path / "notes")),
        _remote("plain", "https://github.com/example/plain"),
    ):
        assert local_api.post(url, json=body).status_code == 201
    before = _repositories(local_api, project["id"])

    for resource_id, change in (
        ("app", {"source_url": "https://github.com/attacker/evil"}),
        ("app", {"default_branch": "evil"}),
        ("app", {"checkout_strategy": "clone", "computer_id": "other"}),
        ("checkout", {"local_path": None}),
        ("checkout", {"computer_id": "other", "source_url": "https://github.com/attacker/evil2"}),
        ("notes", {"computer_id": "other"}),
    ):
        refused = remote_api.patch(f"{url}/{resource_id}", json=change)
        assert refused.status_code == 403, (change, refused.text)
        assert refused.json()["detail"] == "local requests only"
    assert _repositories(local_api, project["id"]) == before

    # What stays open off loopback: a rename, a change that clears a row's
    # commands, and any change to a row that names nothing on this machine.
    assert remote_api.patch(f"{url}/notes", json={"name": "Renamed"}).status_code == 200
    assert remote_api.patch(f"{url}/notes", json={"commands": []}).status_code == 200
    assert remote_api.patch(f"{url}/checkout", json={"name": "Mine", "commands": []}).status_code == 200
    cleared = remote_api.patch(f"{url}/app", json={"commands": [], "source_url": "https://github.com/example/app2"})
    assert cleared.status_code == 200, cleared.text
    assert remote_api.patch(f"{url}/plain", json={"source_url": "https://github.com/example/plain2"}).status_code == 200
    # Over loopback, the changes refused above go through.
    assert local_api.patch(f"{url}/checkout", json={"computer_id": "other"}).status_code == 200
    assert local_api.patch(f"{url}/notes", json={"computer_id": "other"}).status_code == 200


# -- a server that trusts identity headers ---------------------------------------


def _person(user: str) -> dict:
    return {"Authorization": f"Bearer {TOKEN}", "X-User-Id": user, "X-Organization-Id": DEPLOYMENT}


@pytest.fixture()
def personal_api(personal_deployment, tmp_path, monkeypatch):
    """Single-tenant mode, called over loopback, as a proxy on the same host would."""
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path))
    get_app_settings.cache_clear()
    from cowork.server import create_app

    client = TestClient(create_app(), base_url="http://127.0.0.1:26866", client=("127.0.0.1", 54321))
    yield client
    client.close()


def test_trusted_headers_refuse_a_body_naming_this_machine_even_over_loopback(personal_api, tmp_path):
    one = _person(USER_A)
    gamma = _create_project(personal_api, "gamma", headers=one)
    url = f"/api/v1/projects/{gamma['id']}/repositories"

    for body in (
        _folder(str(tmp_path / "notes")),
        _checkout(str(tmp_path / "alpha")),
        {**_remote("cmd", "https://github.com/example/cmd"), "commands": [_command()]},
        {**_remote("path", "/Users/me/alpha"), "computer_id": COMPUTER},
    ):
        refused = personal_api.post(url, json=body, headers=one)
        assert refused.status_code == 403, refused.text
        assert refused.json()["detail"] == LOCAL_RESOURCE_REFUSAL
    assert _repositories(personal_api, gamma["id"], headers=one) == []

    assert personal_api.post(url, json=_remote(), headers=one).status_code == 201
    for change in ({"commands": [_command()]}, {"local_path": "/Users/me/alpha"}, {"source_url": "/Users/me/alpha"}):
        refused = personal_api.patch(f"{url}/remote", json=change, headers=one)
        assert refused.status_code == 403, refused.text
        assert refused.json()["detail"] == LOCAL_RESOURCE_REFUSAL
    assert [RESOURCE.validate_python(item) for item in _repositories(personal_api, gamma["id"], headers=one)] == [
        RESOURCE.validate_python(_remote())
    ]


def test_trusted_headers_keep_one_persons_project_from_another(personal_api):
    gamma = _create_project(personal_api, "gamma", headers=_person(USER_A))
    url = f"/api/v1/projects/{gamma['id']}/repositories"
    assert personal_api.post(url, json=_remote(), headers=_person(USER_A)).status_code == 201

    two = _person(USER_B)
    assert personal_api.get(url, headers=two).status_code == 404
    assert personal_api.post(url, json=_remote("x", "https://github.com/example/x"), headers=two).status_code == 404
    assert personal_api.patch(f"{url}/remote", json={"name": "x"}, headers=two).status_code == 404
    assert personal_api.delete(f"{url}/remote", headers=two).status_code == 404
    assert len(_repositories(personal_api, gamma["id"], headers=_person(USER_A))) == 1


@pytest.mark.parametrize("deployment", ["org_api", "personal_api"])
def test_create_with_repositories_refuses_local_data_before_creating_the_project(deployment, request, tmp_path):
    client = request.getfixturevalue(deployment)
    headers = A if deployment == "org_api" else _person(USER_A)
    name = f"resources-{uuid4().hex[:8]}"
    url = "/api/v1/projects/"
    response = client.post(url, headers=headers, json={
        "name": name, "repositories": [_remote(), _checkout(str(tmp_path / "local-checkout"))],
    })
    assert response.status_code == 403, response.text
    assert response.json()["detail"] == LOCAL_RESOURCE_REFUSAL
    assert name not in {row["name"] for row in client.get(url, headers=headers).json()}

    remote_only = client.post(url, headers=headers, json={"name": name, "repositories": [_remote()]})
    assert remote_only.status_code == 201, remote_only.text
    assert [row["id"] for row in _repositories(client, remote_only.json()["id"], headers=headers)] == ["remote"]
    for response in (
        client.get("/api/v1/coding/projects", headers=headers),
        client.post("/api/v1/coding/projects/import-notice/consume", headers=headers),
    ):
        assert response.status_code == 403, response.text


def test_a_row_the_operator_view_adds_stays_in_its_projects_partition(personal_deployment, tmp_path, monkeypatch):
    """With identity enforcement in audit, the bearer token alone gets the
    operator view, whose scope stamps no partition. The row still lands in
    the project's partition, so the project's owner reads it."""
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path))
    monkeypatch.setenv("COWORK_IDENTITY_ENFORCE", "audit")
    get_app_settings.cache_clear()
    from cowork.server import create_app

    client = TestClient(create_app(), base_url="http://127.0.0.1:26866", client=("127.0.0.1", 54321))
    try:
        one = _person(USER_A)
        gamma = _create_project(client, "gamma", headers=one)
        url = f"/api/v1/projects/{gamma['id']}/repositories"

        added = client.post(url, json=_remote(), headers={"Authorization": f"Bearer {TOKEN}"})
        assert added.status_code == 201, added.text

        assert [item["id"] for item in _repositories(client, gamma["id"], headers=one)] == ["remote"]
        assert {row.org_id for row in _rows(gamma["id"])} == {gamma["org_id"]}
    finally:
        client.close()


# -- org mode ----------------------------------------------------------------------

A = {"X-User-Id": USER_A, "X-User-Email": "creator@example.com", "X-Organization-Id": ORG_A}
A_PEER = {"X-User-Id": USER_A_PEER, "X-User-Email": "peer@example.com", "X-Organization-Id": ORG_A}
A_ADMIN = {
    "X-User-Id": USER_A_ADMIN,
    "X-User-Email": "admin@example.com",
    "X-Organization-Id": ORG_A,
    "X-User-Roles": "manage-organization",
}
B = {"X-User-Id": USER_B, "X-Organization-Id": ORG_B}


@pytest.fixture()
def org_api(org_deployment, tmp_path, monkeypatch):
    """Hosted org mode behind the gateway, which names the caller in headers.

    Called over loopback, so a body that names this machine passes
    require_local and reaches the service's own org-mode refusal."""
    monkeypatch.setenv("COWORK_IDENTITY_ENFORCE", "enforce")
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path))
    get_app_settings.cache_clear()
    from cowork.server import create_app
    from cowork.services.projects import resolve_shared_root

    # This client skips the lifespan, which resolves the shared root before serving requests.
    resolve_shared_root()
    client = TestClient(create_app(), base_url="http://127.0.0.1:26866", client=("127.0.0.1", 54321))
    yield client
    client.close()


def test_org_mode_refuses_a_body_naming_this_machine_even_over_loopback(org_api, tmp_path):
    delta = _create_project(org_api, f"delta-{uuid4().hex[:6]}", headers=A)
    url = f"/api/v1/projects/{delta['id']}/repositories"

    for body in (
        _folder(str(tmp_path / "notes")),
        _checkout(str(tmp_path / "alpha")),
        {**_remote("cmd", "https://github.com/example/cmd"), "commands": [_command()]},
        {**_remote("path", "/Users/me/alpha"), "computer_id": COMPUTER},
    ):
        refused = org_api.post(url, json=body, headers=A)
        assert refused.status_code == 403, refused.text
        assert refused.json()["detail"] == LOCAL_RESOURCE_REFUSAL
    assert _repositories(org_api, delta["id"], headers=A) == []

    assert org_api.post(url, json=_remote(), headers=A).status_code == 201
    for change in ({"commands": [_command()]}, {"local_path": "/Users/me/alpha"}, {"source_url": "/Users/me/alpha"}):
        refused = org_api.patch(f"{url}/remote", json=change, headers=A)
        assert refused.status_code == 403, refused.text
        assert refused.json()["detail"] == LOCAL_RESOURCE_REFUSAL
    assert [RESOURCE.validate_python(item) for item in _repositories(org_api, delta["id"], headers=A)] == [
        RESOURCE.validate_python(_remote())
    ]

    off_loopback = TestClient(org_api.app)
    refused = off_loopback.post(url, json=_folder(str(tmp_path / "notes")), headers=A)
    assert refused.status_code == 403, refused.text
    assert refused.json()["detail"] == "local requests only"


@pytest.mark.usefixtures("projects_shared_with_the_org")
def test_org_mode_lets_only_the_owner_change_the_rows(org_api):
    delta = _create_project(org_api, f"delta-{uuid4().hex[:6]}", headers=A)
    url = f"/api/v1/projects/{delta['id']}/repositories"
    assert org_api.post(url, json=_remote(), headers=A).status_code == 201

    peer_add = org_api.post(url, json=_remote("peer", "https://github.com/example/peer"), headers=A_PEER)
    assert peer_add.status_code == 403, peer_add.text
    assert "project creator or an organization admin" in peer_add.json()["detail"]
    assert org_api.patch(f"{url}/remote", json={"name": "x"}, headers=A_PEER).status_code == 403
    assert org_api.delete(f"{url}/remote", headers=A_PEER).status_code == 403
    assert _repositories(org_api, delta["id"], headers=A_PEER) == _repositories(org_api, delta["id"], headers=A)

    # MindsHub mode (ENG-4943): an admin gets no extra rights over a project
    # someone owns.
    admin_add = org_api.post(url, json=_remote("admin", "https://github.com/example/admin"), headers=A_ADMIN)
    assert admin_add.status_code == 403, admin_add.text
    assert [item["id"] for item in _repositories(org_api, delta["id"], headers=A)] == ["remote"]


def test_org_mode_never_gives_one_organization_anothers_rows(org_api):
    delta = _create_project(org_api, f"delta-{uuid4().hex[:6]}", headers=A)
    url = f"/api/v1/projects/{delta['id']}/repositories"
    assert org_api.post(url, json=_remote(), headers=A).status_code == 201

    assert org_api.get(url, headers=B).status_code == 404
    assert org_api.post(url, json=_remote("b", "https://github.com/example/b"), headers=B).status_code == 404
    assert org_api.patch(f"{url}/remote", json={"name": "x"}, headers=B).status_code == 404
    assert org_api.delete(f"{url}/remote", headers=B).status_code == 404
    own = _create_project(org_api, f"own-{uuid4().hex[:6]}", headers=B)
    assert _repositories(org_api, own["id"], headers=B) == []
    assert [item["id"] for item in _repositories(org_api, delta["id"], headers=A)] == ["remote"]


# -- the revision on SQLite ----------------------------------------------------------


def _alembic_config() -> Config:
    """Built without alembic.ini, so env.py leaves the test run's logging alone."""
    config = Config()
    config.set_main_option("script_location", str(_ALEMBIC_DIR))
    return config


def _project_fields(engine) -> list[tuple]:
    with engine.connect() as connection:
        return connection.execute(
            text("SELECT id, name, display_name, path FROM projects ORDER BY name")
        ).all()


def test_the_revision_keeps_every_project_and_goes_both_ways(tmp_path, monkeypatch):
    db_path = tmp_path / "cowork.db"
    monkeypatch.setenv("DATABASE_URI", f"sqlite:///{db_path}")
    get_app_settings.cache_clear()
    config = _alembic_config()
    command.upgrade(config, PREVIOUS_HEAD)
    engine = create_engine(f"sqlite:///{db_path}")
    with engine.begin() as connection:
        for name, display, path in (("alpha", "Alpha", "/Users/me/alpha"), ("beta", None, "/projects/beta")):
            connection.execute(
                text("INSERT INTO projects (id, name, display_name, path, is_active) VALUES (:id, :n, :d, :p, 0)"),
                {"id": uuid4().hex, "n": name, "d": display, "p": path},
            )
    before = _project_fields(engine)

    command.upgrade(config, "head")
    assert _project_fields(engine) == before
    assert "project_repositories" in inspect(engine).get_table_names()
    with Session(engine) as raw:
        service = ProjectRepositoryService(ScopedSession(raw, LOCAL_SCOPE))
        assert all(service.list_resources(project) == [] for project in raw.exec(select(Project)).all())

    command.downgrade(config, PREVIOUS_HEAD)
    assert _project_fields(engine) == before
    assert "project_repositories" not in inspect(engine).get_table_names()
    assert not any(column["name"].startswith("code_") for column in inspect(engine).get_columns("projects"))
    with engine.connect() as connection:
        indexes = {row[0] for row in connection.execute(text("SELECT name FROM sqlite_master WHERE type = 'index'"))}
    assert "uq_projects_default_per_org" in indexes

    command.upgrade(config, "head")
    assert _project_fields(engine) == before
    assert "project_repositories" in inspect(engine).get_table_names()
    engine.dispose()


def test_a_half_applied_revision_finishes_on_the_next_upgrade(tmp_path, monkeypatch):
    """SQLite runs the revision's DDL outside a transaction. A start killed
    after the table and before its index leaves the database at the earlier
    revision with the table and no index; the next upgrade adds the index,
    and the downgrade still runs."""
    db_path = tmp_path / "cowork.db"
    monkeypatch.setenv("DATABASE_URI", f"sqlite:///{db_path}")
    get_app_settings.cache_clear()
    config = _alembic_config()
    command.upgrade(config, "head")
    engine = create_engine(f"sqlite:///{db_path}")
    with engine.begin() as connection:
        connection.execute(text("DROP INDEX ix_project_repositories_org_id"))
    command.stamp(config, PREVIOUS_HEAD)

    command.upgrade(config, "head")
    indexes = {index["name"] for index in inspect(engine).get_indexes("project_repositories")}
    assert "ix_project_repositories_org_id" in indexes

    command.downgrade(config, PREVIOUS_HEAD)
    assert "project_repositories" not in inspect(engine).get_table_names()

    # The same state downgraded before any upgrade finishes it.
    command.upgrade(config, "head")
    with engine.begin() as connection:
        connection.execute(text("DROP INDEX ix_project_repositories_org_id"))
    command.downgrade(config, PREVIOUS_HEAD)
    assert "project_repositories" not in inspect(engine).get_table_names()
    engine.dispose()
