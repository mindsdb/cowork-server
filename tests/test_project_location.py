"""The folders New project's create refuses as a new project's Location.

A project's chats and agents edit the files in its Location without asking, so create refuses a folder with the
person's agent settings or keys, one where Cowork keeps its own data, and one where another project's agents already
work. Every case runs in a home folder the test makes, so the real one is never read."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import unquote
from uuid import uuid4

import pytest
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine, select

from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.contract import ERROR_CODE_HEADER, ERROR_FOLDER_HEADER
from cowork.factory.models import FACTORY_METADATA, FactoryProjectExtraFolders, FactoryProjectWorktreeFolder
from cowork.factory.other_stores import OtherStoresFolders, ProjectFolder
from cowork.models.project import Project
from cowork.schemas.projects import ProjectLocationRefusal
from cowork.services.project_location import ProjectLocationRefused
from cowork.services.projects import GENERAL_PROJECT, GENERAL_PROJECT_ID, ProjectService

_MOVING_VARIABLES = ("CLAUDE_CONFIG_DIR", "CODEX_HOME", "XDG_CONFIG_HOME", "GNUPGHOME", "COWORK_SHARED_HOME")


@pytest.fixture()
def home(tmp_path, monkeypatch) -> Path:
    """A home folder with every agent config and key folder in it, Cowork's home and projects folder outside it,
    and none of the variables that move a config folder set."""
    user = tmp_path / "home"
    for name in (".claude", ".codex", ".agents", ".ssh", ".aws", ".gnupg", ".kube", ".config", "Library/Keychains",
                 ".anton", "Documents"):
        (user / name).mkdir(parents=True)
    monkeypatch.setenv("HOME", str(user))
    for name in _MOVING_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    data = tmp_path / "cowork-home"
    monkeypatch.setenv("COWORK_HOME", str(data))
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(data / "projects"))
    monkeypatch.setenv("COWORK_SHARED_DIR", str(data))
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    from cowork.common.settings.app_settings import get_app_settings

    get_app_settings.cache_clear()
    yield user
    get_app_settings.cache_clear()


@pytest.fixture()
def engine(home):
    eng = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(eng)
    FACTORY_METADATA.create_all(eng)
    with Session(eng) as seed:
        seed.add(Project(id=GENERAL_PROJECT_ID, name=GENERAL_PROJECT,
                         path=str(home.parent / "cowork-home" / "projects" / "general"), is_active=True))
        seed.commit()
    return eng


def _create(engine, name: str, folder: Path) -> Path:
    """The new project's folder, read while its service still holds the session."""
    service = ProjectService(ScopedSession(Session(engine), LOCAL_SCOPE))
    return Path(service.create_project(name, path=folder).path)


def _folder(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _rows(engine) -> list[str]:
    with Session(engine) as session:
        return sorted(project.name for project in session.exec(select(Project)))


# -- agent settings and keys --------------------------------------------------


@pytest.mark.parametrize("relative", [
    ".", ".ssh", ".claude", ".codex", ".agents", ".aws", ".gnupg", ".kube", ".config", "Library/Keychains",
    "Library", ".ssh/keys", ".claude/projects/notes", ".config/gh",
])
def test_an_agent_config_or_key_folder_is_refused(engine, home, relative):
    folder = _folder(home / relative)
    with pytest.raises(ProjectLocationRefused) as refused:
        _create(engine, "notes", folder)
    assert refused.value.code is ProjectLocationRefusal.agent_config
    assert str(folder.resolve()) in str(refused.value)
    assert _rows(engine) == [GENERAL_PROJECT]


def test_a_config_folder_a_variable_moves_is_refused(engine, home, tmp_path, monkeypatch):
    moved = _folder(tmp_path / "elsewhere" / "claude-config")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(moved))
    with pytest.raises(ProjectLocationRefused) as refused:
        _create(engine, "notes", moved.parent)
    assert refused.value.code is ProjectLocationRefusal.agent_config


def test_a_link_to_a_config_folder_is_refused(engine, home):
    link = home / "Documents" / "settings"
    link.symlink_to(home / ".claude", target_is_directory=True)
    with pytest.raises(ProjectLocationRefused) as refused:
        _create(engine, "notes", link)
    assert refused.value.code is ProjectLocationRefusal.agent_config
    assert refused.value.folder == (home / ".claude").resolve()


def test_another_spelling_of_a_config_folder_is_refused_where_the_disk_ignores_case(engine, home):
    other = home / ".SSH"
    if not other.exists():
        pytest.skip("this volume tells case apart, so .SSH is another folder")
    with pytest.raises(ProjectLocationRefused) as refused:
        _create(engine, "notes", other)
    assert refused.value.code is ProjectLocationRefusal.agent_config


# -- Cowork's own data -------------------------------------------------------


@pytest.mark.parametrize("relative", [".anton", ".anton/workspace", ".cowork-provision"])
def test_cowork_data_in_the_home_folder_is_refused(engine, home, relative):
    folder = _folder(home / relative)
    with pytest.raises(ProjectLocationRefused) as refused:
        _create(engine, "notes", folder)
    assert refused.value.code is ProjectLocationRefusal.cowork_data


def test_cowork_home_outside_its_projects_folder_is_refused(engine, home):
    folder = _folder(home.parent / "cowork-home" / "logs")
    with pytest.raises(ProjectLocationRefused) as refused:
        _create(engine, "notes", folder)
    assert refused.value.code is ProjectLocationRefusal.cowork_data


def test_a_folder_that_holds_cowork_home_is_refused(engine, home, monkeypatch):
    apps = _folder(home.parent / "apps")
    monkeypatch.setenv("COWORK_HOME", str(_folder(apps / "cowork-home")))
    from cowork.common.settings.app_settings import get_app_settings

    get_app_settings.cache_clear()
    with pytest.raises(ProjectLocationRefused) as refused:
        _create(engine, "notes", apps)
    assert refused.value.code is ProjectLocationRefusal.cowork_data


def test_a_folder_above_the_home_folder_is_refused(engine, home):
    with pytest.raises(ProjectLocationRefused) as refused:
        _create(engine, "notes", home.parent)
    assert refused.value.code is ProjectLocationRefusal.agent_config


# -- other projects ----------------------------------------------------------


def test_a_folder_inside_another_projects_folder_is_refused(engine, home):
    first = _folder(home / "Documents" / "first")
    _create(engine, "first", first)
    with pytest.raises(ProjectLocationRefused) as refused:
        _create(engine, "second", _folder(first / "inner"))
    assert refused.value.code is ProjectLocationRefusal.project_folder
    assert "'first'" in str(refused.value)
    assert _rows(engine) == ["first", GENERAL_PROJECT]


def test_a_folder_that_holds_another_projects_folder_is_refused(engine, home):
    _create(engine, "first", _folder(home / "Documents" / "work" / "first"))
    with pytest.raises(ProjectLocationRefused) as refused:
        _create(engine, "second", home / "Documents" / "work")
    assert refused.value.code is ProjectLocationRefusal.project_folder


def test_another_projects_extra_folder_is_refused(engine, home):
    shared = _folder(home / "Documents" / "shared")
    with Session(engine) as session:
        session.add(FactoryProjectExtraFolders(
            project_id=GENERAL_PROJECT_ID, folders=[str(shared)], updated_at=datetime.now(UTC),
        ))
        session.commit()
    with pytest.raises(ProjectLocationRefused) as refused:
        _create(engine, "notes", _folder(shared / "inner"))
    assert refused.value.code is ProjectLocationRefusal.project_folder


def test_a_folder_factory_keeps_worktrees_in_is_refused(engine, home):
    chosen = _folder(home / "Documents" / "trees")
    with Session(engine) as session:
        session.add(FactoryProjectWorktreeFolder(owner_user_id="local", project_id=GENERAL_PROJECT_ID, folder=str(chosen)))
        session.commit()
    with pytest.raises(ProjectLocationRefused) as refused:
        _create(engine, "notes", _folder(chosen / "_cowork-factory" / "one"))
    assert refused.value.code is ProjectLocationRefusal.project_folder


def test_another_stores_project_folder_is_refused(engine, home, monkeypatch):
    theirs = _folder(home / "Documents" / "theirs")
    others = OtherStoresFolders(
        project_folders=[ProjectFolder(folder=theirs, project_name="Their notes", kind="location", project_id=None)],
    )
    monkeypatch.setattr("cowork.factory.other_stores.other_stores_folders", lambda *, db_uri: others)
    with pytest.raises(ProjectLocationRefused) as refused:
        _create(engine, "notes", theirs)
    assert refused.value.code is ProjectLocationRefusal.project_folder
    assert "'Their notes'" in str(refused.value)


# -- what still creates ------------------------------------------------------


@pytest.mark.parametrize("relative", [
    "Documents/notes", "Projects/checkout", ".cowork-notes", ".claude-notes", ".config-backup", ".sshkeys-old",
    "Library/Application Support/Notes", "Documents/first-sibling",
])
def test_an_ordinary_folder_still_creates(engine, home, relative):
    _create(engine, "first", _folder(home / "Documents" / "first"))
    folder = _folder(home / relative)
    assert _create(engine, "notes", folder) == folder.resolve()


def test_a_refused_create_writes_nothing_in_the_folder(engine, home):
    before = sorted(os.listdir(home))
    with pytest.raises(ProjectLocationRefused):
        _create(engine, "notes", home)
    assert sorted(os.listdir(home)) == before
    assert _rows(engine) == [GENERAL_PROJECT]


def test_code_modes_adoption_keeps_its_own_rules(engine, home):
    """Code mode's create and the legacy import adopt a resource folder through `stage_project_create` with no
    other stores, and the new check leaves them as they were."""
    service = ProjectService(ScopedSession(Session(engine), LOCAL_SCOPE))
    with service._name_namespace_lock():
        project = service.stage_project_create("notes", project_id=uuid4(), path=home / ".claude")
    assert Path(project.path) == (home / ".claude").resolve()


# -- the route ---------------------------------------------------------------


def test_the_route_answers_a_400_that_names_the_code_and_the_folder(home):
    from fastapi.testclient import TestClient

    from cowork.server import create_app

    client = TestClient(create_app(), base_url="http://127.0.0.1:26866", client=("127.0.0.1", 54321))
    folder = home / ".ssh"
    res = client.post("/api/v1/projects/", json={"name": "keys", "path": str(folder)})
    assert res.status_code == 400, res.text
    assert res.headers[ERROR_CODE_HEADER] == ProjectLocationRefusal.agent_config.value
    assert unquote(res.headers[ERROR_FOLDER_HEADER]) == str(folder.resolve())
    assert str(folder.resolve()) in res.json()["detail"]
