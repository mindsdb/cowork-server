"""Another project's folder as a working folder, on a Mac with the desktop sandbox on."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel

from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.models.project import Project
from cowork.services import conversation_folders
from cowork.services.conversation_folders import (
    ConversationFolderService,
    folder_refusal,
    resolve_folder,
)
from cowork.services.conversations import ConversationService

APP_DATA = "Choose a folder that does not hold Cowork's own data"
IN_PROJECT = "This folder is already part of the chat's project"


@pytest.fixture()
def cowork(tmp_path, monkeypatch) -> SimpleNamespace:
    """A Cowork home with projects A (the chat's) and B, and adopted projects outside it."""
    home = tmp_path / "home"
    monkeypatch.setenv("COWORK_HOME", str(home))
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.delenv("COWORK_TURN_BACKEND", raising=False)
    get_app_settings.cache_clear()
    a, b = home / "projects" / "A", home / "projects" / "B"
    documents = tmp_path / "user" / "Documents"
    campaign = documents / "Campaign"
    for folder in (
        a, b / "data", b / ".anton", b / "conversations" / "c1", b / "skills" / "s",
        campaign / "data", tmp_path / "user" / "plain",
    ):
        folder.mkdir(parents=True, exist_ok=True)
    yield SimpleNamespace(home=home, a=a, b=b, documents=documents, campaign=campaign, user=tmp_path / "user")
    get_app_settings.cache_clear()


@pytest.fixture()
def mac_sandbox_on(monkeypatch):
    """A Mac whose desktop sandbox is on and whose anton can grant another project's folder."""
    monkeypatch.setattr(conversation_folders.sys, "platform", "darwin")
    monkeypatch.setattr(conversation_folders, "takes_project_grants", lambda: True, raising=False)


def _paths(*folders: Path) -> list[str]:
    return [str(folder) for folder in folders]


def test_another_projects_folder_and_a_folder_inside_it_are_accepted(cowork, mac_sandbox_on):
    projects = _paths(cowork.a, cowork.b, cowork.campaign)
    for folder in (cowork.b, cowork.b / "data", cowork.campaign, cowork.campaign / "data"):
        assert folder_refusal(str(folder), str(cowork.a), projects) is None, folder
        assert resolve_folder(str(folder), str(cowork.a), projects) == folder.resolve()


@pytest.mark.parametrize("below", [".anton", "conversations/c1", "skills", "skills/s"])
def test_a_folder_at_or_below_a_withheld_name_is_refused(cowork, mac_sandbox_on, below):
    projects = _paths(cowork.a, cowork.b)
    assert folder_refusal(str(cowork.b / below), str(cowork.a), projects) == APP_DATA


def test_a_withheld_name_in_another_letter_case_is_refused(cowork, mac_sandbox_on):
    folder = cowork.b / "data" / "Conversations" / "c1"
    folder.mkdir(parents=True)
    projects = _paths(cowork.a, cowork.b)
    assert folder_refusal(str(folder), str(cowork.a), projects) == APP_DATA
    (cowork.b / "data" / ".ANTON").mkdir()
    assert folder_refusal(str(cowork.b / "data" / ".ANTON"), str(cowork.a), projects) == APP_DATA


def test_the_rest_of_coworks_data_stays_refused(cowork, mac_sandbox_on):
    projects = _paths(cowork.a, cowork.b)
    for folder in (cowork.home, cowork.home / "projects"):
        assert folder_refusal(str(folder), str(cowork.a), projects) == APP_DATA, folder


def test_the_chats_own_project_and_a_folder_holding_it_are_refused(cowork, mac_sandbox_on):
    projects = _paths(cowork.a, cowork.b)
    assert folder_refusal(str(cowork.a), str(cowork.a), projects) == APP_DATA
    assert folder_refusal(str(cowork.home / "projects"), str(cowork.a), projects) == APP_DATA
    # A chat whose project sits inside another project's folder.
    own = cowork.campaign / "data" / "inner"
    own.mkdir()
    projects = _paths(own, cowork.campaign)
    assert folder_refusal(str(cowork.campaign), str(own), projects) == APP_DATA
    assert folder_refusal(str(own), str(own), projects) == IN_PROJECT


def test_a_project_folder_that_holds_another_project_is_refused(cowork, mac_sandbox_on):
    """An adopted ~/Documents holding an adopted project: the inner one could be moved out of it."""
    projects = _paths(cowork.a, cowork.documents, cowork.campaign)
    assert folder_refusal(str(cowork.documents), str(cowork.a), projects) == APP_DATA
    assert folder_refusal(str(cowork.campaign), str(cowork.a), projects) is None


def test_a_project_folder_that_holds_coworks_own_data_is_refused(cowork, mac_sandbox_on, monkeypatch):
    monkeypatch.setenv("COWORK_VAULT_DIR", str(cowork.campaign / "vault"))
    get_app_settings.cache_clear()
    projects = _paths(cowork.a, cowork.campaign)
    assert folder_refusal(str(cowork.campaign), str(cowork.a), projects) == APP_DATA
    assert folder_refusal(str(cowork.campaign / "data"), str(cowork.a), projects) is None


@pytest.mark.skipif(sys.platform != "darwin", reason="case-insensitive volume")
def test_projects_are_compared_without_letter_case(cowork, mac_sandbox_on):
    other_case = cowork.b.parent / "b"
    projects = _paths(cowork.a, cowork.b)
    assert folder_refusal(str(other_case / "data"), str(cowork.a), projects) is None
    holder = cowork.user / "Holder"
    (holder / "Inner").mkdir(parents=True)
    projects = _paths(cowork.a, holder, holder / "inner")
    assert folder_refusal(str(holder), str(cowork.a), projects) == APP_DATA


def test_without_the_sandbox_or_on_windows_another_project_stays_refused(cowork, monkeypatch):
    """Off, on Windows, or with an anton that can't grant it, the folder rule is today's."""
    from cowork import desktop_sandbox

    projects = _paths(cowork.a, cowork.b)
    monkeypatch.setattr(desktop_sandbox, "desktop_sandbox_on", lambda: False)
    assert folder_refusal(str(cowork.b), str(cowork.a), projects) == APP_DATA
    monkeypatch.setattr(desktop_sandbox, "desktop_sandbox_on", lambda: True)
    monkeypatch.setattr(desktop_sandbox.sys, "platform", "win32")
    assert folder_refusal(str(cowork.b), str(cowork.a), projects) == APP_DATA


def test_on_a_mac_with_an_anton_that_cannot_grant_it_another_project_stays_refused(cowork, mac_sandbox_on, monkeypatch):
    """Otherwise the folder is offered and every read in it is refused."""
    monkeypatch.setattr(conversation_folders, "takes_project_grants", lambda: False, raising=False)
    assert folder_refusal(str(cowork.b), str(cowork.a), _paths(cowork.a, cowork.b)) == APP_DATA


def _chat(session: Session, cowork) -> tuple[ConversationFolderService, object]:
    for name, folder in (("A", cowork.a), ("B", cowork.b)):
        session.add(Project(name=name, path=str(folder)))
    session.commit()
    scoped = ScopedSession(session, LOCAL_SCOPE)
    project_a = next(p for p in scoped.exec(scoped.select(Project)).all() if p.name == "A")
    conversation = ConversationService(scoped).create_conversation("topic", project_id=project_a.id)
    return ConversationFolderService(scoped), conversation


def _session() -> Session:
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    return Session(engine, expire_on_commit=False)


def test_the_chat_adds_another_projects_folder_from_the_projects_records(cowork, mac_sandbox_on):
    with _session() as session:
        service, conversation = _chat(session, cowork)
        assert sorted(service.project_paths()) == sorted(_paths(cowork.a, cowork.b))
        row = service.add_folder(conversation.id, str(cowork.b))
        assert Path(row.path) == cowork.b.resolve()


def test_a_folder_in_coworks_data_that_is_no_project_is_refused_through_the_service(cowork, mac_sandbox_on):
    stray = cowork.home / "projects" / "not-a-project"
    stray.mkdir()
    with _session() as session:
        service, conversation = _chat(session, cowork)
        with pytest.raises(conversation_folders.FolderRefused, match="does not hold Cowork's own data"):
            service.add_folder(conversation.id, str(stray))


def test_without_the_sandbox_no_project_is_read(cowork, monkeypatch):
    monkeypatch.setattr(conversation_folders, "takes_project_grants", lambda: False, raising=False)
    with _session() as session:
        service, conversation = _chat(session, cowork)
        assert service.project_paths() == []
        with pytest.raises(conversation_folders.FolderRefused, match="does not hold Cowork's own data"):
            service.add_folder(conversation.id, str(cowork.b))
