"""Cowork's chat list and search keep Factory conversations on their own Agents rows."""

from uuid import UUID

import pytest
from sqlmodel import SQLModel

from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE
from cowork.db.units import unit_session
from cowork.factory import anton_events
from cowork.factory.models import FactorySessionRecordRow
from cowork.factory.records_delete import delete_session_records
from cowork.factory.session_end import end_session
from cowork.factory.write_path import write_transaction
from cowork.models.conversation import Conversation
from cowork.services.conversations import ConversationService
from tests.factory.test_anton_events import launch_anton


@pytest.mark.usefixtures("handoff_held")
def test_factory_chat_is_hidden_through_end_and_record_deletion(
    factory_home, factory_work_item_project, library_api, add_factory_project, monkeypatch,
):
    monkeypatch.setattr(db_session.settings.database, "uri", factory_home.db_uri)
    monkeypatch.setattr(anton_events, "registered_anton_store", lambda: factory_home.db_uri)
    SQLModel.metadata.create_all(db_session.get_engine(factory_home.db_uri))
    project = UUID(factory_work_item_project)
    with unit_session(scope=LOCAL_SCOPE) as db:
        ordinary = ConversationService(db).create_conversation(topic="Visibility item ordinary", project_id=project)
        ordinary_id = str(ordinary.id)
    agent = launch_anton(store=factory_home, project=str(project), user="owner")
    with unit_session(scope=LOCAL_SCOPE) as db:
        ConversationService(db).create_conversation(topic="Visibility item factory", project_id=project,
                                                   conversation_id=UUID(agent), harness="anton")

    destination = add_factory_project(name="beta")

    def check():
        # The newer Factory chat must leave room for an older ordinary chat on a full page.
        for params in ({"project_id": str(project)}, {"project": "all"}):
            listed = library_api.get("/api/v1/conversations/", params={**params, "limit": 1})
            assert listed.status_code == 200, listed.text
            assert [row["id"] for row in listed.json()["conversations"]] == [ordinary_id]
        found = library_api.get("/api/v1/search", params={"q": "Visibility item"})
        assert found.status_code == 200, found.text
        assert [hit["id"] for hit in found.json()["results"] if hit["type"] == "task"] == [ordinary_id]
        for method, suffix in (("patch", ""), ("post", "/move")):
            moved = getattr(library_api, method)(f"/api/v1/conversations/{agent}{suffix}",
                                                json={"project_id": destination})
            assert moved.status_code == 409, moved.text
        direct = library_api.get(f"/api/v1/conversations/{agent}")
        assert direct.status_code == 200, direct.text
        assert direct.json()["id"] == agent

    check()
    # A chat moved before this protection can still be recovered in its owning Project.
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.get(Conversation, UUID(agent)).project_id = UUID(destination)
    listed = library_api.get("/api/v1/conversations/", params={"project_id": destination})
    assert listed.status_code == 200 and not listed.json()["conversations"]
    repaired = library_api.patch(f"/api/v1/conversations/{agent}", json={"project_id": str(project)})
    assert repaired.status_code == 200, repaired.text
    end_session(db_uri=factory_home.db_uri, session_id=agent)
    check()
    with write_transaction(db_uri=factory_home.db_uri) as db:
        assert delete_session_records(session=db, session_id=agent, user_id="owner") is not None
        assert db.get(FactorySessionRecordRow, agent) is None
    check()
    moved = library_api.post(f"/api/v1/conversations/{ordinary_id}/move", json={"project_id": destination, "move_objects": False})
    assert moved.status_code == 200, moved.text
    restored = library_api.patch(f"/api/v1/conversations/{ordinary_id}", json={"project_id": str(project)})
    assert restored.status_code == 200, restored.text


def test_ordinary_chat_stays_visible_without_a_matching_factory_store(
    factory_home, factory_work_item_project, monkeypatch,
):
    monkeypatch.setattr(db_session.settings.database, "uri", factory_home.db_uri)
    SQLModel.metadata.create_all(db_session.get_engine(factory_home.db_uri))
    agent = launch_anton(store=factory_home, project=factory_work_item_project)
    with unit_session(scope=LOCAL_SCOPE) as db:
        service = ConversationService(db)
        chat = service.create_conversation(topic="Anton", project_id=UUID(factory_work_item_project),
                                           conversation_id=UUID(agent), harness="anton")
        for registered in (None, "sqlite:///another-factory.db"):
            monkeypatch.setattr(anton_events, "registered_anton_store", lambda: registered)
            assert [row.id for row in service.list_conversations(all_projects=True)] == [chat.id]


def test_launcher_event_without_a_session_record_keeps_the_ordinary_chat(
    factory_home, factory_work_item_project, monkeypatch,
):
    monkeypatch.setattr(db_session.settings.database, "uri", factory_home.db_uri)
    monkeypatch.setattr(anton_events, "registered_anton_store", lambda: factory_home.db_uri)
    SQLModel.metadata.create_all(db_session.get_engine(factory_home.db_uri))
    agent = launch_anton(store=factory_home, project=factory_work_item_project, recorded=False)
    with unit_session(scope=LOCAL_SCOPE) as db:
        service = ConversationService(db)
        chat = service.create_conversation(topic="Ordinary", project_id=UUID(factory_work_item_project),
                                           conversation_id=UUID(agent), harness="anton")
        assert [row.id for row in service.list_conversations(all_projects=True)] == [chat.id]
