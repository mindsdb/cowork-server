"""Cowork's chat list and search keep Factory conversations on their own Agents rows, and an agent's chat names its
start line."""

from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
import sqlalchemy as sa
from sqlmodel import SQLModel

from cowork import app_secret
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE
from cowork.db.units import unit_session
from cowork.factory import anton_events, anton_launch
from cowork.factory.models import AskRow, FactorySessionRecordRow
from cowork.factory.records_delete import delete_session_records
from cowork.factory.session_end import end_session
from cowork.factory.write_path import write_transaction
from cowork.handlers import responses
from cowork.models.conversation import Conversation
from cowork.services.conversations import ConversationService
from tests._launch_handoff import PROOF
from tests.factory.test_anton_events import launch_anton

#: The window's conversation writes carry its proof (ENG-5844).
PROVED = {app_secret.WINDOW_PROOF_HEADER: PROOF}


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
            moved = getattr(library_api, method)(f"/api/v1/conversations/{agent}{suffix}", headers=PROVED,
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
    repaired = library_api.patch(f"/api/v1/conversations/{agent}", headers=PROVED, json={"project_id": str(project)})
    assert repaired.status_code == 200, repaired.text
    end_session(db_uri=factory_home.db_uri, session_id=agent)
    check()
    with write_transaction(db_uri=factory_home.db_uri) as db:
        assert delete_session_records(session=db, session_id=agent, user_id="owner") is not None
        assert db.get(FactorySessionRecordRow, agent) is None
    check()
    moved = library_api.post(f"/api/v1/conversations/{ordinary_id}/move", headers=PROVED, json={"project_id": destination, "move_objects": False})
    assert moved.status_code == 200, moved.text
    restored = library_api.patch(f"/api/v1/conversations/{ordinary_id}", headers=PROVED, json={"project_id": str(project)})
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


HEAD = "Scope on work item 3f9a1c2e (feature). Read it with work_item_get for 3f9a1c2e-7b4d-4c1a-9e2f-5a6b7c8d9e0f."
FRAME = "You are Scope.\n\nNever print a secret."


@pytest.fixture
def anton_chat(factory_home, factory_work_item_project, monkeypatch):
    """Opens an Anton agent's empty chat, whose go approved the start line it is called with."""
    monkeypatch.setattr(db_session.settings.database, "uri", factory_home.db_uri)
    monkeypatch.setattr(anton_events, "registered_anton_store", lambda: factory_home.db_uri)
    SQLModel.metadata.create_all(db_session.get_engine(factory_home.db_uri))

    def open_chat(start_line: str) -> UUID:
        agent = launch_anton(store=factory_home, project=factory_work_item_project)
        with write_transaction(db_uri=factory_home.db_uri) as db:
            db.add(AskRow(
                ask_id=str(uuid4()), user_id="owner", project_id=factory_work_item_project, source="cowork",
                kind="next_agent", summary="Start Scope", questions=[], parts=[], secret=False, rules=[],
                messages_unchecked=False, changes=[], files=[], answerable_in=["inbox"], state="answered",
                opened_at=datetime.now(UTC), launch_session_id=agent, go_start_line=start_line,
            ))
        with unit_session(scope=LOCAL_SCOPE) as db:
            ConversationService(db).create_conversation(topic="Plan", project_id=UUID(factory_work_item_project),
                                                       conversation_id=UUID(agent), harness="anton")
        return UUID(agent)

    return open_chat


def _start_lines(items: list[dict]) -> list[str | None]:
    return [item.get("start_line") for item in items]


@pytest.mark.parametrize("line", [HEAD, HEAD + "\nKeep the old API.\n\nAnd its tests."], ids=["no-note", "note"])
def test_an_agents_first_question_names_its_start_line_and_no_later_message_does(anton_chat, line):
    chat = anton_chat(line)
    question = f"{FRAME}\n\n{line}\n\nAdditional repository worktrees:\n/work/api"
    with unit_session(scope=LOCAL_SCOPE) as db:
        service = ConversationService(db)
        service.save_user_message(chat, question)
        service.save_user_message(chat, "Which file holds the test?")
        # The person's own message stays theirs, even one that quotes the line.
        service.save_user_message(chat, line)
        items = service.get_messages(chat)
        assert _start_lines(items) == [line, None, None]
        assert items[0]["content"] == question
        # Only the page that holds the first question names the line, never the first message of a later page.
        newest = service.get_messages_page(chat, limit=2)
        assert _start_lines(newest.items) == [None, None]
        assert _start_lines(service.get_messages_page(chat, limit=2, before=newest.next_before).items) == [line]


def test_a_first_question_without_the_line_names_none(anton_chat):
    """As when the opening turn was deleted, so the person's message comes first."""
    chat = anton_chat(HEAD)
    with unit_session(scope=LOCAL_SCOPE) as db:
        service = ConversationService(db)
        service.save_user_message(chat, "Which file holds the test?")
        assert _start_lines(service.get_messages(chat)) == [None]


def test_an_ordinary_chat_and_another_store_name_no_start_line(anton_chat, factory_work_item_project, monkeypatch):
    chat = anton_chat(HEAD)
    with unit_session(scope=LOCAL_SCOPE) as db:
        service = ConversationService(db)
        ordinary = service.create_conversation(topic="Ordinary", project_id=UUID(factory_work_item_project)).id
        for conversation in (chat, ordinary):
            service.save_user_message(conversation, HEAD)
        assert _start_lines(service.get_messages(ordinary)) == [None]
        for registered in (None, "sqlite:///another-factory.db"):
            monkeypatch.setattr(anton_events, "registered_anton_store", lambda: registered)
            assert _start_lines(service.get_messages(chat)) == [None]


def test_a_store_whose_address_has_a_password_still_owns_its_agents_turns(monkeypatch):
    """``str()`` of an engine's address hides the password, so it never equals the address the store registered."""
    address = "postgresql://cowork:a-password@database/cowork"
    reached = []
    session = SimpleNamespace(get_bind=lambda: sa.create_engine(address), reach_factory_rows=lambda: reached.append(True))
    monkeypatch.setattr(anton_events, "registered_anton_store", lambda: address)
    monkeypatch.setattr(anton_launch, "requires_anton_turn", lambda **_: True)
    monkeypatch.setattr(responses, "unsafe_unscoped_session", lambda scoped: scoped)

    assert responses._factory_anton_turn(session, uuid4(), None)
    # The policies hide the Factory's rows from cowork's own session until it asks for them.
    assert reached == [True]
