"""A deleted conversation reaches the conversation deleted hooks
(turn_observers.register_conversation_deleted_hook) once, after its delete
commits: a chat delete and each conversation of a project delete alike."""
from __future__ import annotations

from uuid import uuid4

import pytest
from sqlmodel import Session

from cowork import streaming
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.db.session import get_engine
from cowork.models.conversation import Conversation
from cowork.services.conversations import ConversationService
from cowork.services.projects import GENERAL_PROJECT_ID, ProjectService
from cowork.streaming.turn_observers import register_conversation_deleted_hook

from _turn_hooks import isolated_hooks


@pytest.fixture(autouse=True)
def _isolated():
    with isolated_hooks():
        yield


@pytest.fixture()
def session():
    engine = get_engine(get_app_settings().database.uri)
    with Session(engine) as s:
        yield s


@pytest.fixture()
def deleted() -> list[str]:
    seen: list[str] = []
    register_conversation_deleted_hook(hook=seen.append)
    return seen


def _service(*, session) -> ConversationService:
    return ConversationService(ScopedSession(session, LOCAL_SCOPE))


def test_a_chat_delete_reaches_the_hook_once(session, deleted):
    conversation = _service(session=session).create_conversation("topic", project_id=GENERAL_PROJECT_ID)
    other = _service(session=session).create_conversation("other", project_id=GENERAL_PROJECT_ID)

    assert _service(session=session).delete_conversation(conversation.id) is True

    assert deleted == [str(conversation.id)]
    assert str(other.id) not in deleted


def test_the_hook_hears_of_the_delete_before_the_running_turn_is_discarded(session, monkeypatch):
    """The discard cancels the chat's running turn, which then ends as
    discarded. The hook comes first, so a Factory agent's open question
    closes as its deleted chat's rather than as an interrupted turn's."""
    order: list[str] = []
    register_conversation_deleted_hook(hook=lambda conversation_id: order.append("hook"))
    monkeypatch.setattr(streaming, "discard_conversation", lambda conversation_id: order.append("discard"))
    conversation = _service(session=session).create_conversation("topic", project_id=GENERAL_PROJECT_ID)

    assert _service(session=session).delete_conversation(conversation.id) is True

    assert order == ["hook", "discard"]


def test_a_delete_that_finds_nothing_reaches_no_hook(session, deleted):
    assert _service(session=session).delete_conversation(uuid4()) is False
    assert deleted == []


def test_a_delete_that_fails_before_its_commit_reaches_no_hook(session, deleted, monkeypatch):
    conversation = _service(session=session).create_conversation("topic", project_id=GENERAL_PROJECT_ID)

    def failing(self, conversation, **kwargs):
        raise RuntimeError("stage failed")

    monkeypatch.setattr(ConversationService, "stage_delete_conversation_row", failing)
    with pytest.raises(RuntimeError, match="stage failed"):
        _service(session=session).delete_conversation(conversation.id)

    assert deleted == []


def test_a_project_delete_reaches_the_hook_once_per_conversation(session, deleted):
    project = ProjectService(ScopedSession(session, LOCAL_SCOPE)).create_project(f"deleted-hook-{uuid4().hex[:8]}")
    first = _service(session=session).create_conversation("first", project_id=project.id)
    second = _service(session=session).create_conversation("second", project_id=project.id)

    assert ProjectService(ScopedSession(session, LOCAL_SCOPE)).delete_project(project.id) is True

    assert sorted(deleted) == sorted([str(first.id), str(second.id)])


def test_a_failing_hook_leaves_the_delete_done(session):
    def broken(conversation_id: str) -> None:
        raise RuntimeError("hook down")

    register_conversation_deleted_hook(hook=broken)
    conversation = _service(session=session).create_conversation("topic", project_id=GENERAL_PROJECT_ID)

    assert _service(session=session).delete_conversation(conversation.id) is True
    session.expire_all()
    assert session.get(Conversation, conversation.id) is None
