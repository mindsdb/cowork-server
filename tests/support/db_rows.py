"""Teardown deletes for rows a test leaves in the shared test database.

The app's engine enforces foreign keys (cowork.db.connection_rules.APP_RULES),
so a teardown deletes the rows that point at a parent before the parent, as
the app's own deletes do. Each statement runs as it is issued, children first;
the caller commits.
"""
from __future__ import annotations

from collections.abc import Collection
from uuid import UUID

from sqlalchemy import delete, update
from sqlmodel import Session, select

from cowork.models.channel import ChannelBinding
from cowork.models.conversation import Conversation
from cowork.models.conversation_folder import ConversationFolder
from cowork.models.message import Message
from cowork.models.message_event import MessageEvent
from cowork.models.project import Project
from cowork.models.schedule import Schedule, ScheduleRun
from cowork.models.task_object import TaskObject


def delete_conversations(session: Session, *, conversation_ids: Collection[UUID]) -> None:
    """Delete these conversations with the rows that point at them.

    Their messages and those messages' events, task objects and folders are
    deleted; the link a schedule, a run or a channel binding keeps to one is
    cleared and the row kept, as ConversationService.stage_delete_conversation_row
    does. The artifact rows whose key cascades go with the conversation."""
    ids = list(conversation_ids)
    if not ids:
        return
    messages = select(Message.id).where(Message.conversation_id.in_(ids))
    session.exec(delete(MessageEvent).where(MessageEvent.message_id.in_(messages)))
    session.exec(delete(Message).where(Message.conversation_id.in_(ids)))
    session.exec(delete(TaskObject).where(TaskObject.conversation_id.in_(ids)))
    session.exec(delete(ConversationFolder).where(ConversationFolder.conversation_id.in_(ids)))
    session.exec(update(ScheduleRun).where(ScheduleRun.conversation_id.in_(ids)).values(conversation_id=None))
    session.exec(
        update(Schedule).where(Schedule.last_result_conversation_id.in_(ids)).values(last_result_conversation_id=None)
    )
    session.exec(
        update(ChannelBinding).where(ChannelBinding.anton_conversation_id.in_(ids)).values(anton_conversation_id=None)
    )
    session.exec(delete(Conversation).where(Conversation.id.in_(ids)))


def delete_projects(session: Session, *, project_ids: Collection[UUID]) -> None:
    """Delete these projects with their conversations (delete_conversations)
    and the task objects that point at them. The rows whose key cascades or
    sets NULL, such as schedules and their runs, repositories, artifact rows
    and channel bindings, follow the project."""
    ids = list(project_ids)
    if not ids:
        return
    conversation_ids = session.exec(select(Conversation.id).where(Conversation.project_id.in_(ids))).all()
    delete_conversations(session, conversation_ids=conversation_ids)
    session.exec(delete(TaskObject).where(TaskObject.project_id.in_(ids)))
    session.exec(delete(Project).where(Project.id.in_(ids)))
