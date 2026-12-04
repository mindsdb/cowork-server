"""A turn's message save after its conversation was deleted.

The app's SQLite enforces foreign keys (cowork.db.connection_rules.APP_RULES),
as PostgreSQL does, so a message whose conversation is gone is refused. A
remote turn's question (_save_remote_question) and a channel turn's end-of-turn
saves (AntonChannelRuntime._save_turn_row) log that at warning, with the
conversation's id and never the message, and drop the row; the turn goes on.
Any other refusal still raises. The run a deleted schedule's slot would start
is tests/test_schedule_cloud_hardening.py's.
"""
from __future__ import annotations

import contextlib
import logging
import sqlite3
from functools import partial
from uuid import UUID

import pytest
from sqlalchemy.exc import IntegrityError
from sqlmodel import select

from cowork.channels import runtime as channel_runtime
from cowork.channels.runtime import AntonChannelRuntime
from cowork.db.scoped import LOCAL_SCOPE, unsafe_unscoped_session
from cowork.db.units import run_db
from cowork.handlers import responses as responses_mod
from cowork.handlers.responses import _save_remote_question
from cowork.models.message import Message
from cowork.services.conversations import ConversationService
from cowork.services.projects import GENERAL_PROJECT_ID
from cowork.streaming.registry import TurnLifecycle

QUESTION = "zx-canary-question-text"


async def _deleted_conversation() -> UUID:
    def seed(session) -> UUID:
        return ConversationService(session).create_conversation("topic", project_id=GENERAL_PROJECT_ID).id

    def delete(session, *, conversation_id: UUID) -> None:
        ConversationService(session).delete_conversation(conversation_id, cleanup_project_files=False)

    conversation_id = await run_db(seed, scope=LOCAL_SCOPE)
    await run_db(partial(delete, conversation_id=conversation_id), scope=LOCAL_SCOPE)
    return conversation_id


async def _messages(conversation_id: UUID) -> list[Message]:
    def read(session) -> list[Message]:
        raw = unsafe_unscoped_session(session)
        return list(raw.exec(select(Message).where(Message.conversation_id == conversation_id)).all())

    return await run_db(read, scope=LOCAL_SCOPE)


def _unique_refusal() -> IntegrityError:
    """A real SQLite refusal that is not a foreign key's."""
    with contextlib.closing(sqlite3.connect(":memory:")) as connection:
        connection.execute("CREATE TABLE taken (id INTEGER PRIMARY KEY)")
        connection.execute("INSERT INTO taken VALUES (1)")
        try:
            connection.execute("INSERT INTO taken VALUES (1)")
        except sqlite3.IntegrityError as error:
            return IntegrityError("INSERT INTO taken", (), error)
    raise AssertionError("the insert was not refused")


@pytest.fixture
def dropped_lines(monkeypatch, caplog):
    """The warning lines a logger here wrote. The migration tests' alembic env
    calls fileConfig, which disables every logger that existed before it for
    the rest of the session, so both loggers are turned back on first."""
    for logger in (responses_mod.logger, channel_runtime.log):
        monkeypatch.setattr(logger, "disabled", False)
        caplog.set_level(logging.WARNING, logger=logger.name)

    def lines(logger: logging.Logger) -> list[logging.LogRecord]:
        return [record for record in caplog.records if record.name == logger.name and record.levelno >= logging.WARNING]

    return lines


async def test_a_remote_question_for_a_deleted_conversation_is_dropped_and_logged(dropped_lines):
    conversation_id = await _deleted_conversation()
    lifecycle = TurnLifecycle()

    saved = await run_db(
        partial(_save_remote_question, lifecycle=lifecycle, conversation_id=conversation_id, content=QUESTION),
        scope=LOCAL_SCOPE,
    )

    assert saved is None
    assert lifecycle.question_id is None
    assert await _messages(conversation_id) == []
    [line] = dropped_lines(responses_mod.logger)
    assert (line.levelname, line.event, line.step, line.conversation_id) == (
        "WARNING", "turn_row_dropped", "save_question", str(conversation_id),
    )
    assert QUESTION not in repr(vars(line))


async def test_a_remote_question_refused_for_another_reason_still_raises(monkeypatch, dropped_lines):
    conversation_id = await _deleted_conversation()

    def refused(self, *args, **kwargs):
        raise _unique_refusal()

    monkeypatch.setattr(ConversationService, "save_user_message", refused)

    with pytest.raises(IntegrityError):
        await run_db(
            partial(_save_remote_question, lifecycle=TurnLifecycle(), conversation_id=conversation_id, content=QUESTION),
            scope=LOCAL_SCOPE,
        )
    assert dropped_lines(responses_mod.logger) == []


@pytest.mark.parametrize("what", ["question", "answer"])
async def test_a_channel_turns_save_for_a_deleted_conversation_is_dropped_and_logged(dropped_lines, what):
    """Both end-of-turn saves go through _save_turn_row, the question's from
    the turn's `finally`, so a turn whose conversation was deleted while it
    ran still ends and delivers its reply."""
    conversation_id = await _deleted_conversation()

    await AntonChannelRuntime._save_turn_row(
        conversation_id=conversation_id,
        save=lambda session: ConversationService(session).save_user_message(conversation_id, QUESTION),
        scope=LOCAL_SCOPE,
        what=what,
    )

    assert await _messages(conversation_id) == []
    [line] = dropped_lines(channel_runtime.log)
    assert (line.levelname, line.event, line.step, line.conversation_id) == (
        "WARNING", "turn_row_dropped", f"save_{what}", str(conversation_id),
    )
    assert QUESTION not in repr(vars(line))


async def test_a_channel_turns_save_refused_for_another_reason_still_raises(dropped_lines):
    conversation_id = await _deleted_conversation()

    def refused(session):
        raise _unique_refusal()

    with pytest.raises(IntegrityError):
        await AntonChannelRuntime._save_turn_row(
            conversation_id=conversation_id, save=refused, scope=LOCAL_SCOPE, what="question",
        )
    assert dropped_lines(channel_runtime.log) == []
