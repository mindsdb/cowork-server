"""Deliver a signed Plan's invitation to preview its Linear ticket to the same Anton chat.

The answer starts delivery; desktop's ready poll retries after a busy turn or
a restart. Only the saved question is a receipt. If the server died between
the chat commit and marking the sign-off, that same question settles the send.
"""

import asyncio
import logging
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import func
from sqlmodel import col, select

from cowork.agent_warmup import wait_for_agent_runtime
from cowork.factory.anton_events import read_anton_launch
from cowork.factory.engine_events import serves_desktop_store
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.handoffs import approved_start_draft, current_flow_session, linear_ticket_pending
from cowork.factory.models import AskRow, FactorySessionRow
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.conversation import Conversation
from cowork.models.message import Message
from cowork.schemas.responses import ResponsesRequest, Role

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Delivery:
    session_id: str
    line: str
    launch_seq: int


class _Changed(Exception):
    """The chat or its signed draft changed before the turn could start."""


def _due(owner: str):
    return (
        AskRow.user_id == owner, AskRow.harness == "anton", AskRow.kind == "sign_off",
        AskRow.state == "answered", AskRow.answered_in == "inbox", AskRow.decision == "sign_off",
        col(AskRow.handoff)["linear_ticket_due"].as_boolean().is_(True), col(AskRow.go_used_at).is_(None),
    )


def _due_ids(*, db_uri: str, owner: str) -> list[str]:
    with read_transaction(db_uri=db_uri) as db:
        return list(db.exec(select(AskRow.ask_id).where(*_due(owner))).all())


def _recipient(*, db_uri: str, owner: str, ask_id: str) -> _Delivery | None:
    if owner != factory_owner_user_id():
        return None
    with read_transaction(db_uri=db_uri) as db:
        row = db.exec(select(AskRow).where(*_due(owner), AskRow.ask_id == ask_id)).first()
        if row is None or row.session_id is None or row.work_item_id is None:
            return None
        launch = read_anton_launch(db=db, db_uri=db_uri, session_id=row.session_id)
        if (launch is None or launch.tool_scope.flow_agent != "start_work" or launch.launch_seq > row.opened_seq
                or (launch.scope.user_id, launch.scope.project_id, launch.scope.work_item_id) != (
                    owner, row.project_id, row.work_item_id)):
            return None
        session = db.get(FactorySessionRow, row.session_id)
        if (session is None or session.projection.get("stop_attempt") is not None
                or session.projection.get("state") == "stopped" or db.get(Conversation, UUID(row.session_id)) is None):
            return None
        try:
            item = get_work_item_in_transaction(session=db, owner_user_id=owner, work_item_id=row.work_item_id)
        except WorkItemNotFound:
            return None
        if (item.state != "in_progress" or item.flow_step != "start_work"
                or current_flow_session(session=db, item=item) != row.session_id):
            return None
        signed = approved_start_draft(session=db, item=item, subject_session_id=row.session_id)
        if signed is None or signed.ask_id != ask_id or not linear_ticket_pending(item=item, signed=signed):
            return None
        # The sequence identifies this signed draft even if the same chat later signs off a revised draft.
        line = (f"The ticket draft is signed off (record {row.opened_seq}). Read sign_off with work_item_get "
                "and call linear_issue_create to show the ticket for approval.")
        return _Delivery(session_id=row.session_id, launch_seq=launch.launch_seq, line=line)


def _settle_saved(*, db_uri: str, owner: str, ask_id: str, delivery: _Delivery) -> bool:
    with write_transaction(db_uri=db_uri) as db:
        ask = db.exec(select(AskRow).where(*_due(owner), AskRow.ask_id == ask_id, AskRow.session_id == delivery.session_id)).first()
        if ask is None:
            return True
        # ResponsesHandler preserves the exact string as the user message's JSON content.
        saved = db.exec(select(Message.id).where(
            Message.conversation_id == UUID(delivery.session_id), Message.role == Role.user,
            func.json_extract(col(Message.content), "$") == delivery.line,
        ).limit(1)).first()
        if saved is None:
            return False
        ask.go_used_at = datetime.now(UTC)
        db.add(ask)
        return True


# The answer and recurring ready polls run on the server's single event loop.
_sending: set[tuple[str, str]] = set()


async def _send(*, db_uri: str, owner: str, ask_id: str, agent_warmup: asyncio.Task | None) -> None:
    from cowork.handlers.responses import ResponsesHandler
    from cowork.streaming.registry import TurnInProgress, registry

    recipient = await asyncio.to_thread(_recipient, db_uri=db_uri, owner=owner, ask_id=ask_id)
    if recipient is None or await asyncio.to_thread(_settle_saved, db_uri=db_uri, owner=owner,
                                                   ask_id=ask_id, delivery=recipient):
        return
    session_id = recipient.session_id
    current = registry.get(session_id)
    if (current is not None and current.is_answering) or registry.pending_start_count(conversation_id=session_id):
        return
    await wait_for_agent_runtime(agent_warmup)

    async def confirm() -> None:
        if (await asyncio.to_thread(_recipient, db_uri=db_uri, owner=owner, ask_id=ask_id) != recipient
                or registry.pending_start_count(conversation_id=session_id)):
            raise _Changed

    # The existing chat supplies its saved model and reasoning effort. Deleting it during this send must win.
    handler = ResponsesHandler(principal=None, interactive=True, adopt_missing_conversation=False)
    handler.before_start = confirm
    try:
        stream = await handler.handle(ResponsesRequest(input=recipient.line, conversation=session_id,
                                                      stream=True, harness="anton", browser="off"))
    except (TurnInProgress, _Changed):
        return
    if isinstance(stream, AsyncGenerator):
        await stream.aclose()
    handle = handler.last_run_handle
    if handle is not None and await handle.wait_for_saved_question():
        await asyncio.to_thread(_settle_saved, db_uri=db_uri, owner=owner, ask_id=ask_id, delivery=recipient)


async def send_anton_ticket_lines(*, db_uri: str, owner: str, ask_id: str | None = None,
                                  agent_warmup: asyncio.Task | None = None) -> None:
    if not serves_desktop_store(db_uri=db_uri):
        return
    ids = [ask_id] if ask_id is not None else await asyncio.to_thread(_due_ids, db_uri=db_uri, owner=owner)
    for pending in ids:
        key = db_uri, pending
        if key in _sending:
            continue
        _sending.add(key)
        try:
            await _send(db_uri=db_uri, owner=owner, ask_id=pending, agent_warmup=agent_warmup)
        except Exception as error:  # A failed or busy turn remains due for the next ready poll.
            logger.warning("Could not deliver the signed ticket draft to Anton Plan",
                           extra={"ask_id": pending, "error_type": type(error).__name__})
        finally:
            _sending.discard(key)
