"""Deliver a signed Plan's invitation to preview its Linear ticket to the same Anton chat, and the line that carries
a person's answer to a stop the stage's skill declares (``cowork.factory.skill_stops``).

The answer starts the delivery. A chat whose turn is still answering, as the
Plan's own turn often is when the person signs off, or that has a send of the
person's on its way, is waited for in this process, and the line goes after it.
Desktop main's ready poll delivers a line that a restart or a failed turn left
due. That poll runs when a window loads, when desktop main restores the agents
and while a Stop waits, so nothing else comes to retry a line soon.

Only the saved question is a receipt. If the server died between the chat
commit and marking the sign-off, that same question settles the send. A line
that can never go, since the work item has its Linear issue, the chat is
deleted or a newer sign-off replaced this one, is marked used with nothing
sent. Every other ticket line stays due: a stopped agent, a dropped work item
and a removed Linear team can all come back. A declared stop's line answers one
wait of the agent's, so it is marked used with nothing sent once the agent was
stopped or went on without it (``sign_off_line.skill_line_gone``) or its chat is
deleted. It stays due while a Stop is still under way.
"""

import asyncio
import logging
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from uuid import UUID

import sqlalchemy as sa
from sqlalchemy import and_, func, or_
from sqlalchemy.sql.elements import ColumnElement
from sqlmodel import Session, col, select

from cowork.agent_warmup import wait_for_agent_runtime
from cowork.factory.anton_events import read_anton_launch
from cowork.factory.dialect import on_postgresql
from cowork.factory.engine_events import serves_desktop_store
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.handoffs import approved_start_draft, current_flow_session, linear_ticket_pending
from cowork.factory.models import AskRow, FactorySessionRow
from cowork.factory.session_state import SessionProjection
from cowork.factory.send_record_contracts import SKILL_STEP_LINE
from cowork.factory.sign_off_line import skill_line_due, skill_line_gone
from cowork.factory.work_item_contracts import WorkItem
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.conversation import Conversation
from cowork.models.message import Message
from cowork.schemas.responses import ResponsesRequest, Role
from cowork.streaming.registry import RunHandle, TurnInProgress, registry

logger = logging.getLogger(__name__)

#: How often one delivery tries the chat before it leaves the line due. Each try follows a whole turn or a short wait.
_MAX_TRIES = 100
#: The wait before another try when the chat has no turn to wait for: a send of the person's that hasn't started its
#: turn yet, or a start that something else in the chat won.
_RETRY_SECONDS = 0.5


@dataclass(frozen=True)
class Delivery:
    session_id: str
    line: str
    launch_seq: int
    #: The Plan's own picks. A turn runs on the account's default for a pick its request leaves out.
    model: str | None
    effort: str | None


#: Reads the line due now and its chat, or None when none is due.
ReadDelivery = Callable[[], "Delivery | None"]


class _Changed(Exception):
    """The chat or its signed draft changed before the turn could start."""


class _Gone(Exception):
    """The line can never go, for a reason that can't change back."""


def _due(owner: str):
    return (
        AskRow.user_id == owner, AskRow.harness == "anton", AskRow.state == "answered", AskRow.answered_in == "inbox",
        col(AskRow.go_used_at).is_(None), or_(
            and_(AskRow.kind == "sign_off", AskRow.decision == "sign_off", col(AskRow.handoff)["linear_ticket_due"].as_boolean().is_(True)),
            and_(AskRow.kind == "skill_stop", AskRow.decision == "continue_step", AskRow.source == "sidecar",
                 col(AskRow.skill_step_id).is_not(None)),
        ),
    )


def _due_ids(*, db_uri: str, owner: str) -> list[str]:
    with read_transaction(db_uri=db_uri) as db:
        return list(db.exec(select(AskRow.ask_id).where(*_due(owner))).all())


def _can_never_go(*, db: Session, row: AskRow, item: WorkItem) -> bool:
    """Whether the line of the signed draft ``row`` has no chat to go to or no ticket to go for, for good: the work
    item has its Linear issue, the chat is deleted, or the work item has a newer sign-off."""
    assert row.session_id is not None
    if any(source.provider == "linear" for source in item.sources):
        return True
    if db.get(Conversation, UUID(row.session_id)) is None:
        return True
    return db.exec(select(AskRow.ask_id).where(
        AskRow.user_id == row.user_id, AskRow.work_item_id == item.id, AskRow.kind == "sign_off",
        AskRow.opened_seq > row.opened_seq,
    ).limit(1)).first() is not None


def _recipient(*, db_uri: str, owner: str, ask_id: str) -> Delivery | None:
    """The chat that takes the line now, or None while it can't take it but may again. Raises ``_Gone`` for a line
    that can never go."""
    if owner != factory_owner_user_id():
        return None
    with read_transaction(db_uri=db_uri) as db:
        row = db.exec(select(AskRow).where(*_due(owner), AskRow.ask_id == ask_id)).first()
        if row is None or row.session_id is None or row.work_item_id is None:
            return None
        try:
            item = get_work_item_in_transaction(session=db, owner_user_id=owner, work_item_id=row.work_item_id)
        except WorkItemNotFound:
            return None
        custom = row.kind == "skill_stop"
        if custom:
            if db.get(Conversation, UUID(row.session_id)) is None or skill_line_gone(db=db, row=row):
                raise _Gone
        elif _can_never_go(db=db, row=row, item=item):
            raise _Gone
        launch = read_anton_launch(db=db, db_uri=db_uri, session_id=row.session_id)
        if (launch is None or launch.tool_scope.flow_agent != item.flow_step or (not custom and launch.launch_seq > row.opened_seq)
                or (launch.scope.user_id, launch.scope.project_id, launch.scope.work_item_id) != (
                    owner, row.project_id, row.work_item_id)):
            return None
        session = db.get(FactorySessionRow, row.session_id)
        if session is None:
            return None
        agent = SessionProjection.model_validate(session.projection)
        if agent.stop_attempt is not None or agent.state == "stopped":
            return None
        if custom:
            if not skill_line_due(db=db, row=row):
                return None
            # Each stop has its own receipt even if the same stage later runs another one.
            return Delivery(session_id=row.session_id, launch_seq=launch.launch_seq,
                             line=f"{SKILL_STEP_LINE} (record {row.opened_seq})",
                             model=agent.pick.model, effort=agent.pick.effort)
        if not _ticket_line_due(db=db, row=row, item=item):
            return None
        # The sequence identifies this signed draft even if the same chat later signs off a revised draft.
        line = (f"The ticket draft is signed off (record {row.opened_seq}). Read sign_off with work_item_get "
                "and call linear_issue_create to show the ticket for approval.")
        return Delivery(session_id=row.session_id, launch_seq=launch.launch_seq, line=line,
                         model=agent.pick.model, effort=agent.pick.effort)


def _json_text(*, db: Session, document: ColumnElement) -> ColumnElement:
    """The JSON ``document`` read as text: a string's own characters, and any other value's JSON. SQLite reads it
    with ``json_extract`` at ``$``, and PostgreSQL with ``#>>`` at the empty path."""
    if on_postgresql(db):
        return document.op("#>>", return_type=sa.String)(sa.literal_column("'{}'::text[]"))
    return func.json_extract(document, "$")


def _ticket_line_due(*, db: Session, row: AskRow, item: WorkItem) -> bool:
    """Whether the signed draft ``row`` is the one whose Linear ticket ``item``'s Plan still has to preview."""
    if (row.session_id is None or item.state != "in_progress" or item.flow_step != "start_work"
            or current_flow_session(session=db, item=item) != row.session_id):
        return False
    signed = approved_start_draft(session=db, item=item, subject_session_id=row.session_id)
    return signed is not None and signed.ask_id == row.ask_id and linear_ticket_pending(session=db, item=item, signed=signed)


def line_due(*, db: Session, owner: str, session_id: str) -> bool:
    """Whether a line still goes to ``owner``'s Anton agent in ``session_id``, read in the caller's transaction."""
    for row in db.exec(select(AskRow).where(*_due(owner), AskRow.session_id == session_id)).all():
        if row.kind == "skill_stop":
            if skill_line_due(db=db, row=row):
                return True
            continue
        if row.work_item_id is None:
            continue
        try:
            item = get_work_item_in_transaction(session=db, owner_user_id=owner, work_item_id=row.work_item_id)
        except WorkItemNotFound:
            continue
        if _ticket_line_due(db=db, row=row, item=item) and not _can_never_go(db=db, row=row, item=item):
            return True
    return False


def _settle_saved(db_uri: str, owner: str, ask_id: str, delivery: Delivery) -> bool:
    with write_transaction(db_uri=db_uri) as db:
        ask = db.exec(select(AskRow).where(*_due(owner), AskRow.ask_id == ask_id, AskRow.session_id == delivery.session_id)).first()
        if ask is None:
            return True
        # ResponsesHandler preserves the exact string as the user message's JSON content.
        saved = db.exec(select(Message.id).where(
            Message.conversation_id == UUID(delivery.session_id), Message.role == Role.user,
            _json_text(db=db, document=col(Message.content)) == delivery.line,
        ).limit(1)).first()
        if saved is None:
            return False
        ask.go_used_at = datetime.now(UTC)
        db.add(ask)
        return True


def _retire(*, db_uri: str, owner: str, ask_id: str) -> None:
    """Mark a line that can never go used, so no later poll reads it again."""
    with write_transaction(db_uri=db_uri) as db:
        ask = db.exec(select(AskRow).where(*_due(owner), AskRow.ask_id == ask_id)).first()
        if ask is not None:
            ask.go_used_at = datetime.now(UTC)
            db.add(ask)


async def _start_turn(*, read: ReadDelivery, recipient: Delivery, starting: Callable[[], None] | None) -> RunHandle | None:
    """Start the chat's turn on the line, as the person's own send there would run. ``starting`` runs right before the
    turn. Raises ``_Changed`` when the recipient changed, or a send of the person's arrived, while the turn started."""
    from cowork.handlers.responses import ResponsesHandler

    async def confirm() -> None:
        if (await asyncio.to_thread(read) != recipient
                or registry.pending_start_count(conversation_id=recipient.session_id)):
            raise _Changed
        if starting is not None:
            await asyncio.to_thread(starting)

    # Deleting the chat during this send must win.
    handler = ResponsesHandler(principal=None, interactive=True, adopt_missing_conversation=False)
    handler.before_start = confirm
    stream = await handler.handle(ResponsesRequest(
        input=recipient.line, conversation=recipient.session_id, stream=True, harness="anton",
        model=recipient.model, reasoning_effort=recipient.effort, browser="off",
    ))
    if isinstance(stream, AsyncGenerator):
        await stream.aclose()
    return handler.last_run_handle


async def send_when_free(*, read: ReadDelivery, settle: Callable[[Delivery], bool],
                         agent_warmup: asyncio.Task | None, starting: Callable[[], None] | None = None) -> bool:
    """Send the line ``read`` returns once its chat is free. Every try reads it again, and stops when it returns none
    or ``settle`` finds the line already in the chat, since the turn it waited for may have created the ticket,
    stopped the agent or revised the draft. False when the chat stayed busy."""
    for _ in range(_MAX_TRIES):
        recipient = await asyncio.to_thread(read)
        if recipient is None or await asyncio.to_thread(settle, recipient):
            return True
        current = registry.get(recipient.session_id)
        if current is not None and current.is_answering:
            # wait() leaves the turn running when this delivery is cancelled.
            await asyncio.wait({current.task})
            continue
        if registry.pending_start_count(conversation_id=recipient.session_id):
            await asyncio.sleep(_RETRY_SECONDS)
            continue
        await wait_for_agent_runtime(agent_warmup)
        try:
            handle = await _start_turn(read=read, recipient=recipient, starting=starting)
        except (TurnInProgress, _Changed):
            await asyncio.sleep(_RETRY_SECONDS)
            continue
        if handle is not None and await handle.wait_for_saved_question():
            await asyncio.to_thread(settle, recipient)
        return True
    return False


async def _send(*, db_uri: str, owner: str, ask_id: str, agent_warmup: asyncio.Task | None) -> None:
    sent = await send_when_free(
        read=partial(_recipient, db_uri=db_uri, owner=owner, ask_id=ask_id),
        settle=partial(_settle_saved, db_uri, owner, ask_id), agent_warmup=agent_warmup,
    )
    if not sent:
        logger.warning("An Anton agent's chat stayed busy, so the line of its answered ask stays due",
                       extra={"ask_id": ask_id})


# The asks whose line a delivery holds now. The answer and the ready polls run on the server's single event loop, and
# a delivery keeps its ask here while it waits for the chat, so a poll meanwhile starts no second one.
_sending: set[tuple[str, str]] = set()


async def _deliver(*, db_uri: str, owner: str, ask_id: str, agent_warmup: asyncio.Task | None) -> None:
    key = db_uri, ask_id
    if key in _sending:
        return
    _sending.add(key)
    try:
        try:
            await _send(db_uri=db_uri, owner=owner, ask_id=ask_id, agent_warmup=agent_warmup)
        except _Gone:
            await asyncio.to_thread(_retire, db_uri=db_uri, owner=owner, ask_id=ask_id)
    except Exception as error:  # A failed turn leaves the line due for the next ready poll.
        logger.warning("Could not deliver the line of its answered ask to an Anton agent",
                       extra={"ask_id": ask_id, "error_type": type(error).__name__})
    finally:
        _sending.discard(key)


async def send_anton_ticket_lines(*, db_uri: str, owner: str, ask_id: str | None = None,
                                  agent_warmup: asyncio.Task | None = None) -> None:
    if not serves_desktop_store(db_uri=db_uri):
        return
    ids = [ask_id] if ask_id is not None else await asyncio.to_thread(_due_ids, db_uri=db_uri, owner=owner)
    # Side by side, since a line that waits for its busy chat would otherwise hold up every other chat's.
    await asyncio.gather(*(_deliver(db_uri=db_uri, owner=owner, ask_id=pending, agent_warmup=agent_warmup)
                           for pending in ids))
