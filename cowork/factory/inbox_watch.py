"""The Inbox's timed work: reminders that come due, and the wait of an agent with no wait hook.

``watch_inbox`` runs in the sidecar's lifespan. Its first pass runs at start,
so a reminder whose time passed while Cowork was quit returns at the next
launch.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta

from sqlmodel import col, select

from cowork.factory import events
from cowork.factory.event_stream import append_event
from cowork.factory.inbox_new import release_due_reminders
from cowork.factory.inbox_view import in_view
from cowork.factory.models import FactorySessionRow, FactoryWorkItemRow
from cowork.factory.notifier import notifier_for
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)

#: How long an agent sits Idle with no input from the user before it waits for the user.
IDLE_WAIT = timedelta(seconds=60)
#: The harnesses with no wait hook of their own; Claude Code sends ``idle_prompt``.
SIDECAR_WAIT_HARNESSES = ("codex_engine", "codex_tab", "anton")
_PASS_SECONDS = 5


def release_due_work_items(*, db_uri: str, now: datetime | None = None) -> list[str]:
    """Bring back each work item whose reminder came due, marked New; an idle store takes one indexed read."""
    at = now or datetime.now(UTC)
    with read_transaction(db_uri=db_uri) as session:
        due = session.exec(select(FactoryWorkItemRow.id).where(
            col(FactoryWorkItemRow.snoozed_until).is_not(None), col(FactoryWorkItemRow.snoozed_until) <= at,
        ).limit(1)).first()
    if due is None:
        return []
    with write_transaction(db_uri=db_uri) as session:
        released = release_due_reminders(session=session, now=at)
    if released:
        notifier_for(db_uri=db_uri).publish()
    return released


def idle_wait_source_id(*, session_id: str, state_since: str) -> str:
    """One wait per Idle stretch: leaving Idle moves ``state_since``, and the next stretch waits again."""
    return f"idle:{session_id}:{state_since}"


def emit_idle_waits(*, db_uri: str, now: datetime | None = None) -> int:
    """Emit ``waiting.user`` once for each agent without a wait hook that sat Idle for ``IDLE_WAIT``."""
    at = now or datetime.now(UTC)
    with read_transaction(db_uri=db_uri) as session:
        rows = session.exec(select(FactorySessionRow).where(
            col(FactorySessionRow.projection)["harness"].as_string().in_(SIDECAR_WAIT_HARNESSES),
            col(FactorySessionRow.projection)["state"].as_string() == "idle",
        )).all()
        waits = [
            (row.user_id, row.project_id, row.session_id, row.projection) for row in rows
            if (since := row.projection.get("state_since")) is not None and datetime.fromisoformat(since) <= at - IDLE_WAIT
        ]
    stored = 0
    for user_id, project_id, session_id, projection in waits:
        result = append_event(db_uri=db_uri, event=events.WaitingUser(
            user_id=user_id, project_id=project_id, session_id=session_id, harness=projection["harness"],
            work_item_id=projection.get("work_item_id"), source="sidecar",
            source_event_id=idle_wait_source_id(session_id=session_id, state_since=projection["state_since"]),
            data=events.WaitingUserData(marked_new=not in_view(session_id=session_id)),
        ))
        stored += result.stored
    return stored


async def watch_inbox(*, db_uri: str) -> None:
    # Read the wall clock after each wait, so an OS sleep or a clock change strands no reminder.
    while True:
        for step in (release_due_work_items, emit_idle_waits):
            try:
                await asyncio.to_thread(step, db_uri=db_uri)
            except Exception:
                logger.exception("The Inbox's timed pass failed at %s", step.__name__)
        await asyncio.sleep(_PASS_SECONDS)
