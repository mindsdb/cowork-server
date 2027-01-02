"""The Inbox's timed work: reminders that come due, and the wait of an agent with no wait hook.

``watch_inbox`` runs in the sidecar's lifespan. Its first pass runs at start,
so a reminder whose time passed while Cowork was quit returns at the next
launch.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta

from sqlalchemy import and_, or_
from sqlmodel import col, select

from cowork.factory import events
from cowork.factory.event_stream import append_event
from cowork.factory.inbox_new import release_due_reminders
from cowork.factory.inbox_view import in_view
from cowork.factory.models import FactoryEventRow, FactorySessionRow, FactoryWorkItemRow
from cowork.factory.notifier import notifier_for
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)

#: How long an agent sits Idle with no input from the user before it waits for the user.
IDLE_WAIT = timedelta(seconds=60)
#: The harnesses with no wait hook of their own. Claude Code sends ``idle_prompt``, which isn't certain to come, so the
#: watch also emits the wait of a Claude Code agent whose reply ended on a question (``reply_waits``). That wait never
#: marks New, which stays the hook's.
SIDECAR_WAIT_HARNESSES = ("codex_engine", "codex_tab", "anton")
_PASS_SECONDS = 5


def release_due_work_items(*, db_uri: str, now: datetime | None = None) -> list[str]:
    """Bring back each work item whose reminder came due, marked New. A pass with nothing due takes one read and
    no write; ``snoozed_until`` has no index, so the read scans the work items."""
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
    """Emit ``waiting.user`` once for each agent without a wait hook, or that asked in its reply, that sat Idle for
    ``IDLE_WAIT``. A wait already stored for the agent's Idle stretch is skipped in the read, so an agent that stays
    Idle costs no write."""
    at = now or datetime.now(UTC)
    with read_transaction(db_uri=db_uri) as session:
        rows = session.exec(select(FactorySessionRow).where(
            col(FactorySessionRow.projection)["state"].as_string() == "idle",
            or_(
                col(FactorySessionRow.projection)["harness"].as_string().in_(SIDECAR_WAIT_HARNESSES),
                and_(col(FactorySessionRow.projection)["reply_question"]["text"].as_string().is_not(None),
                     col(FactorySessionRow.projection)["reply_waits_since"].as_string().is_(None)),
            ),
        )).all()
        waits = {
            idle_wait_source_id(session_id=row.session_id, state_since=since): row for row in rows
            if (since := row.projection.get("state_since")) is not None and datetime.fromisoformat(since) <= at - IDLE_WAIT
        }
        # The event stream's dedupe key: (source, session_id, source_event_id).
        waited = set(session.exec(select(FactoryEventRow.source_event_id).where(
            FactoryEventRow.source == "sidecar",
            col(FactoryEventRow.session_id).in_([row.session_id for row in waits.values()]),
            col(FactoryEventRow.source_event_id).in_(list(waits)),
        )).all()) if waits else set()
        new_waits = [
            events.WaitingUser(
                user_id=row.user_id, project_id=row.project_id, session_id=row.session_id,
                harness=row.projection["harness"], work_item_id=row.projection.get("work_item_id"), source="sidecar",
                source_event_id=source_id, data=events.WaitingUserData(
                    marked_new=row.projection["harness"] in SIDECAR_WAIT_HARNESSES and not in_view(session_id=row.session_id),
                ),
            )
            for source_id, row in waits.items() if source_id not in waited
        ]
    return sum(append_event(db_uri=db_uri, event=event).stored for event in new_waits)


async def watch_inbox(*, db_uri: str) -> None:
    # Read the wall clock after each wait, so an OS sleep or a clock change strands no reminder.
    while True:
        for step in (release_due_work_items, emit_idle_waits):
            try:
                await asyncio.to_thread(step, db_uri=db_uri)
            except Exception:
                logger.exception("The Inbox's timed pass failed at %s", step.__name__)
        await asyncio.sleep(_PASS_SECONDS)
