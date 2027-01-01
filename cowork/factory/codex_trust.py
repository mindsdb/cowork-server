"""Report an open Codex process that has supplied no hook or authenticated telemetry for ten seconds since its spawn.

Only a process that starts Codex with a start line, a go's first launch or Start again, or that runs Codex's trust
step, waits on a trust prompt when it stays quiet. A restore, Resume or Reopen runs ``codex resume`` with no start
line, and Codex 0.173.0 runs no hook there, not even SessionStart, until the user's first prompt, so its quiet says
nothing about a prompt. Desktop main runs the trust step in place of that resume while Codex doesn't trust Cowork's
hooks, and only its spawn record says so (``FactoryHostedTab.trust_step``).
"""

import asyncio
import logging
from datetime import UTC, datetime, timedelta

from sqlmodel import col, or_, select
from sqlmodel.sql.expression import SelectOfScalar

from cowork.factory.dialect import json_seq
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import SessionTrustPending
from cowork.factory.models import FactoryEventRow, FactoryHostedTab, FactorySessionRow
from cowork.factory.notifier import notifier_for
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)
TRUST_TIMEOUT = timedelta(seconds=10)


def _quiet_processes() -> SelectOfScalar[FactoryHostedTab]:
    projection = col(FactorySessionRow.projection)
    launch = col(FactoryEventRow.data)
    intent = launch["relaunch"].as_string()
    return select(FactoryHostedTab).join(
        FactorySessionRow, col(FactorySessionRow.session_id) == FactoryHostedTab.tab_id,
    ).join(FactoryEventRow, col(FactoryEventRow.seq) == FactoryHostedTab.launch_seq).where(
        FactoryHostedTab.harness == "codex_tab", col(FactoryHostedTab.pid).is_not(None),
        col(FactoryHostedTab.closed_at).is_(None), FactoryHostedTab.launch_seq == json_seq(projection["launch_seq"]),
        projection["state"].as_string() == "starting", projection["watch_level"].as_string() == "none",
        or_(intent.is_(None), intent == "start_again", launch["trust_step"].as_boolean().is_(True),
            col(FactoryHostedTab.trust_step).is_(True)),
    ).order_by(FactoryHostedTab.tab_id)


def _due_at(tab: FactoryHostedTab) -> datetime:
    """Ten seconds after the tab's process registered, or after its go check when that came later. A worktree's
    setup, or a held setup failure the user starts later, runs between the go check and the spawn and doesn't count."""
    return max(tab.opened_at, tab.spawned_at or tab.opened_at) + TRUST_TIMEOUT


def _next_deadline(*, db_uri: str) -> datetime | None:
    with read_transaction(db_uri=db_uri) as db:
        deadlines = [_due_at(tab) for tab in db.exec(_quiet_processes()).all()]
    return min(deadlines, default=None)


def report_quiet_codex_tabs(*, db_uri: str, now: datetime) -> None:
    # Check again under the writer lock: a first hook or an exit may have beaten the timer.
    with write_transaction(db_uri=db_uri) as db:
        due = [(tab, _due_at(tab)) for tab in db.exec(_quiet_processes()).all()]
        due = [(tab, at) for tab, at in due if at <= now]
        for tab, at in due:
            append_in_transaction(session=db, event=SessionTrustPending(
                user_id=tab.user_id, project_id=tab.project_id, work_item_id=tab.work_item_id,
                session_id=tab.tab_id, harness="codex_tab", source="sidecar", at=at,
                source_event_id=f"codex-trust:{tab.launch_seq}",
            ))
    if due:
        notifier_for(db_uri=db_uri).publish()


async def watch_codex_trust(*, db_uri: str) -> None:
    async with notifier_for(db_uri=db_uri).subscribe(deadlines=True) as wake:
        while True:
            wake.clear()
            try:
                due = await asyncio.to_thread(_next_deadline, db_uri=db_uri)
                now = datetime.now(UTC)
                if due is not None and due <= now:
                    await asyncio.to_thread(report_quiet_codex_tabs, db_uri=db_uri, now=now)
                else:
                    await wake.wait(timeout=(due - now).total_seconds() if due else 60.0)
            except Exception:
                logger.exception("Could not check Codex trust prompts")
                await asyncio.sleep(5)
