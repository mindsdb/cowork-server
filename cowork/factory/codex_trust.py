"""Report an open Codex process that has supplied no hook or authenticated telemetry for ten seconds."""

import asyncio
import logging
from datetime import UTC, datetime, timedelta

from sqlmodel import col, select

from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import SessionTrustPending
from cowork.factory.models import FactoryHostedTab, FactorySessionRow
from cowork.factory.notifier import notifier_for
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)
TRUST_TIMEOUT = timedelta(seconds=10)


def _quiet_processes():
    projection = col(FactorySessionRow.projection)
    return select(FactoryHostedTab).join(
        FactorySessionRow, col(FactorySessionRow.session_id) == FactoryHostedTab.tab_id,
    ).where(
        FactoryHostedTab.harness == "codex_tab", col(FactoryHostedTab.pid).is_not(None),
        col(FactoryHostedTab.closed_at).is_(None), FactoryHostedTab.launch_seq == projection["launch_seq"].as_integer(),
        projection["state"].as_string() == "starting", projection["watch_level"].as_string() == "none",
    )


def _next_deadline(*, db_uri: str) -> datetime | None:
    with read_transaction(db_uri=db_uri) as db:
        first = db.exec(_quiet_processes().order_by(FactoryHostedTab.opened_at).limit(1)).first()
        return first.opened_at + TRUST_TIMEOUT if first else None


def report_quiet_codex_tabs(*, db_uri: str, now: datetime) -> None:
    # Check again under the writer lock: a first hook or an exit may have beaten the timer.
    with write_transaction(db_uri=db_uri) as db:
        tabs = db.exec(_quiet_processes().where(FactoryHostedTab.opened_at <= now - TRUST_TIMEOUT)).all()
        for tab in tabs:
            append_in_transaction(session=db, event=SessionTrustPending(
                user_id=tab.user_id, project_id=tab.project_id, work_item_id=tab.work_item_id,
                session_id=tab.tab_id, harness="codex_tab", source="sidecar", at=tab.opened_at + TRUST_TIMEOUT,
                source_event_id=f"codex-trust:{tab.launch_seq}",
            ))
    if tabs:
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
