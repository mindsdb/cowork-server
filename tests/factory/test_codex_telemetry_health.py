"""An unmatched hook starts a durable, per-launch warning even on a quiet Agents screen."""

import asyncio
from contextlib import suppress
from datetime import UTC, datetime, timedelta

from cowork.factory import codex_health
from cowork.factory.notifier import notifier_for
from cowork.factory.snapshot import _read_snapshot
from cowork.factory.write_path import write_transaction
from tests.factory.test_codex_hook_adapter import SESSION, launch


def _warning(*, db_uri: str, now: datetime) -> bool:
    state = _read_snapshot(db_uri=db_uri, now=now, owner_user_id="owner")
    return next(row.codex_telemetry_missing for row in state.sessions if row.session_id == SESSION)


async def test_first_unmatched_hook_warns_at_deadline_and_recovery_refreshes_the_snapshot(factory_home):
    db_uri = factory_home.db_uri
    seq = launch(factory_home)
    first = datetime.now(UTC)
    deadline = first + timedelta(seconds=30)
    async with notifier_for(db_uri=db_uri).subscribe() as wake:
        wake.take_state_change()
        for at in (first, first + timedelta(seconds=29)):
            with write_transaction(db_uri=db_uri) as session:
                codex_health.observe_hook(session=session, session_id=SESSION, launch_seq=seq, at=at)
        assert not _warning(db_uri=db_uri, now=deadline - timedelta(microseconds=1))
        assert _warning(db_uri=db_uri, now=deadline)
        codex_health.expire_due(db_uri=db_uri, now=deadline)
        assert await wake.wait(timeout=1)
        assert wake.take_state_change()
        wake.clear()
        with write_transaction(db_uri=db_uri) as session:
            codex_health.observe_match(session=session, session_id=SESSION, launch_seq=seq, at=deadline)
        assert await wake.wait(timeout=1)
        assert wake.take_state_change()
        assert not _warning(db_uri=db_uri, now=deadline)


def test_a_match_before_expiry_cancels_the_warning_and_old_launch_cannot_clear_a_new_gap(factory_home):
    db_uri = factory_home.db_uri
    seq = launch(factory_home)
    at = datetime.now(UTC)
    with write_transaction(db_uri=db_uri) as session:
        codex_health.observe_hook(session=session, session_id=SESSION, launch_seq=seq, at=at)
        codex_health.observe_match(session=session, session_id=SESSION, launch_seq=seq, at=at)
    assert not _warning(db_uri=db_uri, now=at + timedelta(minutes=1))
    with write_transaction(db_uri=db_uri) as session:
        codex_health.observe_hook(session=session, session_id=SESSION, launch_seq=seq, at=at)
        codex_health.observe_match(session=session, session_id=SESSION, launch_seq=seq - 1, at=at)
    assert _warning(db_uri=db_uri, now=at + timedelta(seconds=30))


async def test_quiet_watcher_publishes_the_warning_from_a_persisted_deadline(factory_home):
    uri = factory_home.db_uri
    seq = launch(factory_home)
    with write_transaction(db_uri=uri) as db:
        codex_health.observe_hook(session=db, session_id=SESSION, launch_seq=seq,
                                  at=datetime.now(UTC) - timedelta(seconds=31))
    async with notifier_for(db_uri=uri).subscribe() as wake:
        wake.take_state_change()
        wake.clear()
        watcher = asyncio.create_task(codex_health.watch_codex_measurements(db_uri=uri))
        try:
            assert await wake.wait(timeout=3)
            assert wake.take_state_change()
            assert _warning(db_uri=uri, now=datetime.now(UTC))
        finally:
            watcher.cancel()
            with suppress(asyncio.CancelledError):
                await watcher
