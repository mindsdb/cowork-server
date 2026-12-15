"""Each handled hook's handling time, kept in ``factory_hook_timings`` after the hook's answer."""

import asyncio
import logging
import threading
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from alembic import command
from sqlalchemy import inspect
from sqlmodel import select

from cowork import capability_tokens
from cowork.factory import hook_timings, hooks, lineage, write_path
from cowork.factory.connection_rules import migration_engine
from cowork.factory.credentials import HOOK_TOKEN_HEADER, HOOKS_PATH
from cowork.factory.hook_timings import HookTimingWriter, percentile
from cowork.factory.hooks import HookTiming
from cowork.factory.models import FactoryHookTimingRow
from cowork.factory.write_path import read_transaction

REVISION = "dd04e91744fa"
PREVIOUS = "db28220a71ff"
AT = datetime(2026, 12, 15, 9, 30, tzinfo=UTC)


@pytest.fixture
def token(factory_home):
    scope = capability_tokens.SessionScope(
        db_uri=factory_home.db_uri, user_id="user", project_id="project", work_item_id="work",
        harness="claude_code", flow_agent="build", launch_mode="own_login",
    )
    issued = capability_tokens.mint(purpose="hooks", session_id="first", scope=scope)
    yield issued
    capability_tokens.revoke(token=issued)


def _stored(*, store) -> list[tuple[datetime, str, float]]:
    with read_transaction(db_uri=store.db_uri) as session:
        rows = session.exec(select(FactoryHookTimingRow).order_by(FactoryHookTimingRow.id)).all()
    return [(row.received_at, row.kind, row.handling_ms) for row in rows]


async def test_a_handled_hook_writes_one_row_after_its_answer(factory_home, token, monkeypatch):
    gate = threading.Event()
    write = hook_timings.write_hook_timings

    def gated(**arguments):
        gate.wait(timeout=10)
        write(**arguments)

    monkeypatch.setattr(hook_timings, "write_hook_timings", gated)
    monkeypatch.setattr(hook_timings, "FLUSH_DELAY_SECONDS", 0)
    receiver = hooks.HookReceiver(timing_writer=HookTimingWriter(db_uri=factory_home.db_uri))
    transport = httpx.ASGITransport(app=hooks.create_hook_app(db_uri=factory_home.db_uri, receiver=receiver))
    async with httpx.AsyncClient(base_url="http://local", transport=transport,
                                 headers={HOOK_TOKEN_HEADER: token}) as client:
        # The gate holds the write longer than this wait, so an answer that waited for it fails here.
        async with asyncio.timeout(5):
            response = await client.post(HOOKS_PATH, json={
                "session_id": "claude-conversation", "hook_event_name": "UserPromptSubmit", "prompt": "private words",
            })

    # The hook is answered while its row's write still waits.
    assert (response.status_code, response.json()) == (200, {})
    assert _stored(store=factory_home) == []
    gate.set()
    await receiver.stop_timings()

    timing, = receiver.timings
    assert _stored(store=factory_home) == [(timing.received_at, "UserPromptSubmit", timing.handling_ms)]
    columns = {column for (_, column, *_) in factory_home.rows(sql="PRAGMA table_info('factory_hook_timings')")}
    assert columns == {"id", "received_at", "kind", "handling_ms"}
    assert not any("private words" in str(row) for row in factory_home.rows(sql="SELECT * FROM factory_hook_timings"))


async def test_a_full_queue_or_a_stopped_writer_drops_the_sample_without_raising(factory_home):
    writer = HookTimingWriter(db_uri=factory_home.db_uri, max_queued=1)
    writer.record(HookTiming(AT, "PostToolUse", 1.0))
    writer.record(HookTiming(AT, "PostToolUse", 2.0))
    assert writer.dropped == 1

    await writer.stop()
    writer.record(HookTiming(AT, "Stop", 3.0))

    assert writer.dropped == 2
    assert _stored(store=factory_home) == [(AT, "PostToolUse", 1.0)]


async def test_a_failed_write_is_logged_and_the_next_batch_still_writes(factory_home, monkeypatch, caplog):
    write = hook_timings.write_hook_timings
    calls = []

    def fails_once(**arguments):
        calls.append(arguments["timings"])
        if len(calls) == 1:
            raise RuntimeError("disk full")
        write(**arguments)

    monkeypatch.setattr(hook_timings, "write_hook_timings", fails_once)
    monkeypatch.setattr(hook_timings, "FLUSH_DELAY_SECONDS", 0)
    writer = HookTimingWriter(db_uri=factory_home.db_uri)
    with caplog.at_level(logging.ERROR, logger=hook_timings.__name__):
        writer.record(HookTiming(AT, "PostToolUse", 1.0))
        async with asyncio.timeout(5):
            while not calls:
                await asyncio.sleep(0.01)
        writer.record(HookTiming(AT, "Stop", 2.0))
        await writer.stop()

    assert len(calls) == 2
    assert "factory_hook_timings_write_failed" in caplog.text
    assert _stored(store=factory_home) == [(AT, "Stop", 2.0)]


async def test_the_rows_outlive_a_restart(factory_home):
    first = HookTimingWriter(db_uri=factory_home.db_uri)
    first.record(HookTiming(AT, "SessionStart", 4.5))
    first.record(HookTiming(AT + timedelta(seconds=1), "PostToolUse", 0.25))
    await first.stop()
    before = _stored(store=factory_home)

    # The process closes its connections, and the next start runs the lineage
    # again and makes a new writer on the same store.
    write_path.dispose_engines()
    lineage.run_factory_migrations(db_uri=factory_home.db_uri)
    second = HookTimingWriter(db_uri=factory_home.db_uri)
    second.record(HookTiming(AT + timedelta(days=1), "Stop", 1.0))
    await second.stop()

    assert before == [(AT, "SessionStart", 4.5), (AT + timedelta(seconds=1), "PostToolUse", 0.25)]
    assert _stored(store=factory_home) == [*before, (AT + timedelta(days=1), "Stop", 1.0)]


def test_the_revision_follows_the_previous_head():
    assert lineage.factory_script().get_revision(REVISION).down_revision == PREVIOUS


@pytest.mark.usefixtures("empty_factory_database")
def test_the_upgrade_creates_the_table_and_the_downgrade_drops_it(factory_home):
    engine = migration_engine(db_uri=factory_home.db_uri)

    def table() -> tuple[set[str], dict[str, list[str]]] | None:
        with engine.connect() as connection:
            found = inspect(connection)
            if "factory_hook_timings" not in found.get_table_names():
                return None
            return ({column["name"] for column in found.get_columns("factory_hook_timings")},
                    {index["name"]: index["column_names"] for index in found.get_indexes("factory_hook_timings")})

    try:
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        assert table() == (
            {"id", "received_at", "kind", "handling_ms"},
            {"ix_factory_hook_timings_received_at": ["received_at"]},
        )

        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, PREVIOUS)
        assert table() is None

        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        assert table() is not None
    finally:
        engine.dispose()


def test_percentile_interpolates_between_the_closest_ranks():
    assert percentile([4.0], 95) == 4.0
    assert percentile([3.0, 1.0, 2.0, 4.0], 50) == 2.5
    assert percentile(list(range(1, 101)), 95) == pytest.approx(95.05)
    assert percentile([1.0, 2.0], 0) == 1.0 and percentile([1.0, 2.0], 100) == 2.0
    with pytest.raises(ValueError):
        percentile([], 50)
