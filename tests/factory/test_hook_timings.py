"""Each handled hook's handling time, kept in ``factory_hook_timings`` off the hook's response path."""

import asyncio
import logging
import threading
import time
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
from cowork.factory.hook_timings import HookTimingWriter
from cowork.factory.hooks import HookTiming
from cowork.factory.models import FactoryHookTimingRow
from cowork.factory.organization_schema import ORGANIZATION_COLUMN
from cowork.factory.usage_summary import (
    SummaryVersions,
    UsageSummary,
    hook_times_query,
    percentile,
    read_usage_summary,
)
from cowork.factory.work_item_cost import read_cost_lines
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_factory_lineage import LIBRARY_FOLDER_ROLLBACK

REVISION = "dd04e91744fa"
PREVIOUS = "db28220a71ff"
#: The revision that gives each row its owner and harness, and the join it follows.
OWNERS = "9bf248d8e84c"
OWNERS_PREVIOUS = "5aa32511ba41"
#: 04:30 on 15 December in New York.
AT = datetime(2026, 12, 15, 9, 30, tzinfo=UTC)
USER = "user"
VERSIONS = SummaryVersions(
    server=None, server_commit=None, api_digest="0123456789ab", api_markers=[], anton=None, app=None, claude=None,
    codex=None,
)
STOP = {"session_id": "claude-conversation", "hook_event_name": "Stop"}


@pytest.fixture
def token(factory_home):
    scope = capability_tokens.SessionScope(
        db_uri=factory_home.db_uri, user_id=USER, project_id="project", work_item_id="work",
        harness="claude_code", flow_agent="build", launch_mode="own_login",
    )
    issued = capability_tokens.mint(purpose="hooks", session_id="first", scope=scope)
    yield issued
    capability_tokens.revoke(token=issued)


@pytest.fixture
def local_zone(monkeypatch):
    """The sidecar's zone: New York, where AT is 04:30 on 15 December."""
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def _timing(at: datetime, kind: str, handling_ms: float) -> HookTiming:
    return HookTiming(received_at=at, user_id=USER, harness="claude_code", kind=kind, handling_ms=handling_ms)


def _stored(*, store) -> list[tuple[datetime, str, str, str, float]]:
    with read_transaction(db_uri=store.db_uri) as session:
        rows = session.exec(select(FactoryHookTimingRow).order_by(FactoryHookTimingRow.id)).all()
    return [(row.received_at, row.user_id, row.harness, row.kind, row.handling_ms) for row in rows]


def _received_at(monkeypatch, at: datetime) -> None:
    """The hook app receives each later hook at ``at``."""

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return at

    monkeypatch.setattr(hooks, "datetime", Clock)


async def _run_the_production_app(*, db_uri: str, token: str, keep_timings: bool, posts: int) -> None:
    """Post ``posts`` Stop hooks to the app ``start_hook_listener`` builds, with its real store, and then stop
    its timings as the lifespan's shutdown does."""
    app = hooks.create_hook_app(db_uri=db_uri, keep_timings=keep_timings)
    async with httpx.AsyncClient(base_url="http://local", transport=httpx.ASGITransport(app=app),
                                 headers={HOOK_TOKEN_HEADER: token}) as client:
        for _ in range(posts):
            response = await client.post(HOOKS_PATH, json=STOP)
            assert (response.status_code, response.json()) == (200, {})
    await app.state.hook_receiver.stop_timings()


def _summary(store, *, now: datetime) -> UsageSummary:
    with read_transaction(db_uri=store.db_uri) as session:
        return read_usage_summary(session=session, user_id=USER, now=now, versions=VERSIONS,
                                  cost_lines=read_cost_lines(session=session, owner_user_id=USER))


async def test_a_handled_hook_is_answered_before_its_row_is_written(factory_home, token, monkeypatch):
    gate = threading.Event()
    write = hook_timings.write_hook_timings

    def gated(**arguments):
        gate.wait(timeout=10)
        write(**arguments)

    monkeypatch.setattr(hook_timings, "write_hook_timings", gated)
    monkeypatch.setattr(hook_timings, "FLUSH_DELAY_SECONDS", 0)
    receiver = hooks.HookReceiver(timing_writer=HookTimingWriter(db_uri=factory_home.db_uri))
    transport = httpx.ASGITransport(app=hooks.create_hook_app(db_uri=factory_home.db_uri, receiver=receiver))
    before = datetime.now(UTC)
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

    (received_at, user_id, harness, kind, handling_ms), = _stored(store=factory_home)
    assert before <= received_at <= datetime.now(UTC)
    assert (user_id, harness, kind) == (USER, "claude_code", "UserPromptSubmit")
    assert handling_ms >= 0
    # SQLAlchemy's inspector reads the table's columns on either database, where PRAGMA table_info is SQLite's own.
    with read_transaction(db_uri=factory_home.db_uri) as session:
        columns = {column["name"] for column in inspect(session.connection()).get_columns("factory_hook_timings")}
    # Only PostgreSQL's rows name their organization.
    assert columns - {ORGANIZATION_COLUMN} == {"id", "received_at", "user_id", "harness", "kind", "handling_ms"}
    assert not any("private words" in str(row) for row in factory_home.rows(sql="SELECT * FROM factory_hook_timings"))


async def test_a_full_queue_or_a_stopped_writer_drops_the_sample_without_raising(factory_home):
    writer = HookTimingWriter(db_uri=factory_home.db_uri, max_queued=1)
    writer.record(_timing(AT, "PostToolUse", 1.0))
    writer.record(_timing(AT, "PostToolUse", 2.0))
    assert writer.dropped == 1

    await writer.stop()
    writer.record(_timing(AT, "Stop", 3.0))

    assert writer.dropped == 2
    assert _stored(store=factory_home) == [(AT, USER, "claude_code", "PostToolUse", 1.0)]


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
        writer.record(_timing(AT, "PostToolUse", 1.0))
        async with asyncio.timeout(5):
            while not calls:
                await asyncio.sleep(0.01)
        writer.record(_timing(AT, "Stop", 2.0))
        await writer.stop()

    assert len(calls) == 2
    assert "factory_hook_timings_write_failed" in caplog.text
    assert _stored(store=factory_home) == [(AT, USER, "claude_code", "Stop", 2.0)]


@pytest.mark.usefixtures("local_zone")
async def test_the_times_outlive_a_restart_and_the_next_days_summary_holds_them_unchanged(
    factory_home, token, monkeypatch,
):
    """AC6 through the production wiring: the app ``start_hook_listener`` builds on a factory store keeps each
    hook's time, the lifespan's shutdown writes what is queued, and after a restart on the next local day the
    summary still holds the first day's count, p50 and p95."""
    _received_at(monkeypatch, AT)
    await _run_the_production_app(db_uri=factory_home.db_uri, token=token, keep_timings=True, posts=3)
    first_day, = _summary(factory_home, now=AT + timedelta(hours=1)).days

    # The process closes its connections, and the next start runs the lineage again and builds a new app.
    write_path.dispose_engines()
    lineage.run_factory_migrations(db_uri=factory_home.db_uri)
    _received_at(monkeypatch, AT + timedelta(days=1))
    await _run_the_production_app(db_uri=factory_home.db_uri, token=token, keep_timings=True, posts=1)
    summary = _summary(factory_home, now=AT + timedelta(days=1, hours=1))

    stored = [handling_ms for (at, *_, handling_ms) in _stored(store=factory_home) if at == AT]
    times = first_day.hook_times["claude_code"]["Stop"]
    assert (times.hooks, times.p50_ms, times.p95_ms) == (3, percentile(stored, 50), percentile(stored, 95))
    assert [day.date.isoformat() for day in summary.days] == ["2026-12-15", "2026-12-16"]
    assert summary.days[0].hook_times == first_day.hook_times
    assert summary.days[1].hook_times["claude_code"]["Stop"].hooks == 1


async def test_the_app_without_kept_timings_writes_no_row(factory_home, token):
    await _run_the_production_app(db_uri=factory_home.db_uri, token=token, keep_timings=False, posts=1)

    assert _stored(store=factory_home) == []


@pytest.mark.sqlite_only
def test_the_summarys_hook_read_finds_the_owners_rows_through_their_index(factory_home):
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.connect() as connection:
            sql = str(hook_times_query(user_id=USER).compile(connection, compile_kwargs={"literal_binds": True}))
            plan = [detail for *_, detail in connection.exec_driver_sql("EXPLAIN QUERY PLAN " + sql).all()]
    finally:
        engine.dispose()

    assert any(
        "USING INDEX ix_factory_hook_timings_user_received_at (user_id=?)" in detail for detail in plan
    ), plan


def test_the_revision_follows_the_previous_head():
    assert lineage.factory_script().get_revision(REVISION).down_revision == PREVIOUS


def test_the_owners_revision_follows_the_join():
    assert lineage.factory_script().get_revision(OWNERS).down_revision == OWNERS_PREVIOUS


@pytest.mark.usefixtures("empty_factory_database")
def test_each_upgrade_and_downgrade_shapes_the_table_and_keeps_only_owned_rows(factory_home):
    """The owners' upgrade deletes the rows that name no owner, its downgrade keeps the rows without their
    owner and harness, and the downgrade to the join before the hook timings drops the table, as FACTORY.md's
    rollbacks say."""
    engine = migration_engine(db_uri=factory_home.db_uri)
    head_shape = (
        {"id", "received_at", "user_id", "harness", "kind", "handling_ms"},
        {"ix_factory_hook_timings_user_received_at": ["user_id", "received_at"]},
    )
    unowned_shape = (
        {"id", "received_at", "kind", "handling_ms"},
        {"ix_factory_hook_timings_received_at": ["received_at"]},
    )

    def table() -> tuple[set[str], dict[str, list[str]]] | None:
        with engine.connect() as connection:
            found = inspect(connection)
            if "factory_hook_timings" not in found.get_table_names():
                return None
            return ({column["name"] for column in found.get_columns("factory_hook_timings")},
                    {index["name"]: index["column_names"] for index in found.get_indexes("factory_hook_timings")})

    def downgrade(target: str) -> None:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, target)

    def rows() -> list[tuple]:
        return factory_home.rows(sql="SELECT kind, handling_ms FROM factory_hook_timings ORDER BY id")

    try:
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        assert table() == head_shape

        downgrade(OWNERS_PREVIOUS)
        assert table() == unowned_shape
        with engine.begin() as connection:
            connection.exec_driver_sql(
                "INSERT INTO factory_hook_timings (received_at, kind, handling_ms) VALUES ('2026-12-15 09:30:00', "
                "'Stop', 1.5)"
            )
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        assert table() == head_shape
        # A row that names no owner can't be counted in any account's summary, so it goes.
        assert rows() == []

        with write_transaction(db_uri=factory_home.db_uri) as session:
            session.add(FactoryHookTimingRow(received_at=AT, user_id=USER, harness="codex_tab", kind="Stop",
                                             handling_ms=2.5))
        write_path.dispose_engines()
        downgrade(OWNERS_PREVIOUS)
        assert table() == unowned_shape
        assert rows() == [("Stop", 2.5)]

        # A project's own Library folder rolls back too, as FACTORY.md says: its joins build on the base's heads, which
        # descend from the usage summary's revision, so these downgrades drop those joins and alone would leave its
        # revision bd938e5909bb as a head.
        downgrade(LIBRARY_FOLDER_ROLLBACK)
        downgrade(PREVIOUS)
        assert table() is None
        assert factory_home.rows(sql="SELECT version_num FROM alembic_version_factory") == [(PREVIOUS,)]

        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        assert table() == head_shape
    finally:
        engine.dispose()


def test_percentile_interpolates_between_the_closest_ranks():
    assert percentile([4.0], 95) == 4.0
    assert percentile([3.0, 1.0, 2.0, 4.0], 50) == 2.5
    assert percentile(list(range(1, 101)), 95) == pytest.approx(95.05)
    assert percentile([1.0, 2.0], 0) == 1.0 and percentile([1.0, 2.0], 100) == 2.0
    with pytest.raises(ValueError):
        percentile([], 50)
