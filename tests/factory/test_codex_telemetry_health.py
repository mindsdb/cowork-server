"""An unmatched hook starts a durable, per-launch warning even on a quiet Agents screen."""

import asyncio
from contextlib import suppress
from datetime import UTC, datetime, timedelta

import sqlalchemy as sa
from alembic import command

from cowork.factory import codex_health, lineage, write_path
from cowork.factory.connection_rules import migration_engine
from cowork.factory.models import FactoryCodexTelemetryGap
from cowork.factory.notifier import notifier_for
from cowork.factory.snapshot import _read_snapshot
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_codex_hook_adapter import SESSION, launch

#: The revision that keeps a fired gap's moment, and the join it follows.
GAP_MOMENTS = "9bf248d8e84c"
GAP_MOMENTS_PREVIOUS = "5aa32511ba41"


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


def test_a_fired_gap_keeps_the_moment_its_warning_began(factory_home):
    db_uri = factory_home.db_uri
    seq = launch(factory_home)
    first = datetime.now(UTC)
    deadline = first + timedelta(seconds=30)
    with write_transaction(db_uri=db_uri) as session:
        codex_health.observe_hook(session=session, session_id=SESSION, launch_seq=seq, at=first)
    codex_health.expire_due(db_uri=db_uri, now=deadline + timedelta(minutes=5))

    with read_transaction(db_uri=db_uri) as session:
        gap = session.get(FactoryCodexTelemetryGap, SESSION)
    assert (gap.due_at, gap.fired) == (deadline, True)
    assert not codex_health.gap_expired(gap, launch_seq=seq, now=deadline - timedelta(microseconds=1))
    assert codex_health.gap_expired(gap, launch_seq=seq, now=deadline)
    # A fired gap sets no deadline for the watcher, which would otherwise wake at once forever.
    assert codex_health._next_deadline(db_uri=db_uri) is None


def test_a_schema_built_from_the_models_defaults_fired_as_the_revision_does(factory_home):
    """A row written without ``fired``, as a raw fixture or a later revision's copy writes it, reads unfired on a
    schema built from the models as on a migrated store."""
    lineage.run_factory_migrations(db_uri=factory_home.db_uri)
    built = sa.create_engine("sqlite://")
    FactoryCodexTelemetryGap.__table__.create(built)
    with built.connect() as connection:
        columns = connection.exec_driver_sql("PRAGMA table_info('factory_codex_telemetry_gaps')").all()

    migrated = factory_home.rows(sql="PRAGMA table_info('factory_codex_telemetry_gaps')")
    assert [(name, default) for (_, name, _, _, default, _) in columns if name == "fired"] == [
        (name, default) for (_, name, _, _, default, _) in migrated if name == "fired"
    ] == [("fired", "0")]


def test_the_revision_dates_a_gap_that_fired_before_it_at_the_upgrade_and_its_downgrade_empties_it(factory_home):
    """Before the revision, a fired gap kept no moment (``due_at`` NULL), so the upgrade dates it at the upgrade,
    and a gap still due keeps its deadline and stays unfired."""
    engine = migration_engine(db_uri=factory_home.db_uri)
    seq = launch(factory_home)

    def downgrade() -> None:
        write_path.dispose_engines()
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, GAP_MOMENTS_PREVIOUS)

    def gap() -> FactoryCodexTelemetryGap:
        with read_transaction(db_uri=factory_home.db_uri) as session:
            return session.get(FactoryCodexTelemetryGap, SESSION)

    try:
        downgrade()
        with engine.begin() as connection:
            connection.exec_driver_sql(
                "INSERT INTO factory_codex_telemetry_gaps (session_id, launch_seq, due_at) VALUES (?, ?, NULL)",
                (SESSION, seq),
            )
        before = datetime.now(UTC)
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        fired = gap()
        assert fired.fired and before <= fired.due_at <= datetime.now(UTC)

        due = datetime(2026, 12, 15, 9, 30, tzinfo=UTC)
        with write_transaction(db_uri=factory_home.db_uri) as session:
            row = session.get(FactoryCodexTelemetryGap, SESSION)
            row.due_at, row.fired = due, False
        downgrade()
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        assert (gap().due_at, gap().fired) == (due, False)

        with write_transaction(db_uri=factory_home.db_uri) as session:
            session.get(FactoryCodexTelemetryGap, SESSION).fired = True
        downgrade()
        assert factory_home.rows(sql="SELECT session_id, due_at FROM factory_codex_telemetry_gaps") == [
            (SESSION, None),
        ]
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
    finally:
        engine.dispose()
