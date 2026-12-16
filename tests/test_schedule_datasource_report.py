"""A scheduled run names the database connections it lost since its last run.

Each run records what its turn was granted. The producer's own datasource step
runs inside each turn here, against a scripted auth listing, and leaves its
answer on the turn's handle as it does on a real turn; the scheduler reads it.
A run whose turn never learned what it may use names nothing, and the next run
compares with the last run that did.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from cowork import scheduler
from cowork.models.schedule import ScheduleRun
from cowork.schemas.schedules import DEFAULT_MODEL_SENTINEL, ScheduleRunResponse
from cowork.services.product_permissions import ProductPermissionUnavailable
from cowork.services.schedules import ScheduleRunService, ScheduleService
from cowork.turnqueue import producer as prod
from tests.test_schedule_model_fallback import (  # noqa: F401  (fixtures)
    _fresh_scheduler,
    _run_due_slot,
    _runs,
    _scoped,
)
from tests.turnqueue.test_producer import _echo


def _verified(connection_id, name, *, shared=False):
    return {"id": connection_id, "connector_id": "postgres", "name": name, "status": "verified",
            "credential_version": 1, "editable": not shared}


@pytest.fixture
def schedule_id():
    from datetime import datetime, timedelta, timezone
    from uuid import uuid4

    from cowork.services.projects import GENERAL_PROJECT_ID

    slot = (datetime.now(timezone.utc) - timedelta(minutes=1)).replace(microsecond=0)
    session, scoped = _scoped()
    try:
        created = ScheduleService(scoped).create_schedule(
            title=f"report {uuid4()}", prompt="refresh the numbers", cadence="daily", next_run_at=slot,
            model=DEFAULT_MODEL_SENTINEL, timezone="UTC", project_id=GENERAL_PROJECT_ID, enabled=True,
        ).id
    finally:
        session.close()
    yield created
    session, scoped = _scoped()
    try:
        ScheduleService(scoped).delete_schedule(created)
    finally:
        session.close()


@pytest.fixture
def turns(monkeypatch):
    """Each turn runs the producer's datasource step against the next scripted
    listing (a list, or an exception for auth not answering), then completes."""
    import cowork.handlers.responses as responses_mod

    listings: list = []
    handles: dict[str, SimpleNamespace] = {}

    class Handler:
        def __init__(self, **_):
            pass

        async def handle(self, request):
            conversation_id = str(request.conversation)
            handles[conversation_id] = SimpleNamespace(datasource_grants=None)
            listing = listings.pop(0)
            listed = listing if isinstance(listing, list) else []
            monkeypatch.setattr(prod, "list_verified_datasource_connections", AsyncMock(
                side_effect=listing if isinstance(listing, BaseException) else None, return_value=listed,
            ))
            monkeypatch.setattr(prod, "register_datasource_grants", AsyncMock(
                return_value=_echo([(c["id"], 1) for c in listed], turn_key_id="mdb_prefix"),
            ))
            monkeypatch.setenv("COWORK_TURN_DATASOURCE_ENABLED", "true")
            from cowork.common.settings.app_settings import TurnQueueSettings

            await prod._mint_datasource_block(
                org_id="o1", user_id="u1", correlation_id="r", turn_key_id="mdb_prefix", disabled=None,
                settings=TurnQueueSettings(), conversation_id=conversation_id,
            )

            async def stream():
                if False:
                    yield

            return stream()

    async def evidence(_conversation_id):
        return scheduler._TurnEvidence(reason="completed", acted=True)

    monkeypatch.setattr(responses_mod, "ResponsesHandler", Handler)
    monkeypatch.setattr(scheduler, "_turn_evidence", evidence)
    monkeypatch.setattr(scheduler.registry, "get", lambda conversation_id: handles.get(conversation_id))
    monkeypatch.setattr(prod.stream_registry, "get", lambda conversation_id: handles.get(conversation_id))
    return listings


async def _run_now(schedule_id):
    """Run the task once more, as Run now does, and return its run record."""
    await scheduler.execute_schedule(schedule_id, slot_at=None)
    return _runs(schedule_id)[-1]


async def test_a_run_names_a_connection_lost_since_the_last_run(schedule_id, turns):
    turns.extend([[_verified(69, "Sales warehouse", shared=True), _verified(80, "Mine")], [_verified(80, "Mine")]])

    await _run_due_slot(schedule_id)
    second = await _run_now(schedule_id)

    first = _runs(schedule_id)[0]
    assert first.datasource_grants == [{"id": 69, "name": "Sales warehouse"}, {"id": 80, "name": "Mine"}]
    assert first.datasource_lost == []
    assert second.datasource_lost == [{"id": 69, "name": "Sales warehouse"}]
    assert ScheduleRunResponse.model_validate(second, from_attributes=True).datasource_lost == [
        {"id": 69, "name": "Sales warehouse"}
    ]


async def test_member_sharing_turned_off_names_the_only_connection_the_task_used(schedule_id, turns):
    """The person's listing answers, empty: a known set, so the shared connection is named."""
    turns.extend([[_verified(69, "Sales warehouse", shared=True)], []])

    await _run_due_slot(schedule_id)
    second = await _run_now(schedule_id)

    assert second.datasource_grants == []
    assert second.datasource_lost == [{"id": 69, "name": "Sales warehouse"}]


async def test_an_auth_outage_names_nothing_and_the_next_run_compares_with_the_last_known(schedule_id, turns):
    turns.extend([
        [_verified(69, "Sales warehouse", shared=True), _verified(80, "Mine")],
        ProductPermissionUnavailable(),
        [_verified(80, "Mine")],
    ])

    await _run_due_slot(schedule_id)
    outage = await _run_now(schedule_id)
    after = await _run_now(schedule_id)

    assert (outage.datasource_grants, outage.datasource_lost) == (None, None)
    assert after.datasource_lost == [{"id": 69, "name": "Sales warehouse"}]


async def test_a_renamed_connection_is_not_lost(schedule_id, turns):
    turns.extend([[_verified(69, "Sales")], [_verified(69, "Sales warehouse")]])

    await _run_due_slot(schedule_id)
    second = await _run_now(schedule_id)

    assert second.datasource_lost == []
    assert second.datasource_grants == [{"id": 69, "name": "Sales warehouse"}]


def test_a_connection_the_task_excludes_is_not_named(schedule_id):
    session, scoped = _scoped()
    try:
        schedule = ScheduleService(scoped).get_schedule(schedule_id)
        schedule.disabled_connections = [{"engine": "postgres", "name": "Sales", "datasource_id": 69, "shared": True}]
        session.add(schedule)
        from datetime import datetime, timezone

        earlier = ScheduleRun(
            schedule_id=schedule_id, started_at=datetime(2026, 1, 1, tzinfo=timezone.utc), status="success",
            datasource_grants=[{"id": 69, "name": "Sales"}, {"id": 80, "name": "Mine"}],
        )
        now = ScheduleRun(schedule_id=schedule_id, started_at=datetime.now(timezone.utc), status="running")
        session.add(earlier)
        session.add(now)
        session.commit()

        assert ScheduleRunService(scoped).lost_datasources(now, []) == [{"id": 80, "name": "Mine"}]
    finally:
        session.close()


def test_the_datasource_report_migration_upgrades_and_downgrades(tmp_path, monkeypatch):
    from alembic import command
    from sqlalchemy import create_engine, inspect

    from cowork.common.settings.app_settings import get_app_settings
    from cowork.db.migrations import _alembic_config, run_schema_migrations

    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    uri = f"sqlite:///{tmp_path / 'datasource_report.db'}"
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)

    def columns():
        return {c["name"] for c in inspect(engine).get_columns("schedule_runs")}

    assert {"datasource_grants", "datasource_lost"} <= columns()
    config = _alembic_config(uri)
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.downgrade(config, "b4e7d1a9c3f2")
    assert not {"datasource_grants", "datasource_lost"} & columns()
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")
    assert {"datasource_grants", "datasource_lost"} <= columns()
