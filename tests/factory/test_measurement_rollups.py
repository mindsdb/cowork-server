"""Totals that survive empty turns, late settlements and overlapping subagent runs."""

from datetime import timedelta

import pytest
import sqlalchemy as sa

from cowork.factory import events as ev
from cowork.factory.event_stream import append_event
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.measurement_contracts import Compactions, RequestInput, RequestRecord, Tokens, TurnRecord
from cowork.factory.measurement_rollups import (
    add_background,
    add_request,
    add_tool,
    add_turn,
    get_run_rollup,
    get_turn_rollup,
    get_work_item_rollup,
)
from cowork.factory.measurement_writer import flush_due_requests
from cowork.factory.models import FactoryWorkItemRow
from cowork.factory.records import launch_pick, read_session_record, record_request
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.factory.work_item_contracts import SourceLink, WorkItemCreate, WorkItemPatch
from cowork.factory.work_items import create_work_item, patch_work_item
from tests.factory.test_session_records import START, _launch, _turn_ended, _turn_started


def _turn(index, seconds, **fields):
    began = START + timedelta(seconds=60 * index)
    return TurnRecord(
        session_id="tab",
        turn_index=index,
        opened_by="user",
        source="hook",
        began_at=began,
        ended_at=began + timedelta(seconds=seconds),
        working_seconds=seconds,
        waiting_on_person_seconds=0,
        idle_gap_seconds=0,
        **fields,
    )


def _only_work_item_id(*, db_uri):
    """An upgrade after a downgrade gives each work item a new ID, so a test reads its one item's ID back."""
    with read_transaction(db_uri=db_uri) as session:
        return session.scalars(sa.select(FactoryWorkItemRow.id)).one()


def _child(name, agent_id, began, seconds):
    return RequestRecord(
        session_id="tab",
        turn_index=0,
        request_id=name,
        maker="subagent",
        agent_type="Explore",
        agent_id=agent_id,
        model="fixture-model",
        began_at=START + timedelta(seconds=began),
        source="otel",
        price_source="vendor_estimate",
        usd_list=5,
        working_seconds=seconds,
        tokens=Tokens(output=3, reasoning_output=1),
    )


def test_closed_turn_clock_is_counted_once_with_or_without_requests(factory_home, factory_work_item_project):
    store = factory_home
    run_factory_migrations(db_uri=store.db_uri)
    item = create_work_item(
        db_uri=store.db_uri,
        owner_user_id="owner",
        project_id=factory_work_item_project,
        item=WorkItemCreate(title="Count a session's requests", work_kind="small_fix"),
    ).id
    _launch(store=store, project=factory_work_item_project, session_id="tab", work_item_id=item)
    with write_transaction(db_uri=store.db_uri) as session:
        add_tool(session=session, session_id="tab", turn_index=0, name="mcp__private__lookup", failed=True)
        add_tool(session=session, session_id="tab", turn_index=0, name="notion__sales__notion-fetch", failed=False)
        add_tool(session=session, session_id="tab", turn_index=0, name="Read", failed=False)
        add_request(session=session, request=_child("one", "a", 0, 4))
        add_request(session=session, request=_child("two", "a", 4, 6))
        add_turn(session=session, turn=_turn(0, 20, compactions=Compactions(auto=1)))
        add_turn(session=session, turn=_turn(1, 9))
        # The third request settled after close. It still contributes to its slice,
        # price, subagent group and background clock, without another ten wall seconds.
        add_request(session=session, request=_child("three", "b", 10, 10))
        add_background(session=session, session_id="tab", seconds=12)
    with read_transaction(db_uri=store.db_uri) as session:
        run = get_run_rollup(session=session, session_id="tab")
        assert (run.turns, run.working_hours, run.background_hours) == (2, 29 / 3600, 32 / 3600)
        assert run.tool_calls == {"mcp": 2, "Read": 1}
        assert run.tool_failures == 1 and run.compactions.auto == 1
        (child,) = run.subagents
        assert (
            child.runs,
            child.requests,
            child.usd_list,
            child.tokens.output,
            child.tokens.reasoning_output,
        ) == (2, 3, 15, 9, 3)
        first = get_turn_rollup(session=session, session_id="tab", turn_index=0)
        assert first.unattributed_working_seconds == 0
        assert first.tool_calls == run.tool_calls
        assert first.slices[0].working_seconds == 20
        empty = get_turn_rollup(session=session, session_id="tab", turn_index=1)
        assert empty.slices == [] and empty.tool_failures is None and empty.unattributed_working_seconds == 9
        totals = get_work_item_rollup(session=session, work_item_id=item)
        assert totals.working_hours == pytest.approx(29 / 3600)
        assert totals.usd_priced == 15 and totals.session_ids == ["tab"]
    assert read_session_record(db_uri=store.db_uri, session_id="tab").working_seconds == 29


@pytest.mark.sqlite_only
def test_migration_preserves_interventions_from_sessions_that_already_ended(
    factory_home, factory_work_item_project
):
    from alembic import command
    from cowork.factory.connection_rules import migration_engine
    from cowork.factory.event_stream import append_event
    from cowork.factory.events import END_AGENT_REASON, ReasonData, SessionEnded
    from cowork.factory.lineage import factory_alembic_config

    project = factory_work_item_project
    run_factory_migrations(db_uri=factory_home.db_uri)
    item = create_work_item(
        db_uri=factory_home.db_uri,
        owner_user_id="owner",
        project_id=project,
        item=WorkItemCreate(title="Keep earlier interventions", sources=[
            SourceLink(provider="linear", ref="ONE-1", url="https://linear.app/acme/issue/ONE-1/private-title"),
            SourceLink(provider="github", ref="acme/repo#2", url="https://github.com/acme/repo/issues/2?title=private"),
        ]),
    ).id
    _launch(store=factory_home, project=project, session_id="earlier-session", work_item_id=item)
    patch_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=item,
                    patch=WorkItemPatch(work_kind="debug"))
    with read_transaction(db_uri=factory_home.db_uri) as session:
        assert get_work_item_rollup(session=session, work_item_id=item).work_kind == "debug"
    append_event(
        db_uri=factory_home.db_uri,
        event=SessionEnded(
            user_id="owner",
            project_id=project,
            harness="claude_code",
            source="launcher",
            session_id="earlier-session",
            at=START + timedelta(minutes=1),
            data=ReasonData(reason=END_AGENT_REASON),
        ),
    )
    # The previous revision contains the launch and intervention records alone.
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            config = factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, "9a07d75e4f21")
    finally:
        engine.dispose()
    run_factory_migrations(db_uri=factory_home.db_uri)
    item = _only_work_item_id(db_uri=factory_home.db_uri)
    with read_transaction(db_uri=factory_home.db_uri) as session:
        run = get_run_rollup(session=session, session_id="earlier-session")
        work = get_work_item_rollup(session=session, work_item_id=item)
        assert run.interventions == work.interventions == {"end": 1}
        assert work.started_at == START and work.session_ids == ["earlier-session"]
        assert work.work_kind == "debug"
        assert [link.url for link in work.source_refs] == [
            "https://linear.app/acme/issue/ONE-1", "https://github.com/acme/repo/issues/2",
        ]


def test_unjoined_launch_does_not_acquire_the_work_items_measurements(factory_home, factory_work_item_project):
    project = factory_work_item_project
    run_factory_migrations(db_uri=factory_home.db_uri)
    item = create_work_item(
        db_uri=factory_home.db_uri, owner_user_id="owner", project_id=project,
        item=WorkItemCreate(title="Unrelated"),
    )
    pick = ev.HarnessPick(harness="claude_code", mode="manual", launch_mode="own_login")
    append_event(db_uri=factory_home.db_uri, event=ev.SessionLaunching(
        user_id="owner", project_id=project, session_id="tab", work_item_id=item.id,
        harness="claude_code", source="launcher", at=START,
        data=ev.SessionLaunchingData(name="tab", mode="manual", flow_agent="build",
                                     started_by="user", launch=launch_pick(launched=pick)),
    ))
    with write_transaction(db_uri=factory_home.db_uri) as session:
        add_request(session=session, request=_child("one", "a", 0, 4))
    with read_transaction(db_uri=factory_home.db_uri) as session:
        assert get_work_item_rollup(session=session, work_item_id=item.id) is None
        assert get_run_rollup(session=session, session_id="tab").usd_priced == 5


def _model_list_rewrites(session, request: RequestRecord) -> list[int]:
    """Add the request and return the row count of each statement that set the session's model list.

    A listener on the session's connection reads each UPDATE's row count, so the check runs the same on SQLite and on
    PostgreSQL: a statement that matched no row rewrote nothing.
    """
    counts = []

    def count(_connection, cursor, statement, _parameters, _context, _many):
        head = statement.lstrip().partition(" WHERE ")[0]
        if head.upper().startswith("UPDATE FACTORY_SESSION_RECORDS") and "models" in head:
            counts.append(cursor.rowcount)

    connection = session.connection()
    sa.event.listen(connection, "after_cursor_execute", count)
    try:
        add_request(session=session, request=request)
    finally:
        sa.event.remove(connection, "after_cursor_execute", count)
    return counts


def test_repeated_model_does_not_rewrite_history_and_an_earlier_call_reorders_it(factory_home, factory_work_item_project):
    run_factory_migrations(db_uri=factory_home.db_uri)
    _launch(store=factory_home, project=factory_work_item_project, session_id="tab", work_item_id=None)
    with write_transaction(db_uri=factory_home.db_uri) as session:
        add_request(session=session, request=_child("one", "a", 0, 1))
        later = _child("two", "a", 5, 1).model_copy(update={"model": "second"})
        add_request(session=session, request=later)
        assert not any(_model_list_rewrites(session, later.model_copy(update={"request_id": "three"}))), (
            "unnecessary model list rewrite"
        )
        earlier = later.model_copy(update={"request_id": "four", "began_at": START - timedelta(seconds=5)})
        # The earlier call reorders the list, so it rewrites the row, which shows the listener sees the real write.
        assert any(_model_list_rewrites(session, earlier))
    record = read_session_record(db_uri=factory_home.db_uri, session_id="tab")
    assert [pair.model for pair in record.models] == ["second", "fixture-model"]


def test_unattributed_work_is_visible_while_open_and_shrinks_on_late_attribution(factory_home, factory_work_item_project):
    store = factory_home
    project = factory_work_item_project
    run_factory_migrations(db_uri=store.db_uri)
    _launch(store=store, project=project, session_id="tab", work_item_id=None, at=START)
    append_event(db_uri=store.db_uri, event=_turn_started(project=project, session_id="tab", index=0, at=START))
    first = RequestInput(session_id="tab", request_id="first", turn_index=0, model="model", source="otel",
                         route="claude_own_sign_in", cost_usd="0.001", began_at=START + timedelta(seconds=5))
    record_request(db_uri=store.db_uri, request=first, now=first.began_at)
    with read_transaction(db_uri=store.db_uri) as session:
        rollup = get_turn_rollup(session=session, session_id="tab", turn_index=0)
        assert (rollup.unattributed_working_seconds, rollup.slices) == (5, [])
    append_event(db_uri=store.db_uri, event=_turn_ended(
        project=project, session_id="tab", index=0, at=START + timedelta(seconds=10),
    ))
    flush_due_requests(db_uri=store.db_uri, now=START + timedelta(seconds=40))
    with read_transaction(db_uri=store.db_uri) as session:
        rollup = get_turn_rollup(session=session, session_id="tab", turn_index=0)
        assert (rollup.unattributed_working_seconds, rollup.slices[0].working_seconds) == (5, 5)
    record_request(db_uri=store.db_uri, now=START + timedelta(seconds=55),
                   request=first.model_copy(update={"request_id": "earlier", "began_at": START}))
    flush_due_requests(db_uri=store.db_uri, now=START + timedelta(seconds=55))
    with read_transaction(db_uri=store.db_uri) as session:
        rollup = get_turn_rollup(session=session, session_id="tab", turn_index=0)
        assert (rollup.unattributed_working_seconds, rollup.slices[0].working_seconds) == (0, 10)


@pytest.mark.sqlite_only
def test_upgrade_detaches_invalid_run_and_keeps_valid_item_measurements(factory_home, factory_work_item_project):
    from alembic import command
    from cowork.factory.connection_rules import migration_engine
    from cowork.factory.lineage import factory_alembic_config

    store = factory_home
    project = factory_work_item_project
    run_factory_migrations(db_uri=store.db_uri)
    item = create_work_item(db_uri=store.db_uri, owner_user_id="owner", project_id=project,
                            item=WorkItemCreate(title="Keep its own totals", work_kind="small_fix"))
    _launch(store=store, project=project, session_id="tab", work_item_id=item.id)
    _launch(store=store, project=project, session_id="other", work_item_id=None)
    with write_transaction(db_uri=store.db_uri) as session:
        add_request(session=session, request=_child("one", "a", 0, 4))
        add_request(session=session, request=_child("two", "b", 0, 9).model_copy(update={"session_id": "other"}))
    engine = migration_engine(db_uri=store.db_uri)
    try:
        with engine.begin() as db:
            config = factory_alembic_config()
            config.attributes["connection"] = db
            command.downgrade(config, "aa09f73c815b")
            # Below the UUID keys an item's key is an integer, and each text copy of it reads wi_<id>.
            legacy_id = f"wi_{db.exec_driver_sql('SELECT id FROM factory_work_items').scalar_one()}"
            # The earlier writer accepted the launcher's item ID without a matching membership.
            for table in ("factory_run_rollups", "factory_session_records"):
                db.exec_driver_sql(f"UPDATE {table} SET work_item_id=? WHERE session_id='other'", (legacy_id,))
            db.exec_driver_sql("""
                UPDATE factory_work_item_rollups SET working_seconds=13, usd_priced=10, took_hours=2
                WHERE work_item_id=?
            """, (legacy_id,))
            db.exec_driver_sql("""
                UPDATE factory_measurement_slices SET working_seconds=13, usd_priced=10, requests=2, output=6
                WHERE scope='item' AND scope_id=?
            """, (legacy_id,))
            db.exec_driver_sql("""
                UPDATE factory_run_rollups SET tool_calls='{"notion__private__search":1,"mcp":2,"Read":1}'
                WHERE session_id='tab'
            """)
    finally:
        engine.dispose()
    run_factory_migrations(db_uri=store.db_uri)
    item_id = _only_work_item_id(db_uri=store.db_uri)
    with read_transaction(db_uri=store.db_uri) as session:
        work = get_work_item_rollup(session=session, work_item_id=item_id)
        assert (work.session_ids, work.usd_priced, work.working_hours, work.took_hours) == (["tab"], 5, 4 / 3600, 2)
        assert (work.slices[0].requests, work.slices[0].tokens.output, work.slices[0].working_seconds) == (1, 3, 4)
        assert get_run_rollup(session=session, session_id="other").usd_priced == 5
        assert get_run_rollup(session=session, session_id="tab").tool_calls == {"mcp": 3, "Read": 1}
