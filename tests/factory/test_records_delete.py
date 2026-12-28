"""Deleting agents' Factory records on a migrated store: which rows go and which stay, the
live path, the rollup rebuild, the marker, the engine files and the bytes left on disk."""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import os
import shutil
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest
from alembic import command
from alembic.script import ScriptDirectory
from sqlmodel import Session, select
from sqlmodel import delete as sa_delete

from cowork import app_secret, capability_tokens
from cowork.coding.contracts import CodingSession, WorkspaceKind
from cowork.coding.control_models import CodeTask
from cowork.coding.control_store import LocalControlPlaneStore
from cowork.coding.runtime import RuntimeManager
from cowork.coding.store import CodingStore
from cowork.common.structured_logging import make_formatter
from cowork.db import migration_backup
from cowork.db import session as db_session
from cowork.db.migration_backup import BACKUP_SUFFIX, RESTORING_SUFFIX, TEMP_SUFFIX
from cowork.db.migrations import INITIAL_REVISION, _alembic_config, run_schema_migrations
from cowork.db.session import get_engine
from cowork.dev_setup import run_dev_setup
from cowork.factory import events as ev
from cowork.factory.claude_proxy_usage import record_proxy_reach
from cowork.factory import measurement_rollup_tables as rollup_tables
from cowork.factory import hook_timings, records_delete, session_end, snapshot, write_path
from cowork.factory import start as factory_start
from cowork.factory.ask_broker import record_opening_in_transaction
from cowork.factory.ask_records import RuleItem
from cowork.factory.contract import (
    FACTORY_BACKUP_SUFFIX,
    FACTORY_BACKUP_TEMP_SUFFIX,
    PENDING_RECORDS_DELETE_MARKER,
    PROCESS_QUARANTINE_BUCKET_ENV,
    RESTORE_MARKER_SUFFIX,
    RESTORE_TEMP_SUFFIX,
    SET_ASIDE_SUFFIX,
    HostedTabExit,
    RestoreMarker,
)
from cowork.factory.event_stream import append_event
from cowork.factory.hook_timings import HookTimingWriter
from cowork.factory.hooks import HookTiming
from cowork.factory.hosted_tabs import record_exit
from cowork.factory.library import list_page_versions, list_pages, write_page, write_resume_card
from cowork.factory.connection_rules import migration_engine
from cowork.factory.coordinator_suggestions import store_suggestion
from cowork.factory.lineage import factory_alembic_config, run_factory_migrations
from cowork.factory.measurement_contracts import RequestInput, Tokens
from cowork.factory.measurement_rollups import get_run_rollup, get_work_item_rollup
from cowork.factory.measurement_writer import flush_due_requests, record_request
from cowork.factory.models import (
    FACTORY_METADATA,
    AskRow,
    ClaudeHookPolicy,
    ClaudeHookWindow,
    EngineAdapterCursor,
    EngineAdapterWindow,
    FactoryChangeTurn,
    FactoryClaudeHookState,
    FactoryCoordinatorSuggestionRow,
    FactoryHookTimingRow,
    FactoryHostedExit,
    FactoryHostedTab,
    FactoryPromptSubmission,
    FactoryRuleTurn,
    FactorySessionRecordRow,
    FactorySessionRow,
    FactorySessionSendDecision,
)
from cowork.factory.price_catalog import SNAPSHOT_DATE, load_snapshot
from cowork.factory.price_store import import_prices
from cowork.factory.records import launch_pick, read_conversations, read_session_record
from cowork.coding.control_errors import EngineRecordsDeleted
from cowork.coding.engines.codex_config import persistent_home
from cowork.coding.engines.codex_threads import LinkedCodexHome
from cowork.factory.records_delete import (
    DELETED_TABLES,
    DELETIONS_LOG,
    KEPT_TABLES,
    LAUNCH_TABLES,
    MIGRATED_COPY,
    MIGRATED_COPY_SET_ASIDE_SUFFIX,
    SCRUB_PENDING,
    CodexStoresUnclean,
    CodexThreadsKept,
    CodexThreadUnknown,
    RecordsDeleteCleanupFailed,
    RecordsDeleteRefused,
    apply_pending_records_delete_at_start,
    delete_agent_records,
    delete_all_records,
)
from cowork.factory.rule_decisions import finish_publication
from cowork.factory.session_state import SessionProjection
from cowork.factory.stop_commands import StopObservation, StopRequest, observe_stop, request_stops
from cowork.models.project import Project
from cowork.factory.write_path import (
    ScrubFailed,
    dispose_engines,
    dispose_engines_for,
    read_transaction,
    write_transaction,
)
from tests.factory import test_claude_agent_view as agent_list
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_rule_cards as rule_cards
from tests.factory.conftest import FactoryHome
from tests.factory.kept_cards import kept_card
from tests.factory.recorded_pr_work import BRANCH, minute
from tests.factory.test_measurement_usage import _at, _end, _item, _launch, _submit
from tests.factory.test_session_records import _launch as launch_without_item
from tests.factory.test_session_records import _turn_started
from tests.support.coding.service_fakes import FakeEngine, service_with

caller, enabled, signed_window = mcp.caller, rule_cards.enabled, rule_cards.signed_window
#: A store with the agent list's clock and tracker, for agents a hosted tab runs.
home = agent_list.home
OWNER = "owner"
#: A string no writer redacts, to look for in the database's files.
MARKED_PROMPT = "zebra-quartz-delete-check-7731"
#: The columns that hold an agent's session id, under each name the schema gives one.
SESSION_COLUMNS = (
    "session_id", "tab_id", "launch_session_id", "from_session", "to_session", "first_session_id", "writer_session_id",
    "holder_session_id", "holder_agent_id", "incoming_agent_id",
)
#: A work item member's row names exactly one session, so a table with a foreign key to it holds that session's
#: rows, as the work item's start lines do.
MEMBER_KEY = ("factory_work_item_members", "id")


@pytest.fixture
def store(factory_home, factory_work_item_project):
    """A migrated store with the shipped prices, so requests are priced."""
    run_factory_migrations(db_uri=factory_home.db_uri)
    with write_transaction(db_uri=factory_home.db_uri) as session:
        import_prices(session=session, entries=load_snapshot(), effective_from=SNAPSHOT_DATE)
    return factory_home


def _end_agent(*, store, turn: dict) -> None:
    """End agent, as the launcher stores it: the launch closes and the row ends."""
    append_event(db_uri=store.db_uri, event=ev.SessionEnded(
        **{key: turn[key] for key in ("user_id", "project_id", "session_id", "work_item_id", "harness")},
        source="launcher", at=_at(60), data=ev.ReasonData(reason=ev.END_AGENT_REASON),
    ))


def _stopped(*, store, session_id: str) -> None:
    """Stop, as it leaves an idle agent's row: stopped, with its launch still open until End agent."""
    with write_transaction(db_uri=store.db_uri) as session:
        stored = session.get(FactorySessionRow, session_id)
        stored.projection = {**stored.projection, "state": "stopped", "line_code": "stopped"}


def _measured(*, store, item, session_id: str, agent: str = "build", harness: str = "claude_code",
              first: bool = False, tokens: Tokens = Tokens(input_uncached=100, output=10)) -> dict:
    """A launched agent with one priced request on its first turn, ended or not as the caller chooses."""
    turn = _launch(store=store, item=item, session_id=session_id, agent=agent, harness=harness, first=first)
    _submit(store=store, turn=turn, request_id=f"request-{session_id}", seconds=1, model="claude-opus-5-5",
            tokens=tokens, route="mindshub")
    _end(store=store, turn=turn)
    return turn


def _settle(*, store) -> None:
    dispose_engines()
    flush_due_requests(db_uri=store.db_uri, now=_at(50))


def _row(*, store, session_id: str) -> SessionProjection:
    with read_transaction(db_uri=store.db_uri) as session:
        return SessionProjection.model_validate(session.get(FactorySessionRow, session_id).projection)


def _member_columns(table: str) -> list[str]:
    """The table's columns that hold a work item member's id."""
    return [key.parent.name for key in FACTORY_METADATA.tables[table].foreign_keys
            if (key.column.table.name, key.column.name) == MEMBER_KEY]


def _count(*, store, table: str, session_id: str) -> int:
    """How many of the table's rows name the session in any of its session columns, or through its member."""
    columns = [f"{name} = ?" for name in SESSION_COLUMNS if name in FACTORY_METADATA.tables[table].c]
    columns += [f"{name} IN (SELECT id FROM factory_work_item_members WHERE session_id = ?)"
                for name in _member_columns(table)]
    where = " OR ".join(columns)
    return store.rows(sql=f"SELECT count(*) FROM {table} WHERE {where}", parameters=(session_id,) * len(columns))[0][0]


def _session_rows(*, store, session_id: str) -> dict[str, int]:
    """How many rows each listed table holds for the session."""
    return {table: _count(store=store, table=table, session_id=session_id)
            for table in sorted(DELETED_TABLES | set(LAUNCH_TABLES) | set(KEPT_TABLES))}


def _event_kinds(*, store, session_id: str) -> list[str]:
    return [kind for (kind,) in store.rows(
        sql="SELECT kind FROM factory_events WHERE session_id = ? ORDER BY seq", parameters=(session_id,),
    )]


def _logs_deletions(store) -> bool:
    """Whether the store keeps the deletions log. A SQLite store appends its lines to the file beside its database
    in the delete's transaction. A PostgreSQL store has no database folder, so the ``factory_records_deleted``
    WARNING line is its record of each delete."""
    return store.database is not None


def _deletions_log(*, store) -> list[dict]:
    path = store.database.with_name(DELETIONS_LOG)
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


# --- The schema walk ---------------------------------------------------------


@pytest.mark.sqlite_only
def test_every_table_with_a_session_id_is_deleted_or_kept_for_a_reason(factory_home, empty_factory_database):
    """A new table with a column that holds a session id, under any name in
    ``SESSION_COLUMNS``, or with a foreign key to a work item member's row,
    fails here until it joins one list. The store is migrated as a start
    migrates it, the app's tables and the factory's both."""
    factory_start.before_public_migrations(db_uri=factory_home.db_uri)
    run_schema_migrations(
        get_engine(factory_home.db_uri), factory_home.db_uri,
        before_commit=factory_start.public_foreign_key_check(db_uri=factory_home.db_uri),
    )
    factory_start.after_public_migrations(db_uri=factory_home.db_uri)
    in_metadata = {
        table.name for table in FACTORY_METADATA.tables.values()
        if any(name in table.c for name in SESSION_COLUMNS) or _member_columns(table.name)
    }
    connection = factory_home.connect()
    try:
        names = [name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        migrated = {
            name for name in names
            if any(column[1] in SESSION_COLUMNS for column in connection.execute(f"PRAGMA table_info('{name}')"))
            or any((key[2], key[4]) == MEMBER_KEY for key in connection.execute(f"PRAGMA foreign_key_list('{name}')"))
        }
    finally:
        connection.close()
    listed = DELETED_TABLES | set(LAUNCH_TABLES) | set(KEPT_TABLES)

    assert "projects" in names and "factory_events" in names and "factory_hosted_tabs" in in_metadata
    assert {"factory_branch_worktrees", "factory_work_item_prompts"} <= in_metadata & migrated
    assert len(listed) == len(DELETED_TABLES) + len(LAUNCH_TABLES) + len(KEPT_TABLES)
    assert all(reason.strip() for reason in KEPT_TABLES.values())
    assert all(launch.reason.strip() and launch.key in FACTORY_METADATA.tables[name].c
               for name, launch in LAUNCH_TABLES.items())
    assert in_metadata - listed == set()
    assert migrated - listed == set()
    # No list names a table the schema no longer has.
    assert listed - in_metadata == set()
    assert listed - migrated == set()


# --- One agent's records -----------------------------------------------------


def test_a_row_delete_removes_the_agents_records_and_keeps_what_belongs_to_others(store, factory_work_item_project,
                                                                                   caplog, monkeypatch):
    item = _item(store=store, project=factory_work_item_project)
    _measured(store=store, item=item, session_id="start", agent="start_work", first=True)
    build = _measured(store=store, item=item, session_id="build")
    append_event(db_uri=store.db_uri, event=ev.PRState(
        **{key: build[key] for key in ("user_id", "project_id", "session_id", "work_item_id", "harness")},
        source="pr_worker", at=_at(30), data=ev.PRStateData(
            repo="acme/server", number=7, branch="build", linked_by="branch", state="open", ci="none",
        ),
    ))
    with write_transaction(db_uri=store.db_uri) as session:
        session.add_all([FactorySessionSendDecision(session_id=sender, tool_use_id="call-1", target_name="infra-lead", target_socket="/s")
                         for sender in ("start", "build")])
    _end_agent(store=store, turn=build)
    _settle(store=store)
    planning_before = _session_rows(store=store, session_id="start")
    assert planning_before["factory_session_send_decisions"] == 1
    assert _count(store=store, table="factory_request_records", session_id="build") == 1
    assert _row(store=store, session_id="build").state == "done"

    with caplog.at_level(logging.WARNING, logger=records_delete.__name__):
        delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="build")

    after = _session_rows(store=store, session_id="build")
    assert {table for table, count in after.items() if count} == {
        "factory_events", "factory_session_rows", "factory_work_item_members",
    }
    # Only the PR's event stays: the launch went with the rest, since the launch had ended.
    assert _event_kinds(store=store, session_id="build") == ["pr.state"]
    assert read_session_record(db_uri=store.db_uri, session_id="build") is None
    assert store.rows(sql="SELECT count(*) FROM factory_measurement_slices WHERE scope_id = 'build'")[0][0] == 0
    row = _row(store=store, session_id="build")
    assert row.records_deleted is True and row.state == "done"
    # The other agent on the same item keeps every row.
    assert _session_rows(store=store, session_id="start") == planning_before
    if _logs_deletions(store):
        assert [(line["operation"], line["session_id"], line["work_item_id"], line["user_id"])
                for line in _deletions_log(store=store)] == [("row", "build", item.id, OWNER)]
        assert store.database.with_name(DELETIONS_LOG).stat().st_mode & 0o777 == 0o600
    [logged] = [record for record in caplog.records if getattr(record, "event", None) == "factory_records_deleted"]
    assert (logged.levelno, logged.operation, logged.session_id, logged.work_item_id, logged.user_id) == (
        logging.WARNING, "row", "build", item.id, OWNER,
    )
    assert logged.deleted_rows > 0 and logged.deleted_events > 0 and not hasattr(logged, "reason")
    # The server's log keeps only the fields the JSON formatter allows, so the rendered line must keep every id
    # and count, not only the record.
    monkeypatch.setenv("LOG_FORMAT", "json")
    rendered = json.loads(make_formatter().format(logged))
    assert {key: rendered.get(key) for key in (
        "logger", "log_level", "event", "operation", "session_id", "work_item_id", "user_id", "deleted_rows",
        "deleted_events",
    )} == {
        "logger": records_delete.__name__, "log_level": "WARNING", "event": "factory_records_deleted",
        "operation": "row", "session_id": "build", "work_item_id": item.id, "user_id": OWNER,
        "deleted_rows": logged.deleted_rows, "deleted_events": logged.deleted_events,
    }


class _ShortWrites:
    """The ``os`` module as the delete sees it, with a ``write`` that takes at most ``limit`` bytes a call."""

    def __init__(self, *, limit: int) -> None:
        self.limit = limit
        self.calls = 0

    def __getattr__(self, name: str):
        return getattr(os, name)

    def write(self, descriptor: int, data) -> int:
        self.calls += 1
        return os.write(descriptor, data[:self.limit]) if self.limit else 0


@pytest.mark.sqlite_only
@pytest.mark.parametrize("limit", [3, 0], ids=["a_few_bytes_a_write", "no_byte"])
def test_the_deletions_log_gets_its_whole_line_or_the_delete_rolls_back(
    store, factory_work_item_project, monkeypatch, limit,
):
    """A write can take fewer bytes than it was given, as on a signal or a nearly full disk, and the append writes
    the rest until the line is whole. A write that takes none fails the append, so the delete rolls back and the
    agent keeps its records."""
    item = _item(store=store, project=factory_work_item_project)
    _end_agent(store=store, turn=_measured(store=store, item=item, session_id="build", first=True))
    writes = _ShortWrites(limit=limit)
    monkeypatch.setattr(records_delete, "os", writes)

    if limit:
        delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="build")
        assert [(line["operation"], line["session_id"]) for line in _deletions_log(store=store)] == [("row", "build")]
        assert writes.calls > 1
        assert read_session_record(db_uri=store.db_uri, session_id="build") is None
    else:
        with pytest.raises(OSError):
            delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="build")
        assert read_session_record(db_uri=store.db_uri, session_id="build") is not None
        assert _row(store=store, session_id="build").records_deleted is False


def test_the_row_delete_refuses_a_running_agent_and_deletes_nothing(store, factory_work_item_project):
    item = _item(store=store, project=factory_work_item_project)
    _measured(store=store, item=item, session_id="build", first=True)
    _settle(store=store)
    assert _row(store=store, session_id="build").group != "stopped"
    before = _session_rows(store=store, session_id="build")
    events_before = _event_kinds(store=store, session_id="build")

    with pytest.raises(RecordsDeleteRefused) as running:
        delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="build")
    # Another account's agent, and an id with no row, are unknown before they are running.
    with pytest.raises(RecordsDeleteRefused) as someone_elses:
        delete_agent_records(db_uri=store.db_uri, user_id="someone-else", session_id="build")
    with pytest.raises(RecordsDeleteRefused) as missing:
        delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="no-such-agent")

    assert (running.value.reason, someone_elses.value.reason, missing.value.reason) == (
        "agent_running", "unknown_agent", "unknown_agent",
    )
    assert _session_rows(store=store, session_id="build") == before
    assert _event_kinds(store=store, session_id="build") == events_before
    assert _row(store=store, session_id="build").records_deleted is False
    if _logs_deletions(store):
        assert _deletions_log(store=store) == []


def test_the_rebuild_keeps_the_item_exact_to_the_micro_usd_and_leaves_prices_alone(store, factory_work_item_project):
    item = _item(store=store, project=factory_work_item_project)
    _measured(store=store, item=item, session_id="start", agent="start_work", first=True,
              tokens=Tokens(input_uncached=333, output=7))
    build = _measured(store=store, item=item, session_id="build", tokens=Tokens(input_uncached=1_234, output=56))
    _submit(store=store, turn=build, request_id="unpriced", seconds=2, model="missing-price",
            tokens=Tokens(output=3), route="mindshub")
    _end_agent(store=store, turn=build)
    _settle(store=store)
    price_tables = ("factory_price_entries", "factory_price_catalog")
    prices = {table: store.rows(sql=f"SELECT * FROM {table} ORDER BY 1, 2") for table in price_tables}
    with read_transaction(db_uri=store.db_uri) as session:
        both = get_work_item_rollup(session=session, work_item_id=item.id)
        remaining = get_run_rollup(session=session, session_id="start")
        removed = get_run_rollup(session=session, session_id="build")
    assert both.usd_priced == remaining.usd_priced + removed.usd_priced
    assert both.unpriced_requests == 1 and remaining.usd_priced > 0
    # The item's pull request merged, as pr_records._project writes it at a poll, so a rebuild that drops either
    # value shows here.
    with write_transaction(db_uri=store.db_uri) as session:
        session.execute(rollup_tables.items.update().where(rollup_tables.items.c.work_item_id == item.id)
                        .values(outcome="merged", finished_at=_at(40)))
    item_row_before = store.rows(sql="SELECT outcome, finished_at, first_estimate, started_at FROM "
                                     "factory_work_item_rollups WHERE work_item_id = ?", parameters=(item.id,))

    delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="build")

    with read_transaction(db_uri=store.db_uri) as session:
        rebuilt = get_work_item_rollup(session=session, work_item_id=item.id)
    assert (rebuilt.usd_priced, rebuilt.unpriced_requests, rebuilt.usd_list) == (
        remaining.usd_priced, 0, remaining.usd_priced,
    )
    assert rebuilt.working_hours == pytest.approx(remaining.working_hours)
    assert rebuilt.session_ids == ["start"]
    assert [(s.maker, s.model, s.requests, s.usd_priced, s.tokens) for s in rebuilt.slices] == [
        (s.maker, s.model, s.requests, s.usd_priced, s.tokens) for s in remaining.slices
    ]
    assert store.rows(sql="SELECT outcome, finished_at, first_estimate, started_at FROM factory_work_item_rollups "
                          "WHERE work_item_id = ?", parameters=(item.id,)) == item_row_before
    assert (rebuilt.outcome, rebuilt.finished_at) == ("merged", _at(40))
    assert {table: store.rows(sql=f"SELECT * FROM {table} ORDER BY 1, 2") for table in price_tables} == prices


def test_delete_all_recounts_each_work_item_once_for_all_its_agents(store, factory_work_item_project, monkeypatch):
    """Three agents on one item, two ended and one running, so the delete reseeds the last. The item is recounted
    once, after the reseed made its run rollup, and holds only the reseeded run."""
    item = _item(store=store, project=factory_work_item_project)
    _end_agent(store=store, turn=_measured(store=store, item=item, session_id="start", agent="start_work", first=True))
    _end_agent(store=store, turn=_measured(store=store, item=item, session_id="build"))
    _measured(store=store, item=item, session_id="review", agent="review")
    _settle(store=store)
    recounted: list[str] = []
    rebuild = records_delete.rebuild_work_item_rollup

    def counted(*, session, work_item_id, deleted_run) -> None:
        recounted.append(work_item_id)
        assert deleted_run
        rebuild(session=session, work_item_id=work_item_id, deleted_run=deleted_run)

    monkeypatch.setattr(records_delete, "rebuild_work_item_rollup", counted)

    delete_all_records(db_uri=store.db_uri, user_id=OWNER)

    assert recounted == [item.id]
    with read_transaction(db_uri=store.db_uri) as session:
        rebuilt = get_work_item_rollup(session=session, work_item_id=item.id)
    assert (rebuilt.usd_priced, rebuilt.unpriced_requests, rebuilt.session_ids) == (0, 0, ["review"])


def _hook_time(*, store, user_id: str, at: datetime) -> None:
    """One Stop hook's time, as the receiver keeps it for the hook's owner."""
    with write_transaction(db_uri=store.db_uri) as session:
        session.add(FactoryHookTimingRow(received_at=at, user_id=user_id, harness="claude_code", kind="Stop",
                                         handling_ms=1.0))


def _hook_times(*, store) -> list[tuple[str, datetime]]:
    """Each stored hook time's account and when it was received, read through the model, so the time arrives as an
    aware UTC datetime on either database."""
    with read_transaction(db_uri=store.db_uri) as session:
        return [(user_id, received_at) for user_id, received_at in session.exec(
            select(FactoryHookTimingRow.user_id, FactoryHookTimingRow.received_at).order_by(FactoryHookTimingRow.id),
        )]


def test_delete_all_removes_the_accounts_hook_times_and_a_row_delete_keeps_them(store, factory_work_item_project):
    """The hook times name the account and no agent, so one agent's delete keeps them, and Delete all removes
    the account's and keeps another account's."""
    item = _item(store=store, project=factory_work_item_project)
    _end_agent(store=store, turn=_measured(store=store, item=item, session_id="build", first=True))
    _settle(store=store)
    _hook_time(store=store, user_id=OWNER, at=_at(10))
    _hook_time(store=store, user_id="someone", at=_at(10))

    delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="build")
    assert [user_id for user_id, _ in _hook_times(store=store)] == [OWNER, "someone"]

    delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    assert [user_id for user_id, _ in _hook_times(store=store)] == ["someone"]


async def test_delete_all_drops_a_hook_time_the_writer_still_held_and_keeps_later_ones(store, monkeypatch):
    """The timing writer holds a hook's time before it writes it, so a hook received just before Delete all
    reaches the store after the delete commits: the writer drops it, and keeps another account's and a hook
    received after the delete."""
    # The writer holds its samples until it stops, so the delete commits while they wait.
    monkeypatch.setattr(hook_timings, "FLUSH_DELAY_SECONDS", 60)
    writer = HookTimingWriter(db_uri=store.db_uri)
    before = datetime.now(UTC)
    for user_id in (OWNER, "someone"):
        writer.record(HookTiming(received_at=before, user_id=user_id, harness="claude_code", kind="Stop",
                                 handling_ms=1.0))

    await asyncio.to_thread(delete_all_records, db_uri=store.db_uri, user_id=OWNER)
    after = datetime.now(UTC)
    writer.record(HookTiming(received_at=after, user_id=OWNER, harness="claude_code", kind="Stop", handling_ms=2.0))
    await writer.stop()

    assert _hook_times(store=store) == [("someone", before), (OWNER, after)]


@pytest.mark.sqlite_only
def test_a_marker_keeps_the_hook_times_the_sidecar_received_after_the_person_asked(store):
    now = datetime.now(UTC)
    _hook_time(store=store, user_id=OWNER, at=now - timedelta(minutes=1))
    _marker(store).write_text(_asked_now())
    _hook_time(store=store, user_id=OWNER, at=now + timedelta(minutes=1))

    apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert not _marker(store).exists()
    assert _hook_times(store=store) == [(OWNER, now + timedelta(minutes=1))]


def test_an_item_with_no_run_left_keeps_its_row_with_zero_totals(store, factory_work_item_project):
    item = _item(store=store, project=factory_work_item_project)
    build = _measured(store=store, item=item, session_id="build", first=True)
    _end_agent(store=store, turn=build)
    _settle(store=store)

    delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="build")

    with read_transaction(db_uri=store.db_uri) as session:
        rebuilt = get_work_item_rollup(session=session, work_item_id=item.id)
    assert (rebuilt.usd_priced, rebuilt.unpriced_requests, rebuilt.working_hours, rebuilt.slices) == (0, 0, 0, [])
    assert rebuilt.session_ids == []
    # The agent's start line stays as the work item's record of it.
    assert _count(store=store, table="factory_work_item_prompts", session_id="build") == 1


# --- The live path -----------------------------------------------------------


def test_delete_all_gives_a_running_agent_a_fresh_record_and_its_next_turn_records(store, factory_work_item_project):
    item = _item(store=store, project=factory_work_item_project)
    build = _measured(store=store, item=item, session_id="build", first=True)
    ended = _measured(store=store, item=item, session_id="review", agent="review")
    _end_agent(store=store, turn=ended)
    _settle(store=store)
    launch_seq = store.rows(sql="SELECT seq FROM factory_events WHERE session_id = 'build' "
                                "AND kind = 'session.launching'")[0][0]
    with write_transaction(db_uri=store.db_uri) as session:
        session.add(FactoryPromptSubmission(launch_seq=launch_seq, id="p1", kind="prompt", native_turn="t1",
                                            at=_at(1), prompt=MARKED_PROMPT, spans=[]))

    delete_all_records(db_uri=store.db_uri, user_id=OWNER)

    assert _event_kinds(store=store, session_id="build") == ["session.launching"]
    assert store.rows(sql="SELECT count(*) FROM factory_prompt_submissions")[0][0] == 0
    record = read_session_record(db_uri=store.db_uri, session_id="build")
    assert record is not None and record.working_seconds == 0 and record.usd_list == 0
    # Claude Code keeps the conversation, so the empty record opens on it, with nothing counted.
    (kept,) = read_conversations(db_uri=store.db_uri, session_id="build")
    assert (kept.index, kept.opened_by, kept.previous_index, kept.harness_session_id, kept.started_at) == (
        1, "resume", None, build["harness_session_id"], record.started_at,
    )
    assert (kept.turns, kept.usd_list, kept.input_tokens, kept.ended_at) == (0, 0, 0, None)
    running, stopped = _row(store=store, session_id="build"), _row(store=store, session_id="review")
    assert (running.records_deleted, stopped.records_deleted) == (False, True)
    assert read_session_record(db_uri=store.db_uri, session_id="review") is None
    with read_transaction(db_uri=store.db_uri) as session:
        assert get_run_rollup(session=session, session_id="build").usd_priced == 0
        assert get_work_item_rollup(session=session, work_item_id=item.id).session_ids == ["build"]
    if _logs_deletions(store):
        assert sorted(line["session_id"] for line in _deletions_log(store=store)) == ["build", "review"]
        assert {line["operation"] for line in _deletions_log(store=store)} == {"all"}

    # Its next turn records again.
    append_event(db_uri=store.db_uri, event=ev.TurnStarted(
        **build, at=_at(70), data=ev.TurnStartedData(turn_index=1, opened_by="user"),
    ))
    record_request(db_uri=store.db_uri, now=_at(71), request=RequestInput(
        session_id="build", harness_session_id=build["harness_session_id"], turn_index=1, request_id="after",
        began_at=_at(71), model="claude-opus-5-5", effort="high", source="otel", route="mindshub",
        tokens=Tokens(input_uncached=100, output=10),
    ))
    append_event(db_uri=store.db_uri, event=ev.TurnEnded(
        **build, at=_at(80), data=ev.TurnEndedData(turn_index=1, reason="stop"),
    ))
    dispose_engines()
    flush_due_requests(db_uri=store.db_uri, now=_at(120))
    assert [conversation.turns for conversation in read_conversations(db_uri=store.db_uri, session_id="build")] == [1]
    with read_transaction(db_uri=store.db_uri) as session:
        assert get_run_rollup(session=session, session_id="build").usd_priced > 0
        assert get_work_item_rollup(session=session, work_item_id=item.id).usd_priced > 0


@pytest.mark.parametrize(("harness", "openers"), [("claude_code", ["resume"]), ("codex_engine", [])])
def test_only_a_claude_code_agents_seeded_record_opens_on_the_conversation_it_keeps(
    store, factory_work_item_project, harness, openers,
):
    """Claude Code keeps its conversation through a delete, so a running Claude Code agent's seeded record opens on
    it. A Codex · MindsHub agent's thread goes with its records, so its seeded record opens on none."""
    item = _item(store=store, project=factory_work_item_project)
    _measured(store=store, item=item, session_id="build", harness=harness, first=True)
    _settle(store=store)
    assert [conversation.turns for conversation in read_conversations(db_uri=store.db_uri, session_id="build")] == [1]

    delete_all_records(db_uri=store.db_uri, user_id=OWNER)

    assert read_session_record(db_uri=store.db_uri, session_id="build") is not None
    assert [conversation.opened_by for conversation in read_conversations(
        db_uri=store.db_uri, session_id="build",
    )] == openers


def test_delete_all_again_removes_a_proxy_visit_since_the_open_launch_was_reseeded(store, factory_work_item_project):
    item = _item(store=store, project=factory_work_item_project)
    _launch(store=store, item=item, session_id="hosted", agent="build", harness="claude_code",
            first=True, launch_mode="mindshub")
    [(seq,)] = store.rows(sql="SELECT seq FROM factory_events WHERE session_id='hosted' AND kind='session.launching'")
    for _ in range(2):
        assert record_proxy_reach(db_uri=store.db_uri, session_id="hosted", identity=("owner", "team"),
                                  origin="https://gateway.test", key_digest="fixture-digest", launch_seq=seq)
        delete_all_records(db_uri=store.db_uri, user_id=OWNER)
        assert store.rows(sql="SELECT claude_proxy_account, claude_proxy_org, claude_proxy_origin, claude_proxy_key_digest "
                              "FROM factory_mindshub_reads WHERE session_id='hosted'") == [(None, None, None, None)]


def _counted_reseeds(*, monkeypatch) -> list[str]:
    """The session ids each delete seeds an empty record for, in order."""
    seeded: list[str] = []
    reseed = records_delete.reseed_session_record

    def counted(*, session, launch, branch_facts, conversation) -> bool:
        seeded.append(launch.session_id)
        return reseed(session=session, launch=launch, branch_facts=branch_facts, conversation=conversation)

    monkeypatch.setattr(records_delete, "reseed_session_record", counted)
    return seeded


def _deleted_lines(*, caplog) -> list[str]:
    return [record.session_id for record in caplog.records
            if record.name == records_delete.__name__ and getattr(record, "event", None) == "factory_records_deleted"]


def test_delete_all_again_leaves_a_running_agents_seeded_record_until_it_records_again(
    store, factory_work_item_project, monkeypatch, caplog,
):
    """A second Delete all finds a running agent with nothing recorded since the first seeded its empty record
    and run rollup, so it deletes nothing, seeds nothing and logs no line for that agent. Once the agent has
    anything new, the next Delete all deletes and seeds as the first did: a pull request poll's write to the
    seeded record, which raises its ``record_version`` with no event of the agent's, a prompt the window
    submitted to its launch with no event yet, or a turn."""
    item = _item(store=store, project=factory_work_item_project)
    build = _measured(store=store, item=item, session_id="build", first=True)
    _settle(store=store)
    seeded = _counted_reseeds(monkeypatch=monkeypatch)

    with caplog.at_level(logging.WARNING, logger=records_delete.__name__):
        delete_all_records(db_uri=store.db_uri, user_id=OWNER)
        delete_all_records(db_uri=store.db_uri, user_id=OWNER)

    assert seeded == ["build"]
    assert _deleted_lines(caplog=caplog) == ["build"]
    if _logs_deletions(store):
        assert [line["session_id"] for line in _deletions_log(store=store)] == ["build"]
    assert read_session_record(db_uri=store.db_uri, session_id="build") is not None

    # A pull request poll links the agent's pull request on its record, as pr_records._project writes it.
    with write_transaction(db_uri=store.db_uri) as session:
        record = session.get(FactorySessionRecordRow, "build")
        record.prs = [{"repo": "acme/alpha", "number": 7}]
        record.record_version += 1
    with caplog.at_level(logging.WARNING, logger=records_delete.__name__):
        delete_all_records(db_uri=store.db_uri, user_id=OWNER)

    assert seeded == ["build", "build"]
    assert _deleted_lines(caplog=caplog) == ["build", "build"]
    assert [(version, store.stored_json(prs)) for version, prs in store.rows(
        sql="SELECT record_version, prs FROM factory_session_records WHERE session_id = 'build'",
    )] == [(1, [])]

    launch_seq = store.rows(sql="SELECT seq FROM factory_events WHERE session_id = 'build' "
                                "AND kind = 'session.launching'")[0][0]
    with write_transaction(db_uri=store.db_uri) as session:
        session.add(FactoryPromptSubmission(launch_seq=launch_seq, id="p1", kind="prompt", native_turn="t1",
                                            at=_at(65), prompt=MARKED_PROMPT, spans=[]))
    with caplog.at_level(logging.WARNING, logger=records_delete.__name__):
        delete_all_records(db_uri=store.db_uri, user_id=OWNER)

    assert store.rows(sql="SELECT count(*) FROM factory_prompt_submissions")[0][0] == 0
    assert seeded == ["build", "build", "build"]

    append_event(db_uri=store.db_uri, event=ev.TurnStarted(
        **build, at=_at(70), data=ev.TurnStartedData(turn_index=1, opened_by="user"),
    ))
    with caplog.at_level(logging.WARNING, logger=records_delete.__name__):
        delete_all_records(db_uri=store.db_uri, user_id=OWNER)

    assert seeded == ["build", "build", "build", "build"]
    assert _deleted_lines(caplog=caplog) == ["build", "build", "build", "build"]
    assert _event_kinds(store=store, session_id="build") == ["session.launching"]


def test_a_stopped_row_whose_launch_is_still_open_is_flagged_and_keeps_its_launch(store, factory_work_item_project):
    item = _item(store=store, project=factory_work_item_project)
    build = _measured(store=store, item=item, session_id="build", first=True)
    _settle(store=store)
    with write_transaction(db_uri=store.db_uri) as session:
        stored = session.get(FactorySessionRow, "build")
        stored.projection = {**stored.projection, "state": "stopped", "line_code": "stopped"}

    delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="build")

    assert _event_kinds(store=store, session_id="build") == ["session.launching"]
    assert _row(store=store, session_id="build").records_deleted is True
    assert read_session_record(db_uri=store.db_uri, session_id="build") is not None
    # The user's next turn clears the flag.
    append_event(db_uri=store.db_uri, event=ev.TurnStarted(
        **build, at=_at(70), data=ev.TurnStartedData(turn_index=1, opened_by="user"),
    ))
    assert _row(store=store, session_id="build").records_deleted is False


def _listed_turns(home, seq: int, *, busy_at: Sequence[float]) -> None:
    """Agent list polls of a hookless agent: idle past the hook timeout, then busy and idle once per turn."""
    agent_list.poll(home, seq, 5, "idle")
    agent_list.poll(home, seq, 15, "idle")
    for seconds in busy_at:
        agent_list.poll(home, seq, seconds, "busy")
        agent_list.poll(home, seq, seconds + 2, "idle")


def _turn_kinds(home) -> list[tuple[str, int]]:
    return [(kind, data["turn_index"]) for kind, _, data in agent_list.stored(home) if kind.startswith("turn.")]


def test_a_delete_mid_turn_leaves_a_hookless_agent_idle_and_its_next_turns_count(home):
    """The agent list numbers a hookless agent's turns from the turns it finds stored, which start again at 1 once
    the delete removed them. The row drops its turn index, so those turns count, and its Working state goes idle,
    since the turn it worked in has no start left."""
    seq = agent_list.launch(home)
    _listed_turns(home, seq, busy_at=(20, 30, 40))
    agent_list.poll(home, seq, 50, "busy")
    row = agent_list.projection(home)
    assert (row.state, row.turn_index) == ("working", 4)

    delete_all_records(db_uri=home.db_uri, user_id=OWNER)

    row = agent_list.projection(home)
    assert (row.state, row.line_code, row.turn_index) == ("idle", "idle", None)
    assert row.state_since > agent_list.at(50)
    agent_list.poll(home, seq, 55, "busy")
    assert (agent_list.projection(home).state, agent_list.projection(home).turn_index) == ("working", 1)
    agent_list.poll(home, seq, 60, "idle")
    agent_list.poll(home, seq, 65, "busy")
    assert _turn_kinds(home) == [("turn.started", 1), ("turn.ended", 1), ("turn.started", 2)]
    assert (agent_list.projection(home).state, agent_list.projection(home).turn_index) == ("working", 2)


def test_a_clean_exit_after_a_delete_mid_turn_ends_the_agent_and_never_fails_it(home):
    """The delete removed every start and turn event of the open launch, which the exit reads as the harness having
    started. The seeded record stands for them, so a code-0 exit ends the agent."""
    seq = agent_list.launch(home)
    _listed_turns(home, seq, busy_at=())
    agent_list.poll(home, seq, 20, "busy")

    delete_all_records(db_uri=home.db_uri, user_id=OWNER)
    record_exit(db_uri=home.db_uri, session_id=agent_list.SESSION, expected_seq=seq,
                exited=HostedTabExit(quitting=False, pid=agent_list.PID, exit_code=0))

    assert "failed" not in [kind for kind, _ in agent_list.kinds(home)]
    assert agent_list.projection(home).state == "done"


@pytest.mark.parametrize("deleted", [False, True], ids=["as_it_was", "after_delete_all"])
def test_a_declined_trust_prompt_fails_the_agent_also_after_a_delete(home, deleted):
    """A code-0 exit of an agent still on its trust prompt means the person declined trust, and Claude Code never
    started, so the agent fails with the trust line. The record a delete seeded for the launch stands for no start
    there, since none happened."""
    seq = agent_list.launch(home)
    agent_list.poll(home, seq, 12)
    agent_list.poll(home, seq, 17)
    assert agent_list.projection(home).state == "waiting_on_trust"
    if deleted:
        delete_all_records(db_uri=home.db_uri, user_id=OWNER)
        assert agent_list.projection(home).reseeded_launch_seq == seq

    record_exit(db_uri=home.db_uri, session_id=agent_list.SESSION, expected_seq=seq,
                exited=HostedTabExit(quitting=False, pid=agent_list.PID, exit_code=0))

    row = agent_list.projection(home)
    assert (row.state, row.line_code) == ("failed", "trust_not_accepted")


def _hooked_agent_in_turn_one(home) -> int:
    """A hooked agent works in turn 1."""
    seq = agent_list.launch(home)
    agent_list.hook(home, seq, 1, "SessionStart", source="startup")
    agent_list.hook(home, seq, 2, "UserPromptSubmit", prompt="Refactor", prompt_id="p1")
    agent_list.poll(home, seq, 3, "busy")
    return seq


def _tool_use_in_turn_one(home, seq: int) -> None:
    agent_list.hook(home, seq, 4, "PostToolUse", prompt_id="p1", tool_name="Bash", tool_use_id="t1",
                    tool_input={"command": "ls"}, tool_response={"stdout": ""})


def _hooked_turn_after_a_delete(home) -> int:
    """A hooked agent works in turn 1 when Delete all runs, and uses a tool in that turn after it."""
    seq = _hooked_agent_in_turn_one(home)
    delete_all_records(db_uri=home.db_uri, user_id=OWNER)
    assert agent_list.projection(home).state == "idle"
    _tool_use_in_turn_one(home, seq)
    row = agent_list.projection(home)
    assert (row.state, row.turn_index) == ("working", None)
    return seq


def _observe(*, db_uri: str, command, outcome: str, watching: bool = False) -> None:
    """Desktop main's report of the key it sent for ``command``."""
    observe_stop(db_uri=db_uri, owner=OWNER, observation=StopObservation(
        session_id=command.session_id, attempt_id=command.attempt_id, outcome=outcome, at=datetime.now(UTC),
        watching=watching,
    ))


@pytest.mark.parametrize("tool_used", [False, True], ids=["idle_before_its_next_tool_use", "working_after_it"])
def test_a_stop_in_the_turn_a_delete_removed_sends_the_agent_its_key(home, tool_used):
    """The delete leaves the row idle, or Working again after a tool use, with no turn index, while the agent
    may still run its turn. Stop sends the agent its key as it would have before the delete, bound to that
    turn, which the agent list's answer names too, so desktop main sends the key. The End agent confirm says a
    turn is running, and the row stops once desktop main sees the agent idle."""
    seq = _hooked_agent_in_turn_one(home)
    delete_all_records(db_uri=home.db_uri, user_id=OWNER)
    if tool_used:
        _tool_use_in_turn_one(home, seq)
    assert session_end.close_check(db_uri=home.db_uri, session_id=agent_list.SESSION).running_turn is True

    batch = request_stops(db_uri=home.db_uri, owner=OWNER, request=StopRequest(session_id=agent_list.SESSION))

    command, = batch.commands
    listed, = agent_list.poll(home, seq, 5, "busy").sessions
    assert (command.turn_index, command.harness_session_id) == (1, agent_list.CONVERSATION)
    assert (listed.turn_index, listed.harness_session_id) == (command.turn_index, command.harness_session_id)
    assert agent_list.projection(home).state != "stopped"
    for outcome in ("authorized", "dispatched"):
        _observe(db_uri=home.db_uri, command=command, outcome=outcome)
    _observe(db_uri=home.db_uri, command=command, outcome="stopped", watching=True)
    row = agent_list.projection(home)
    assert (row.state, row.deleted_turn_index) == ("stopped", None)


@pytest.mark.parametrize("ended", ["before_the_delete", "by_its_stop_hook", "by_an_esc"])
def test_a_stop_once_the_turn_ended_stops_the_agent_at_once(home, ended):
    """An agent idle at the delete, or whose turn ended after it, runs no turn, so Stop stops its row with no
    key. An Esc sends no Stop hook, so two idle rows end the turn whose start the delete removed."""
    seq = _hooked_agent_in_turn_one(home)
    if ended == "before_the_delete":
        agent_list.hook(home, seq, 3.5, "Stop", prompt_id="p1", last_assistant_message="done")
    delete_all_records(db_uri=home.db_uri, user_id=OWNER)
    if ended == "by_its_stop_hook":
        agent_list.hook(home, seq, 4, "Stop", prompt_id="p1", last_assistant_message="done")
    elif ended == "by_an_esc":
        agent_list.poll(home, seq, 5, "idle")
        agent_list.poll(home, seq, 7, "idle")
        assert _turn_kinds(home) == [("turn.ended", 1)]
    row = agent_list.projection(home)
    assert (row.state, row.deleted_turn_index) == ("idle", None)

    batch = request_stops(db_uri=home.db_uri, owner=OWNER, request=StopRequest(session_id=agent_list.SESSION))

    assert batch.commands == []
    assert agent_list.projection(home).state == "stopped"


def test_an_idle_row_ends_the_turn_a_delete_removed_from_a_hookless_agent(home):
    """No stored start shows the turn the delete removed, so the agent list's idle row ends it under its own
    index, and a Stop after it stops the agent at once."""
    seq = agent_list.launch(home)
    _listed_turns(home, seq, busy_at=(20, 30, 40))
    agent_list.poll(home, seq, 50, "busy")
    delete_all_records(db_uri=home.db_uri, user_id=OWNER)
    assert agent_list.projection(home).deleted_turn_index == 4

    agent_list.poll(home, seq, 55, "idle")

    assert _turn_kinds(home) == [("turn.ended", 4)]
    row = agent_list.projection(home)
    assert (row.state, row.turn_index, row.deleted_turn_index) == ("idle", 4, None)
    assert request_stops(db_uri=home.db_uri, owner=OWNER,
                         request=StopRequest(session_id=agent_list.SESSION)).commands == []
    assert agent_list.projection(home).state == "stopped"


def test_a_stop_of_an_engine_agent_in_the_turn_a_delete_removed_cancels_that_turn(
    store, factory_work_item_project, coding_root,
):
    """The delete leaves a Working engine agent's row idle. Stop still cancels the engine turn the agent runs,
    and the engine's report of the canceled turn stops the row."""
    item = _item(store=store, project=factory_work_item_project)
    turn = _launch(store=store, item=item, session_id="engine", agent="build", harness="codex_engine", first=True)
    append_event(db_uri=store.db_uri, event=ev.TurnStarted(**turn, at=_at(5), data=ev.TurnStartedData(
        turn_index=1, opened_by="user", engine_turn_id="native-1",
    )))
    delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    assert _row(store=store, session_id="engine").state == "idle"

    command, = request_stops(db_uri=store.db_uri, owner=OWNER, request=StopRequest(session_id="engine")).commands

    assert (command.harness, command.engine_turn_id, command.turn_index) == ("codex_engine", "native-1", 1)
    for outcome in ("authorized", "awaiting_confirmation"):
        _observe(db_uri=store.db_uri, command=command, outcome=outcome)
    append_event(db_uri=store.db_uri, event=ev.TurnEnded(**turn, at=datetime.now(UTC), data=ev.TurnEndedData(
        turn_index=1, reason="interrupt",
    )))
    row = _row(store=store, session_id="engine")
    assert (row.state, row.deleted_turn_index) == ("stopped", None)


def test_an_esc_in_the_turn_a_delete_removed_ends_it(home):
    """Esc sends no Stop, and no stored start shows the turn open, so the two idle polls end it on the row's word."""
    seq = _hooked_turn_after_a_delete(home)

    agent_list.poll(home, seq, 5, "idle")
    agent_list.poll(home, seq, 7, "idle")

    assert _turn_kinds(home) == [("turn.ended", 1)]
    assert agent_list.projection(home).state == "idle"


def test_a_quit_in_the_turn_a_delete_removed_interrupts_the_agent(home):
    """A quit interrupts an agent in an open turn, so its restore offers Resume, also when the delete removed the
    turn's start."""
    seq = _hooked_turn_after_a_delete(home)

    record_exit(db_uri=home.db_uri, session_id=agent_list.SESSION, expected_seq=seq,
                exited=HostedTabExit(quitting=True, pid=agent_list.PID))

    assert agent_list.projection(home).state == "interrupted"


def _launch_bookkeeping(*, store, session_id: str) -> int:
    """The rows a hosted launch keeps beside its launch event, and a hook token of that launch; returns the token."""
    launch_seq = store.rows(sql="SELECT seq FROM factory_events WHERE session_id = ? AND kind = 'session.launching'",
                            parameters=(session_id,))[0][0]
    with write_transaction(db_uri=store.db_uri) as session:
        session.add(FactoryHostedTab(
            tab_id=session_id, launch_seq=launch_seq, user_id=OWNER, project_id="project", harness="claude_code",
            harness_session_id=f"h-{session_id}", name=session_id, flow_agent="build", cwd="/work/tree",
            extra_dirs=["/work/other"], launch_mode="own_login", ultracode=False, state="working",
            opened_at=_at(0), tab_open=True,
        ))
        session.add(FactoryHostedExit(session_id=session_id, launch_seq=launch_seq, quitting=False, at=_at(1)))
        session.add(FactoryClaudeHookState(session_id=session_id, launch_seq=launch_seq,
                                           harness_session_id=f"h-{session_id}", last_received_at=_at(1)))
        session.add(EngineAdapterCursor(session_id=session_id, last_seq=3, last_at=_at(1)))
        session.add(EngineAdapterWindow(launch_seq=launch_seq, session_id=session_id, after_seq=0))
        session.add(ClaudeHookWindow(session_id=session_id, launch_seq=launch_seq, began_at=_at(1)))
        session.add(ClaudeHookPolicy(session_id=session_id, launch_seq=launch_seq, at=_at(1), event_sequence=1,
                                     cause="managed_hooks_only"))
    return launch_seq


def _hook_token(*, store, session_id: str, launch_seq: int) -> str:
    return capability_tokens.mint(purpose="hook", session_id=session_id, scope=capability_tokens.SessionScope(
        db_uri=store.db_uri, user_id=OWNER, project_id="project", work_item_id=None, harness="claude_code",
        flow_agent="build", launch_mode="own_login", launch_seq=launch_seq,
    ))


def test_a_closed_launch_loses_its_bookkeeping_and_its_tokens_and_an_open_one_keeps_them(
    store, factory_work_item_project, monkeypatch,
):
    monkeypatch.setattr(capability_tokens, "_records", {})
    monkeypatch.setattr(capability_tokens, "_hosted_launches", {})
    item = _item(store=store, project=factory_work_item_project)
    ended = _measured(store=store, item=item, session_id="build", first=True)
    _measured(store=store, item=item, session_id="review", agent="review")
    ended_token = _hook_token(store=store, session_id="build",
                              launch_seq=_launch_bookkeeping(store=store, session_id="build"))
    running_token = _hook_token(store=store, session_id="review",
                                launch_seq=_launch_bookkeeping(store=store, session_id="review"))
    _end_agent(store=store, turn=ended)
    assert all(_count(store=store, table=name, session_id="build") == 1 for name in LAUNCH_TABLES)

    delete_all_records(db_uri=store.db_uri, user_id=OWNER)

    assert {name: _count(store=store, table=name, session_id="build") for name in LAUNCH_TABLES} == dict.fromkeys(
        LAUNCH_TABLES, 0,
    )
    assert {name: _count(store=store, table=name, session_id="review") for name in LAUNCH_TABLES} == dict.fromkeys(
        LAUNCH_TABLES, 1,
    )
    # A launch's managed-hook causes are the agent's records, running or ended.
    assert _count(store=store, table="factory_claude_hook_policies", session_id="build") == 0
    assert _count(store=store, table="factory_claude_hook_policies", session_id="review") == 0
    # The ended launch's token is on its revoke grace, as the token delete desktop main sends would leave it.
    assert capability_tokens.lookup(token=ended_token, db_uri=store.db_uri).expires_at is not None
    assert capability_tokens.lookup(token=running_token, db_uri=store.db_uri).expires_at is None


# --- Rule turns, asks and the PR that stays -----------------------------------


def test_rule_turns_go_before_their_events_and_the_card_still_undoes(store, factory_work_item_project):
    item = _item(store=store, project=factory_work_item_project)
    build = _measured(store=store, item=item, session_id="build", first=True)
    _end_agent(store=store, turn=build)
    _settle(store=store)
    turn_seq = store.rows(sql="SELECT seq FROM factory_events WHERE session_id = 'build' AND kind = 'turn.ended'")[0][0]
    with write_transaction(db_uri=store.db_uri) as session:
        session.add(AskRow(
            ask_id="rule-1", user_id=OWNER, project_id=item.project_id, session_id="build",
            work_item_id=item.id, harness="claude_code", kind="rule_proposal", state="answered", source="sidecar",
            summary="Save a rule", answerable_in=["inbox"], opened_at=_at(10), answered_at=_at(20),
            questions=[], parts=[], secret=False, messages_unchecked=False, changes=[], files=[],
            rules=[RuleItem(slot="rules", text="Run the tests first", scope="project", decision="save")
                   .model_dump(mode="json")],
        ))
        session.add(FactoryRuleTurn(turn_seq=turn_seq, ask_id="rule-1", user_id=OWNER, session_id="build",
                                    launch_seq=0, items=[]))
        # A coordinator's turn that hasn't ended holds its proposed changes the same way.
        session.add(FactoryChangeTurn(turn_seq=turn_seq, ask_id="change-turn-1", user_id=OWNER, session_id="build",
                                      launch_seq=0, changes=[{"action": "set_priority"}]))

    delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="build")

    assert store.rows(sql="SELECT count(*) FROM factory_rule_turns")[0][0] == 0
    assert store.rows(sql="SELECT count(*) FROM factory_change_turns")[0][0] == 0
    assert ("rule-1",) in store.rows(sql="SELECT ask_id FROM asks")
    with write_transaction(db_uri=store.db_uri) as session:
        finish_publication(session=session, row=session.get(AskRow, "rule-1"), restoring=True)
    decisions = store.rows(sql="SELECT data ->> 'decision' FROM factory_events "
                               "WHERE kind = 'memory.decision' AND session_id = 'build'")
    assert decisions == [("undo",)]


def test_a_deleted_agents_open_ask_and_library_page_still_name_it(store, factory_work_item_project):
    """The launch that named the ended agent goes with its records, and its Agents row names it from then on,
    in the page's list and in its version history."""
    item = _item(store=store, project=factory_work_item_project)
    build = _measured(store=store, item=item, session_id="build", first=True)
    write_page(db_uri=store.db_uri, owner_user_id=OWNER, project_id=item.project_id, session_id="build",
               flow_agent="build", harness="claude_code", work_item_id=item.id, kind="findings", title="Findings",
               markdown="Found it.")
    _end_agent(store=store, turn=build)
    _settle(store=store)
    with write_transaction(db_uri=store.db_uri) as session:
        session.add(AskRow(
            ask_id="rule-open", user_id=OWNER, project_id=item.project_id, session_id="build",
            work_item_id=item.id, harness="claude_code", kind="rule_proposal", state="open", source="sidecar",
            summary="Save a rule", answerable_in=["inbox"], opened_at=_at(10), questions=[], parts=[],
            secret=False, messages_unchecked=False, changes=[], files=[],
            rules=[RuleItem(slot="rules", text="Run the tests first", scope="project").model_dump(mode="json")],
        ))

    def names() -> tuple[list[str | None], list[str | None], list[tuple[str | None, str | None]]]:
        with read_transaction(db_uri=store.db_uri) as session:
            asks = [name for _, name in session.exec(snapshot._asks_with_agent_name().where(AskRow.ask_id == "rule-open"))]
        pages = list_pages(db_uri=store.db_uri, owner_user_id=OWNER, project_id=item.project_id)
        versions = list_page_versions(db_uri=store.db_uri, owner_user_id=OWNER, page_id=pages[0].page_id).versions
        return asks, [page.writer_name for page in pages], [
            (version.actor_name, version.actor_flow_agent) for version in versions
        ]

    assert names() == (["build"], ["build"], [("build", "build"), (None, None)])

    delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="build")

    assert "session.launching" not in _event_kinds(store=store, session_id="build")
    assert names() == (["build"], ["build"], [("build", "build"), (None, None)])


def test_a_deleted_coordinators_suggestion_stays_with_its_work_item(store, factory_work_item_project):
    """The suggestion belongs to the work item, so neither delete of the coordinator's records takes it."""
    item = _item(store=store, project=factory_work_item_project)
    coordinator = {"user_id": OWNER, "project_id": item.project_id, "session_id": "coord", "work_item_id": None,
                   "harness": "claude_code"}
    append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        **coordinator, source="launcher", data=ev.SessionLaunchingData(
            name="coord-alpha", mode="manual", flow_agent="coordinator", launch_mode="own_login",
            started_by="user", launch=launch_pick(launched=ev.HarnessPick(harness="claude_code", mode="manual")),
        ),
    ))
    store_suggestion(db_uri=store.db_uri, owner=OWNER, project_id=item.project_id, session_id="coord",
                     work_item_id=item.id, work_kind=None, model=None, depth="lean", reason="One flaky test.")
    _end_agent(store=store, turn=coordinator)
    _settle(store=store)

    def suggestion() -> dict:
        with read_transaction(db_uri=store.db_uri) as session:
            return session.get(FactoryCoordinatorSuggestionRow, item.id).model_dump()

    stored = suggestion()
    delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="coord")
    assert "session.launching" not in _event_kinds(store=store, session_id="coord")
    assert suggestion() == stored
    delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    assert suggestion() == stored


def test_a_deleted_agents_resume_card_keeps_its_page_and_its_written_event(store, factory_work_item_project):
    """The resume page stays with its writer, so the event that names its version stays too."""
    item = _item(store=store, project=factory_work_item_project)
    build = _measured(store=store, item=item, session_id="build", first=True)
    card = write_resume_card(db_uri=store.db_uri, owner_user_id=OWNER, project_id=item.project_id, session_id="build",
                             flow_agent="build", harness="claude_code", work_item_id=item.id, markdown="Tests pass.\n")
    _end_agent(store=store, turn=build)
    _settle(store=store)

    delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="build")

    assert "resume_card.written" in _event_kinds(store=store, session_id="build")
    assert "session.launching" not in _event_kinds(store=store, session_id="build")
    assert store.rows(sql="SELECT kind, writer_session_id, head_version FROM library_pages WHERE page_id = ?",
                      parameters=(card.page_id,)) == [("resume", "build", card.version)]


async def test_a_deleted_agents_rule_cards_answer_list_and_undo_through_the_routes(
    caller, enabled, signed_window, coding_root, factory_home,
):
    """A card left open is answered after the delete, and a card saved before it stays in
    the Inbox's saves and undoes once, both with the agent's rule turns gone."""
    scope, token, private = caller
    cards = []
    for index in (1, 2):
        rule_cards.boundary(scope, start=True, index=index)
        cards.append((await rule_cards.call(private, token, text=f"Rule {index}."))["ask_id"])
        rule_cards.boundary(scope, start=False, index=index)
    saved, left_open = (f"/api/v1/factory/asks/{ask_id}" for ask_id in cards)
    assert (await signed_window.post(saved + "/answer", json=rule_cards._save_choices(1))).status_code == 200
    mcp.end(scope, "caller")
    [named] = rule_cards.state(scope).open_asks
    assert named.agent_name

    delete_agent_records(db_uri=scope.db_uri, user_id=scope.user_id, session_id="caller")

    assert factory_home.rows(sql="SELECT count(*) FROM factory_rule_turns")[0][0] == 0
    # The agent's launch is gone with its records, and its Agents row still names it on both cards.
    assert [(ask.ask_id, ask.agent_name) for ask in rule_cards.state(scope).open_asks] == [(cards[1], named.agent_name)]
    assert [(card.ask_id, card.agent_name) for card in rule_cards.state(scope).recent_rule_saves] == [
        (cards[0], named.agent_name),
    ]
    assert (await signed_window.post(left_open + "/answer", json=rule_cards._save_choices(1))).status_code == 200
    # The later card's save to the same slot holds back the earlier one's Undo until its own Undo.
    assert [card.ask_id for card in rule_cards.state(scope).recent_rule_saves] == [cards[1]]
    assert (await signed_window.post(left_open + "/undo")).status_code == 200
    assert [card.ask_id for card in rule_cards.state(scope).recent_rule_saves] == [cards[0]]
    assert (await signed_window.post(saved + "/undo")).status_code == 200
    assert (factory_home.home / "memory" / "rules.md").read_text() == ""
    assert rule_cards.state(scope).recent_rule_saves == []
    for path in (saved, left_open):
        undone_again = await signed_window.post(path + "/undo")
        assert (undone_again.status_code, undone_again.json()["reason"]) == (409, "undo_unavailable")


async def test_a_rule_card_the_sidecar_did_not_open_is_still_refused(caller, enabled, signed_window, factory_home):
    """The opening only stands in for a deleted turn when the sidecar opened the card under its own id."""
    scope, token, private = caller
    rule_cards.boundary(scope, start=True)
    ask_id = (await rule_cards.call(private, token))["ask_id"]
    rule_cards.boundary(scope, start=False)
    with write_transaction(db_uri=scope.db_uri) as session:
        session.exec(sa_delete(FactoryRuleTurn))
        opening = session.get(AskRow, ask_id).opened_seq
    factory_home.execute(sql="UPDATE factory_events SET source_event_id = 'another-card' WHERE seq = ?",
                         parameters=(opening,))

    refused = await signed_window.post(f"/api/v1/factory/asks/{ask_id}/answer", json=rule_cards._save_choices(1))

    assert (refused.status_code, refused.json()["reason"]) == (409, "proposal_unavailable")


def test_a_deleted_agents_pr_keeps_updating(pr_work):
    pr_work.pull(repo="alpha", number=7, opened=3, state="draft")
    pr_work.poll()
    assert pr_work.links() == {("acme/alpha", 7): ("build", "draft", "branch")}
    append_event(db_uri=pr_work.db_uri, event=ev.SessionEnded(
        user_id=OWNER, project_id=pr_work.project, session_id="build", work_item_id=pr_work.item_id,
        harness="claude_code", source="launcher", data=ev.ReasonData(reason=ev.END_AGENT_REASON),
    ))
    delete_agent_records(db_uri=pr_work.db_uri, user_id=OWNER, session_id="build")
    assert read_session_record(db_uri=pr_work.db_uri, session_id="build") is None
    # The rebuild keeps the outcome the PR records gave the item, before any later poll.
    assert pr_work.outcome() == ("open", None)

    pr_work.pull(repo="alpha", number=7, opened=3, state="merged", changed=5, ci="passing")
    pr_work.poll()

    assert pr_work.links() == {("acme/alpha", 7): ("build", "merged", "branch")}
    assert pr_work.outcome() == ("merged", minute(5))
    assert [(event.session_id, event.harness, event.data["state"]) for event in pr_work.events("pr.state")] == [
        ("build", "claude_code", "draft"), ("build", "claude_code", "merged"),
    ]
    assert [event.data["state"] for event in pr_work.events("ci.state")] == ["passing"]


def test_a_pr_no_poll_saw_before_the_delete_still_finds_its_agent(pr_work):
    """The agent opened the PR, then ended and lost its records before the poller first saw it."""
    append_event(db_uri=pr_work.db_uri, event=ev.SessionEnded(
        user_id=OWNER, project_id=pr_work.project, session_id="build", work_item_id=pr_work.item_id,
        harness="claude_code", source="launcher", data=ev.ReasonData(reason=ev.END_AGENT_REASON),
    ))
    delete_agent_records(db_uri=pr_work.db_uri, user_id=OWNER, session_id="build")
    assert read_session_record(db_uri=pr_work.db_uri, session_id="build") is None

    pr_work.pull(repo="alpha", number=7, opened=3, state="open")
    pr_work.poll()

    assert pr_work.links() == {("acme/alpha", 7): ("build", "open", "branch")}
    assert [(event.session_id, event.harness) for event in pr_work.events("pr.state")] == [("build", "claude_code")]


def test_a_running_agents_branch_survives_delete_all(pr_work):
    """Its fresh record keeps the branches the launcher confirmed, so the PR it opens next is still its own."""
    delete_all_records(db_uri=pr_work.db_uri, user_id=OWNER)
    record = read_session_record(db_uri=pr_work.db_uri, session_id="build")
    assert record is not None and [worktree.repo for worktree in record.confirmed_worktrees] == [
        "acme/alpha", "acme/beta",
    ]

    pr_work.pull(repo="beta", number=9, opened=4, state="draft")
    pr_work.poll()

    assert pr_work.links() == {("acme/beta", 9): ("build", "draft", "branch")}


def _relaunch_build(pr_work, *, minutes: int) -> None:
    """A launcher launch of the fixture's Build agent under its own session id, as a restore after a quit or a
    resume makes, confirming no branch."""
    pick = ev.HarnessPick(harness="claude_code", mode="manual", launch_mode="own_login")
    append_event(db_uri=pr_work.db_uri, event=ev.SessionLaunching(
        user_id=OWNER, project_id=pr_work.project, work_item_id=pr_work.item_id, session_id="build",
        harness="claude_code", source="launcher", at=minute(minutes), data=ev.SessionLaunchingData(
            name="build", flow_agent="build", mode="manual", started_by="user", launch=launch_pick(launched=pick),
        ),
    ))


def test_a_pr_opened_before_a_restore_and_a_delete_all_still_finds_its_agent(pr_work):
    """The running agent was restored after its PR opened, so Delete all reseeds its record from the newer launch,
    which starts after the PR. The deleted record's branch facts and its first start stay in the Agents row, so the
    PR, which no poll saw yet, still finds the agent."""
    _relaunch_build(pr_work, minutes=5)
    assert read_session_record(db_uri=pr_work.db_uri, session_id="build").started_at == minute(1)

    delete_all_records(db_uri=pr_work.db_uri, user_id=OWNER)

    assert read_session_record(db_uri=pr_work.db_uri, session_id="build").started_at == minute(5)
    assert [owner.started_at for owner in _row(store=pr_work, session_id="build").kept_branch_owners] == [minute(1)]
    pr_work.pull(repo="alpha", number=7, opened=3, state="open")
    pr_work.poll()

    assert pr_work.links() == {("acme/alpha", 7): ("build", "open", "branch")}


def test_a_reseeded_day_one_record_keeps_its_own_branch_pair(pr_work):
    """A record from before the launcher confirmed worktrees holds None there and owns only its own repository and
    branch. The reseed keeps None and that pair, rather than the empty list and the item's first repository a new
    record gets, so the agent still owns its branch."""
    with write_transaction(db_uri=pr_work.db_uri) as session:
        record = session.get(FactorySessionRecordRow, "build")
        record.confirmed_worktrees, record.repo, record.branch = None, "acme/beta", BRANCH

    delete_all_records(db_uri=pr_work.db_uri, user_id=OWNER)

    record = read_session_record(db_uri=pr_work.db_uri, session_id="build")
    assert (record.confirmed_worktrees, record.repo, record.branch, record.record_version) == (
        None, "acme/beta", BRANCH, 1,
    )
    pr_work.pull(repo="beta", number=9, opened=4, state="draft")
    pr_work.poll()

    assert pr_work.links() == {("acme/beta", 9): ("build", "draft", "branch")}


@pytest.mark.parametrize("delete_again", [False, True])
def test_a_pr_opened_before_a_delete_still_finds_its_agent_after_a_relaunch(pr_work, delete_again):
    """The agent ended and lost its records, then a launch under the same session id gave it a new record, which
    starts later and confirms no branch. Its Agents row keeps the deleted record's branch facts across the launch,
    and a later Delete all keeps them beside the new record's, so a PR opened before the first delete, which no poll
    saw yet, still finds the agent."""
    append_event(db_uri=pr_work.db_uri, event=ev.SessionEnded(
        user_id=OWNER, project_id=pr_work.project, session_id="build", work_item_id=pr_work.item_id,
        harness="claude_code", source="launcher", data=ev.ReasonData(reason=ev.END_AGENT_REASON),
    ))
    delete_agent_records(db_uri=pr_work.db_uri, user_id=OWNER, session_id="build")
    _relaunch_build(pr_work, minutes=5)
    record = read_session_record(db_uri=pr_work.db_uri, session_id="build")
    assert (record.started_at, record.confirmed_worktrees) == (minute(5), [])
    if delete_again:
        delete_all_records(db_uri=pr_work.db_uri, user_id=OWNER)
    assert [owner.started_at for owner in _row(store=pr_work, session_id="build").kept_branch_owners] == [
        minute(1), *([minute(5)] if delete_again else []),
    ]

    pr_work.pull(repo="alpha", number=7, opened=3, state="open")
    pr_work.poll()

    assert pr_work.links() == {("acme/alpha", 7): ("build", "open", "branch")}


@pytest.mark.parametrize("deleted", [False, True], ids=["as_it_was", "after_delete_all"])
def test_a_restored_agent_still_ranks_by_its_first_start_after_delete_all(pr_work, deleted):
    """Build confirmed the item's branch first, Fix took it later, and then Build was restored, which keeps Build's
    record at its first start. Delete all reseeds Build's record from the restore, so a record ranks by the earliest
    start among it and the facts the delete kept, and a pull request opened after the restore still finds Fix, as it
    did before the delete."""
    pr_work.launch(name="fix", started=3, effective=4, flow_agent="build")
    _relaunch_build(pr_work, minutes=5)
    if deleted:
        delete_all_records(db_uri=pr_work.db_uri, user_id=OWNER)
        assert read_session_record(db_uri=pr_work.db_uri, session_id="build").started_at == minute(5)

    pr_work.pull(repo="alpha", number=7, opened=6, state="open")
    pr_work.poll()

    assert pr_work.links() == {("acme/alpha", 7): ("fix", "open", "branch")}


# --- The marker ---------------------------------------------------------------


def _other_store(*, home: Path, app_chain: bool = False) -> FactoryHome:
    """Another organization's store: its own database file and folder, migrated by the factory
    lineage and, with ``app_chain``, by the app's chain first, so both lineages stand at this build's heads."""
    home.mkdir(parents=True)
    database = home / "cowork.db"
    other = FactoryHome(home=home, database=database, db_uri=f"sqlite:///{database}")
    if app_chain:
        run_schema_migrations(get_engine(other.db_uri), other.db_uri)
    run_factory_migrations(db_uri=other.db_uri)
    return other


def _marker(store) -> Path:
    return store.database.with_name(PENDING_RECORDS_DELETE_MARKER)


def _asked_now(*, user_id: str = OWNER, served_again: bool | None = None) -> str:
    """A marker's body, as desktop main writes it once the running store deleted: asked now, and whether a
    process serves the store again when desktop main says so."""
    body: dict[str, object] = {"user_id": user_id, "requested_at": datetime.now(UTC).isoformat()}
    if served_again is not None:
        body["served_again"] = served_again
    return json.dumps(body)


def test_delete_all_and_a_marker_clear_two_stores(store, factory_work_item_project, tmp_path):
    item = _item(store=store, project=factory_work_item_project)
    _end_agent(store=store, turn=_measured(store=store, item=item, session_id="build", first=True))
    other = _other_store(home=tmp_path / "other")
    launch_without_item(store=other, project=factory_work_item_project, session_id="other-build",
                        work_item_id=None, at=_at(0))
    _end_agent(store=other, turn={"user_id": OWNER, "project_id": factory_work_item_project,
                                  "session_id": "other-build", "work_item_id": None, "harness": "claude_code"})
    _marker(other).write_text(_asked_now())
    (other.home / "cowork.db.factory-backup").write_bytes(b"backup")

    delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    assert read_session_record(db_uri=other.db_uri, session_id="other-build") is not None
    apply_pending_records_delete_at_start(db_uri=other.db_uri)

    assert read_session_record(db_uri=store.db_uri, session_id="build") is None
    assert read_session_record(db_uri=other.db_uri, session_id="other-build") is None
    assert not _marker(other).exists()
    # A start that applies a marker leaves its own backups for a restore.
    assert (other.home / "cowork.db.factory-backup").exists()
    assert [line["operation"] for line in _deletions_log(store=other)] == ["marker"]


@pytest.mark.sqlite_only
def test_a_marker_that_fails_stays_and_the_start_goes_on(store, factory_work_item_project, monkeypatch, caplog):
    item = _item(store=store, project=factory_work_item_project)
    _end_agent(store=store, turn=_measured(store=store, item=item, session_id="build", first=True))
    _marker(store).write_text(_asked_now())

    def locked(**_):
        raise RuntimeError("database is locked")

    # Only this patch is undone below, so the next start still reads the fixture's COWORK_HOME as the account root.
    with monkeypatch.context() as patched, caplog.at_level(logging.ERROR, logger=records_delete.__name__):
        patched.setattr(records_delete, "_delete_all", locked)
        apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert _marker(store).exists()
    assert read_session_record(db_uri=store.db_uri, session_id="build") is not None
    [failure] = [r for r in caplog.records if getattr(r, "event", None) == "factory_records_marker_failed"]
    assert failure.error_class == "RuntimeError"
    assert "locked" not in failure.getMessage()

    # The next start finishes it.
    apply_pending_records_delete_at_start(db_uri=store.db_uri)
    assert not _marker(store).exists()


@pytest.mark.sqlite_only
def test_a_marker_keeps_the_sessions_the_store_got_after_the_person_asked(store, factory_work_item_project):
    """A marker that failed at one start stays while the store serves, and the agents started
    after the person asked keep their records when a later start applies it."""
    item = _item(store=store, project=factory_work_item_project)
    _end_agent(store=store, turn=_measured(store=store, item=item, session_id="before", first=True))
    _marker(store).write_text(_asked_now())
    _end_agent(store=store, turn=_measured(store=store, item=item, session_id="after"))
    _settle(store=store)

    apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert not _marker(store).exists()
    assert read_session_record(db_uri=store.db_uri, session_id="before") is None
    assert read_session_record(db_uri=store.db_uri, session_id="after") is not None
    assert _row(store=store, session_id="after").records_deleted is False
    assert [line["session_id"] for line in _deletions_log(store=store)] == ["before"]


@pytest.mark.sqlite_only
def test_the_served_marker_stays_when_the_scrub_after_its_delete_fails(
    store, factory_work_item_project, monkeypatch, caplog,
):
    """A reader that holds the WAL keeps the scrub after the marker's delete from truncating it, so the WAL
    keeps the deleted pages and the marker stays for the next start, which scrubs again and removes it. The
    scrub's line names the reason, and the marker's line names the scrub."""
    item = _item(store=store, project=factory_work_item_project)
    _end_agent(store=store, turn=_measured(store=store, item=item, session_id="build", first=True))
    _marker(store).write_text(_asked_now())
    monkeypatch.setattr(write_path, "CHECKPOINT_ATTEMPTS", 1)
    reader = store.connect()
    try:
        reader.execute("BEGIN")
        reader.execute("SELECT count(*) FROM factory_events").fetchone()
        with caplog.at_level(logging.WARNING, logger=records_delete.__name__):
            apply_pending_records_delete_at_start(db_uri=store.db_uri)
    finally:
        reader.close()

    assert _marker(store).exists() and read_session_record(db_uri=store.db_uri, session_id="build") is None
    assert [(record.event, record.error_class) for record in caplog.records if record.name == records_delete.__name__
            and getattr(record, "event", None) in ("factory_records_scrub_failed", "factory_records_marker_failed")
            ] == [("factory_records_scrub_failed", "WalStillHeld"), ("factory_records_marker_failed", "ScrubFailed")]

    apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert not _marker(store).exists()
    assert [line["session_id"] for line in _deletions_log(store=store)] == ["build"]


@pytest.mark.sqlite_only
@pytest.mark.skipif(os.name == "nt", reason="POSIX FIFOs")
@pytest.mark.parametrize("where", ["served", "bucket"])
def test_a_fifo_at_a_markers_name_fails_that_marker_without_holding_the_start(store, caplog, where):
    """The marker's read opens nothing but a regular file and never waits for a writer, so a FIFO at its name
    fails that store's marker, logged with the store's folder for another store, and the start goes on."""
    marked = store if where == "served" else _other_store(home=store.home / "orgs" / "_unresolved-x")
    dispose_engines()
    os.mkfifo(_marker(marked))

    with caplog.at_level(logging.ERROR, logger=records_delete.__name__):
        apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert [(record.error_class, getattr(record, "store_folder", None)) for record in caplog.records
            if getattr(record, "event", None) == "factory_records_marker_failed"] == [
        ("RecordFileError", None if where == "served" else "orgs/_unresolved-x"),
    ]


# --- The account's other stores --------------------------------------------------


def _ended(*, store, project: str, session_id: str, harness: str = "claude_code", prompt: str | None = None) -> None:
    """An ended agent of the store's, whose first turn's prompt is ``prompt`` when one is given."""
    launch_without_item(store=store, project=project, session_id=session_id, work_item_id=None, harness=harness,
                        at=_at(0))
    if prompt is not None:
        append_event(db_uri=store.db_uri, event=_turn_started(
            project=project, session_id=session_id, index=0, at=_at(30), harness=harness, prompt=prompt,
        ))
    _end_agent(store=store, turn={"user_id": OWNER, "project_id": project, "session_id": session_id,
                                  "work_item_id": None, "harness": harness})


@pytest.mark.sqlite_only
def test_a_start_applies_a_quarantine_buckets_marker_on_the_buckets_own_store_and_code_root(
    store, factory_work_item_project, tmp_path, monkeypatch, codex,
):
    """A quarantine bucket is never served again, so the start of the store the sidecar serves applies its
    marker: the bucket's records and their text in every database file go, and its engine agent's Code task
    goes from the bucket's own Code root, on which the running coding service has no runtime. A link under
    ``orgs`` names no store, so the store it points at keeps its marker and records."""
    served_coding, runtime = _running_coding(root=tmp_path / "coding")
    monkeypatch.setattr(records_delete, "running_coding_service", lambda: served_coding)
    bucket = _other_store(home=store.home / "orgs" / "_unresolved-x", app_chain=True)
    _ended(store=bucket, project=factory_work_item_project, session_id="build", prompt=MARKED_PROMPT)
    _ended(store=bucket, project=factory_work_item_project, session_id="engine-task", harness="codex_engine")
    rollouts = _engine_task(root=bucket.home / "coding", session_id="engine-task", thread_id="thread-1")
    _marker(bucket).write_text(_asked_now())
    dispose_engines()
    linked = FactoryHome(home=tmp_path / "linked-store", database=tmp_path / "linked-store" / "cowork.db",
                         db_uri=f"sqlite:///{tmp_path / 'linked-store' / 'cowork.db'}")
    shutil.copytree(bucket.home, linked.home)
    (store.home / "orgs" / "linked").symlink_to(linked.home, target_is_directory=True)
    assert _files_holding(store=bucket, text=MARKED_PROMPT) == ["cowork.db"]

    apply_pending_records_delete_at_start(db_uri=store.db_uri)

    # The start closed the bucket's connections, so none of its files stays open.
    assert bucket.db_uri not in write_path._engines
    assert _files_holding(store=bucket, text=MARKED_PROMPT) == []
    assert not _marker(bucket).exists()
    assert [(line["operation"], line["session_id"]) for line in _deletions_log(store=bucket)] == [
        ("marker", "build"), ("marker", "engine-task"),
    ]
    assert read_session_record(db_uri=bucket.db_uri, session_id="build") is None
    assert not (bucket.home / "coding" / "sessions" / "engine-task").exists()
    assert [path for path in rollouts if path.exists()] == []
    assert codex.deleted == [("thread-1", ["engine-task"])] and codex.scrubbed == [bucket.home / "coding"]
    assert (runtime.deleted, runtime.is_closed) == ([], False)
    assert _row(store=bucket, session_id="engine-task").engine_files_pending is False
    assert _marker(linked).exists() and _files_holding(store=linked, text=MARKED_PROMPT) == ["cowork.db"]
    assert read_session_record(db_uri=linked.db_uri, session_id="build") is not None


@pytest.mark.sqlite_only
@pytest.mark.parametrize("harness", ["claude_code", "codex_tab", "anton"])
def test_another_stores_marker_removes_its_agents_snapshots_from_its_own_code_root(
    store, factory_work_item_project, coding_root, harness,
):
    """A Factory agent's skills sit in its own store's Code root. An organization's ended agent keeps no
    launch, and no process serves a quarantine bucket again, so its live agent never relaunches, and both lose
    their snapshots there. The organization's live agent keeps its own, and the served store's folder, which
    holds snapshots of the same ids, is left alone."""
    org = _other_store(home=store.home / "orgs" / "org-a", app_chain=True)
    bucket = _other_store(home=store.home / "orgs" / "_unresolved-x", app_chain=True)
    _ended(store=org, project=factory_work_item_project, session_id="ended", harness=harness)
    for other, session_id in ((org, "live"), (bucket, "bucket-live")):
        launch_without_item(store=other, project=factory_work_item_project, session_id=session_id, work_item_id=None,
                            harness=harness, at=_at(0))
    _stopped(store=org, session_id="live")
    snapshots = {
        (root, session_id): root / "skill-library" / "snapshots" / session_id / "start-work" / "SKILL.md"
        for root in (org.home / "coding", bucket.home / "coding", coding_root)
        for session_id in ("ended", "live", "bucket-live")
    }
    for document in snapshots.values():
        document.parent.mkdir(parents=True)
        document.write_text("The agent's skill.\n", encoding="utf-8")
    for other in (org, bucket):
        _marker(other).write_text(_asked_now())
    dispose_engines()

    apply_pending_records_delete_at_start(db_uri=store.db_uri)

    gone = {(org.home / "coding", "ended"), (bucket.home / "coding", "bucket-live")}
    assert {key for key, document in snapshots.items() if not document.exists()} == gone
    assert not _marker(org).exists() and not _marker(bucket).exists()


def _one_revision_behind(*, store: FactoryHome, lineage: str) -> None:
    """Take the store's ``lineage``, the app's chain or the factory's, back by its head revision, as an earlier
    build left a store that a later build added a revision to. Downgrading a join leaves its parents as heads
    and undoes any schema or data changes made by the join."""
    config = _alembic_config(store.db_uri) if lineage == "app" else factory_alembic_config()
    engine = migration_engine(db_uri=store.db_uri)
    try:
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            script = ScriptDirectory.from_config(config)
            # The factory lineage can hold sibling revisions: take back the
            # newest-sorted head and leave the others where they stand.
            heads = sorted(script.get_heads())
            head = heads[-1]
            joined = script.get_revision(head).down_revision
            if isinstance(joined, tuple):
                # "-1" is ambiguous at a merge point. Target either parent on this branch.
                command.downgrade(config, f"{head}@{joined[0]}")
            elif len(heads) == 1:
                command.downgrade(config, "-1")
            else:
                command.downgrade(config, f"{head}-1")
    finally:
        engine.dispose()


def _leave_writes_in_the_wal(*, store: FactoryHome, statements: Sequence[str]) -> None:
    """Commit ``statements`` and leave them in ``cowork.db-wal`` only, as a process killed before any checkpoint
    leaves them: the database file keeps its pages from before the writes, and no ``cowork.db-shm`` is left."""
    wal = store.database.with_name("cowork.db-wal")
    assert not wal.exists()
    before = store.database.read_bytes()
    connection = store.connect()
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA wal_autocheckpoint=0")
        for statement in statements:
            connection.execute(statement)
        connection.commit()
        written = wal.read_bytes()
    finally:
        connection.close()
    store.database.write_bytes(before)
    wal.write_bytes(written)
    store.database.with_name("cowork.db-shm").unlink(missing_ok=True)


#: Writes a killed process leaves in the WAL alone: a project's path, which a later start keeps, and every event,
#: so the WAL holds the deleted prompt's text too.
_KILLED_WRITES = (
    "UPDATE projects SET path = 'kept-in-the-wal'",
    "UPDATE factory_events SET data = json_set(data, '$.in_the_wal', 1)",
)


def _files_under(*, store: FactoryHome, text: str) -> list[str]:
    """Every file under the store's folder that holds ``text``, by its path from the folder."""
    return sorted(str(path.relative_to(store.home)) for path in store.home.rglob("*")
                  if path.is_file() and text.encode() in path.read_bytes())


def _copy_files(*, store: FactoryHome) -> list[str]:
    """The files a start's migrated copy of the store's database can leave beside it."""
    return sorted(path.name for path in store.home.iterdir()
                  if path.name.startswith(MIGRATED_COPY) or path.name.endswith(MIGRATED_COPY_SET_ASIDE_SUFFIX))


@pytest.mark.sqlite_only
@pytest.mark.parametrize("lineage", ["app", "factory"])
def test_a_bucket_behind_this_builds_heads_has_its_marker_applied_on_a_migrated_copy(
    store, factory_work_item_project, caplog, codex, lineage,
):
    """A quarantine bucket is never served again, and nearly every bucket an earlier process left is behind
    this build's heads. The start brings a copy of its database to both lineages' heads, applies the marker
    there and renames the copy over the database. The copy carries what a killed process left in the WAL
    alone, which the kept project path shows, and the old WAL is never played onto it. The records, the
    engine agent's Code task and the text in every file under the bucket go, and the marker goes."""
    bucket = _other_store(home=store.home / "orgs" / "_unresolved-x", app_chain=True)
    _ended(store=bucket, project=factory_work_item_project, session_id="build", prompt=MARKED_PROMPT)
    _ended(store=bucket, project=factory_work_item_project, session_id="engine-task", harness="codex_engine")
    rollouts = _engine_task(root=bucket.home / "coding", session_id="engine-task", thread_id="thread-1")
    control = _control_task(root=bucket.home / "coding", task_id="engine-task")
    _marker(bucket).write_text(_asked_now())
    dispose_engines()
    _one_revision_behind(store=bucket, lineage=lineage)
    _leave_writes_in_the_wal(store=bucket, statements=_KILLED_WRITES)
    assert factory_start.store_schema(database=bucket.database, db_uri=bucket.db_uri) == "behind"
    assert _files_under(store=bucket, text=MARKED_PROMPT) == ["coding/control/tasks/engine-task.json", "cowork.db",
                                                              "cowork.db-wal"]

    with caplog.at_level(logging.WARNING, logger=records_delete.__name__):
        apply_pending_records_delete_at_start(db_uri=store.db_uri)

    # The start closed the connections of the bucket and of its copy.
    assert {bucket.db_uri, f"sqlite:///{bucket.home / MIGRATED_COPY}"} & set(write_path._engines) == set()
    assert not _marker(bucket).exists()
    assert factory_start.store_schema(database=bucket.database, db_uri=bucket.db_uri) == "at_heads"
    assert read_session_record(db_uri=bucket.db_uri, session_id="build") is None
    assert [(line["operation"], line["session_id"]) for line in _deletions_log(store=bucket)] == [
        ("marker", "build"), ("marker", "engine-task"),
    ]
    assert not control.exists() and [path for path in rollouts if path.exists()] == []
    assert _row(store=bucket, session_id="engine-task").engine_files_pending is False
    assert bucket.rows(sql="SELECT path FROM projects") == [("kept-in-the-wal",)]
    assert bucket.rows(sql="PRAGMA integrity_check") == [("ok",)]
    assert _files_under(store=bucket, text=MARKED_PROMPT) == []
    assert _copy_files(store=bucket) == []
    assert [record for record in caplog.records if record.name == records_delete.__name__
            and record.levelno >= logging.ERROR] == []


def _served_store_reads_fail(*, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every way to the served store's settings and folder raise: ``get_app_settings`` and ``cowork_home``
    where they are defined and in each of cowork's modules that imported them. Alembic loads each revision
    afresh, so a revision's own import finds the raising one too."""
    import sys

    from cowork.common import paths
    from cowork.common.settings import app_settings

    def read(*_args, **_kwargs):
        raise AssertionError(
            "An app revision after the first, or a helper it calls, read the served store's settings or folder "
            "while a start migrated another store's copy (migrate_unserved_store), so it would act on the served "
            "store's paths there. Such a revision must read only the database it migrates."
        )

    for real in (app_settings.get_app_settings, paths.cowork_home):
        for name, module in list(sys.modules.items()):
            if name.startswith("cowork") and getattr(module, real.__name__, None) is real:
                monkeypatch.setattr(module, real.__name__, read)


def test_a_never_served_stores_copy_migrates_without_reading_the_served_stores_settings(store, tmp_path):
    """The app's first revision reads the served store's settings for its project folder, so a store whose app
    chain never ran keeps its marker for a start of its own (``store_schema`` answers ``unmigrated``). A start
    runs every later app revision and the whole factory lineage on another store's copy, so none of them may
    read the served store's settings or folder. This runs them all on a copy that stands at the app's first
    revision, with every such read raising."""
    copy = tmp_path / "bucket" / "cowork.db"
    copy.parent.mkdir()
    db_uri = f"sqlite:///{copy}"
    config = _alembic_config(db_uri)
    engine = migration_engine(db_uri=db_uri)
    try:
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, INITIAL_REVISION)
    finally:
        engine.dispose()

    with pytest.MonkeyPatch.context() as reads:
        _served_store_reads_fail(monkeypatch=reads)
        factory_start.migrate_unserved_store(db_uri=db_uri)
    dispose_engines_for(db_uri=db_uri)

    assert factory_start.store_schema(database=copy, db_uri=db_uri) == "at_heads"


@pytest.mark.sqlite_only
@pytest.mark.parametrize("fails", ["migration", "rename"])
def test_a_bucket_whose_migrated_copy_fails_keeps_its_database_and_its_marker(
    store, factory_work_item_project, monkeypatch, caplog, fails,
):
    """A step that raises before the copy's rename, the factory lineage's step once both lineages' revisions have
    changed the copy, or the rename once the WAL went aside, puts the WAL back and removes the copy. The bucket's
    database and WAL stay byte for byte as they were, its marker stays for the next start, and the start logs the
    failure's class. The deletions log takes its line before the rename, so a rename that fails leaves a line for
    a delete the next start makes again, and a migration that fails leaves none."""
    bucket = _other_store(home=store.home / "orgs" / "_unresolved-x", app_chain=True)
    _ended(store=bucket, project=factory_work_item_project, session_id="build", prompt=MARKED_PROMPT)
    _marker(bucket).write_text(_asked_now())
    dispose_engines()
    _one_revision_behind(store=bucket, lineage="app")
    _one_revision_behind(store=bucket, lineage="factory")
    _leave_writes_in_the_wal(store=bucket, statements=_KILLED_WRITES)
    database, wal = bucket.database.read_bytes(), bucket.database.with_name("cowork.db-wal").read_bytes()
    if fails == "migration":
        migrate = factory_start.run_factory_migrations

        def migrate_then_fail(*, db_uri: str) -> None:
            migrate(db_uri=db_uri)
            raise RuntimeError("the factory migration failed")

        monkeypatch.setattr(factory_start, "run_factory_migrations", migrate_then_fail)
    else:
        def rename_fails(*, operation) -> None:
            raise PermissionError("the rename failed")

        monkeypatch.setattr(records_delete, "retry_while_file_is_held", rename_fails)

    with caplog.at_level(logging.WARNING, logger=records_delete.__name__):
        apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert bucket.database.read_bytes() == database
    assert bucket.database.with_name("cowork.db-wal").read_bytes() == wal
    assert _marker(bucket).exists()
    assert _copy_files(store=bucket) == []
    assert [(record.levelno, record.error_class) for record in caplog.records
            if record.name == records_delete.__name__
            and getattr(record, "event", None) == "factory_records_marker_failed"] == [
        (logging.ERROR, "RuntimeError" if fails == "migration" else "PermissionError"),
    ]
    assert [line["session_id"] for line in _deletions_log(store=bucket)] == ([] if fails == "migration" else ["build"])


@pytest.mark.sqlite_only
def test_a_buckets_migrated_copy_takes_no_app_backup_and_writes_no_refusal_line(
    store, factory_work_item_project, monkeypatch, capfd, caplog,
):
    """The copy a start migrates is itself a copy of the bucket's database, so the app's chain runs on it without
    taking the app's own copy of it first. A full disk that would fail that backup changes nothing: the marker
    applies, and the start writes no line that desktop main reads as the refusal of the store the sidecar
    serves."""
    bucket = _other_store(home=store.home / "orgs" / "_unresolved-x", app_chain=True)
    _ended(store=bucket, project=factory_work_item_project, session_id="build", prompt=MARKED_PROMPT)
    _marker(bucket).write_text(_asked_now())
    dispose_engines()
    _one_revision_behind(store=bucket, lineage="app")
    capfd.readouterr()

    def disk_full(**_) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(migration_backup, "_write_backup", disk_full)
    with caplog.at_level(logging.WARNING):
        apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert app_secret.SERVER_REFUSAL_PREFIX not in capfd.readouterr().err
    # Neither the app's backup nor its migration logged a copy taken or one that failed.
    assert [record.getMessage() for record in caplog.records
            if record.name in (migration_backup.__name__, "cowork.db.migrations")] == []
    assert not _marker(bucket).exists()
    assert read_session_record(db_uri=bucket.db_uri, session_id="build") is None
    assert factory_start.store_schema(database=bucket.database, db_uri=bucket.db_uri) == "at_heads"
    assert _files_under(store=bucket, text=MARKED_PROMPT) == [] and _copy_files(store=bucket) == []


@pytest.mark.sqlite_only
@pytest.mark.parametrize("cut", ["before_the_swap", "during_the_swap", "after_the_rename"])
def test_what_a_cut_off_copy_left_goes_at_the_next_start(store, factory_work_item_project, cut):
    """A start cut off while it applied a bucket's marker on a migrated copy leaves the copy, its own files and
    the database's set-aside WAL in some state. The next start settles it before it reads the bucket: with the
    copy still there the WAL goes back and the copy goes, and once the copy was renamed over the database the
    set-aside WAL goes. The bucket here is from a newer build, so its marker then waits, and what the start
    settled stays as it left it."""
    bucket = _other_store(home=store.home / "orgs" / "_unresolved-x", app_chain=True)
    _ended(store=bucket, project=factory_work_item_project, session_id="build", prompt=MARKED_PROMPT)
    _marker(bucket).write_text(_asked_now())
    dispose_engines()
    connection = bucket.connect()
    try:
        connection.execute("DELETE FROM alembic_version_factory")
        connection.execute("INSERT INTO alembic_version_factory (version_num) VALUES ('ffffffffffff')")
        connection.commit()
    finally:
        connection.close()
    _leave_writes_in_the_wal(store=bucket, statements=_KILLED_WRITES)
    database, wal = bucket.database.read_bytes(), bucket.database.with_name("cowork.db-wal").read_bytes()
    beside = bucket.database.with_name
    if cut != "after_the_rename":
        _copy_beside(store=bucket, name=MIGRATED_COPY)
        beside(MIGRATED_COPY + "-wal").write_bytes(b"")
    if cut != "before_the_swap":
        beside("cowork.db-wal").rename(beside("cowork.db-wal" + MIGRATED_COPY_SET_ASIDE_SUFFIX))
    planted = _copy_files(store=bucket)
    assert set(planted) & set(_files_under(store=bucket, text=MARKED_PROMPT))

    apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert _copy_files(store=bucket) == []
    assert bucket.database.read_bytes() == database
    # The start's read-only look at the bucket leaves an empty WAL where there was none.
    assert beside("cowork.db-wal").read_bytes() == (wal if cut != "after_the_rename" else b"")
    assert [name for name in _files_under(store=bucket, text=MARKED_PROMPT)
            if name not in ("cowork.db", "cowork.db-wal")] == []
    assert _marker(bucket).exists()


@pytest.mark.sqlite_only
@pytest.mark.parametrize("waits", [
    pytest.param("org_store_one_app_revision_behind", id="org_store_one_app_revision_behind"),
    pytest.param("org_store_one_factory_revision_behind", id="org_store_one_factory_revision_behind"),
    pytest.param("bucket_from_a_newer_build", id="bucket_from_a_newer_build"),
    pytest.param("bucket_whose_app_chain_never_ran", id="bucket_whose_app_chain_never_ran"),
])
def test_a_store_that_waits_for_its_own_start_keeps_its_marker_and_logs_the_deferral(
    store, factory_work_item_project, capfd, caplog, waits,
):
    """An organization's store behind this build's heads waits for a start of its own, since migrated here it
    could stand newer than a build the updater rolls back to. A bucket a newer build migrated waits too, and so
    does one whose app chain never ran, whose first revision reads the served store's settings. Each keeps
    its marker, its records and its database as it was, and the start tells desktop main of no refusal of its
    own."""
    folder = "org-left" if waits.startswith("org_store") else "_unresolved-x"
    bucket = _other_store(home=store.home / "orgs" / folder, app_chain=waits != "bucket_whose_app_chain_never_ran")
    _ended(store=bucket, project=factory_work_item_project, session_id="build", prompt=MARKED_PROMPT)
    _marker(bucket).write_text(_asked_now())
    dispose_engines()
    if waits == "bucket_from_a_newer_build":
        connection = bucket.connect()
        try:
            connection.execute("DELETE FROM alembic_version_factory")
            connection.execute("INSERT INTO alembic_version_factory (version_num) VALUES ('ffffffffffff')")
            connection.commit()
        finally:
            connection.close()
    elif waits.startswith("org_store"):
        _one_revision_behind(store=bucket, lineage=waits.split("_")[3])
    database = bucket.database.read_bytes()

    with caplog.at_level(logging.WARNING, logger=records_delete.__name__):
        apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert _marker(bucket).exists()
    assert bucket.database.read_bytes() == database
    assert bucket.rows(sql="SELECT count(*) FROM factory_session_records WHERE session_id = 'build'") == [(1,)]
    assert _deletions_log(store=bucket) == [] and _copy_files(store=bucket) == []
    assert [record.levelno for record in caplog.records
            if getattr(record, "event", None) == "factory_records_marker_deferred"] == [logging.WARNING]
    assert app_secret.SERVER_REFUSAL_PREFIX not in capfd.readouterr().err


@pytest.mark.sqlite_only
@pytest.mark.parametrize("live", [True, False], ids=["named_by_the_process", "unset"])
def test_the_bucket_the_spawning_process_can_serve_again_waits_behind_the_heads_as_an_org_store_does(
    store, factory_work_item_project, monkeypatch, capfd, caplog, live,
):
    """Desktop main makes one quarantine bucket per process and can serve it again in that process, and the
    updater's trial start of a new build can roll back to a build that would refuse a bucket the trial start
    migrated. So the bucket that desktop main names in ``COWORK_PROCESS_QUARANTINE_BUCKET`` keeps its marker, its
    records and its database while it is behind this build's heads, as an organization's store does, and the
    start logs the deferral, while another bucket behind the heads has its marker applied on a migrated copy. With
    the variable unset, no bucket is the process's own, and both apply."""
    buckets = {}
    for name in ("_unresolved-live", "_unresolved-left"):
        bucket = _other_store(home=store.home / "orgs" / name, app_chain=True)
        _ended(store=bucket, project=factory_work_item_project, session_id="build", prompt=MARKED_PROMPT)
        _marker(bucket).write_text(_asked_now())
        dispose_engines()
        _one_revision_behind(store=bucket, lineage="app")
        buckets[name] = bucket
    if live:
        monkeypatch.setenv(PROCESS_QUARANTINE_BUCKET_ENV, "_unresolved-live")
    else:
        monkeypatch.delenv(PROCESS_QUARANTINE_BUCKET_ENV, raising=False)
    own, left = buckets["_unresolved-live"], buckets["_unresolved-left"]
    database = own.database.read_bytes()

    with caplog.at_level(logging.WARNING, logger=records_delete.__name__):
        apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert not _marker(left).exists() and read_session_record(db_uri=left.db_uri, session_id="build") is None
    assert factory_start.store_schema(database=left.database, db_uri=left.db_uri) == "at_heads"
    deferrals = [record.levelno for record in caplog.records if record.name == records_delete.__name__
                 and getattr(record, "event", None) == "factory_records_marker_deferred"]
    if live:
        assert _marker(own).exists() and own.database.read_bytes() == database
        assert factory_start.store_schema(database=own.database, db_uri=own.db_uri) == "behind"
        assert own.rows(sql="SELECT count(*) FROM factory_session_records WHERE session_id = 'build'") == [(1,)]
        assert deferrals == [logging.WARNING]
    else:
        assert not _marker(own).exists() and read_session_record(db_uri=own.db_uri, session_id="build") is None
        assert deferrals == []
    assert app_secret.SERVER_REFUSAL_PREFIX not in capfd.readouterr().err


def _close_the_stores_connections(*, store: FactoryHome) -> None:
    """Close every connection this process holds to the store, so its WAL folds into the database and goes."""
    dispose_engines()
    engine = db_session._engines.pop(store.db_uri, None)
    if engine is not None:
        engine.dispose()


@pytest.mark.sqlite_only
@pytest.mark.parametrize("entry", ["server", "dev_setup"])
@pytest.mark.parametrize("cut", ["before_the_rename", "after_the_rename"])
def test_a_served_store_settles_what_a_cut_off_copy_left_before_anything_opens_its_database(
    factory_home, empty_factory_database, cut, entry,
):
    """A start spawned without ``COWORK_PROCESS_QUARANTINE_BUCKET`` can apply the marker of the bucket its own
    process serves again on a migrated copy, and be cut off mid-swap, as when the updater stops a trial start.
    When that store serves again, its start settles what was left before its first look at the database: with the
    copy still there, the WAL goes back to its name and the copy goes, and once the copy was renamed over the
    database, the set-aside WAL goes. The store then serves every row its WAL held. The server's first step and
    ``run_dev_setup`` without the server each do it."""
    run_dev_setup()
    _close_the_stores_connections(store=factory_home)
    _leave_writes_in_the_wal(store=factory_home, statements=("UPDATE projects SET path = 'kept-in-the-wal'",))
    beside = factory_home.database.with_name
    _copy_beside(store=factory_home, name=MIGRATED_COPY)
    beside("cowork.db-shm").unlink(missing_ok=True)
    beside("cowork.db-wal").rename(beside("cowork.db-wal" + MIGRATED_COPY_SET_ASIDE_SUFFIX))
    if cut == "after_the_rename":
        beside(MIGRATED_COPY).rename(factory_home.database)
    assert _copy_files(store=factory_home)

    if entry == "server":
        factory_start.refuse_newer_data_at_start()
    run_dev_setup()

    assert _copy_files(store=factory_home) == []
    assert factory_home.rows(sql="SELECT path FROM projects") == [("kept-in-the-wal",)]


def _restore_files(*, store: FactoryHome, names: tuple[str, ...]) -> None:
    """Desktop main's restore files beside the store's database, each named by its suffix to the database's name.

    The copies hold bytes, not a database: the start reads only whether each name is there."""
    for suffix in names:
        path = store.database.with_name(store.database.name + suffix)
        if suffix == RESTORE_MARKER_SUFFIX:
            path.write_text(RestoreMarker(restored_at=datetime.now(UTC)).model_dump_json())
        else:
            path.write_bytes(b"copy")


@pytest.mark.sqlite_only
@pytest.mark.parametrize("files", [
    pytest.param((RESTORING_SUFFIX, BACKUP_SUFFIX), id="migration_intent_and_its_copy"),
    pytest.param((RESTORE_TEMP_SUFFIX, "-wal" + SET_ASIDE_SUFFIX), id="factory_swap_with_the_wal_aside"),
    pytest.param((RESTORE_TEMP_SUFFIX, "-journal" + SET_ASIDE_SUFFIX), id="factory_swap_with_the_journal_aside"),
])
def test_a_bucket_that_desktop_main_still_owes_a_restore_keeps_its_marker_and_logs_the_deferral(
    store, factory_work_item_project, caplog, files,
):
    """A start of the bucket's store took a copy, applied its marker and failed, and desktop main wrote the
    marker again and still owes the store the copy's restore: the app's migration copy under its restore
    intent, or the factory's restore copy whose swap began, since a companion is already aside. The copy holds
    the records, so a marker applied now would go, and the restore would bring them back with no marker left.
    The factory's restore marker, which desktop main also leaves, is left out here: the deferral reads the
    swap's own files."""
    bucket = _other_store(home=store.home / "orgs" / "_unresolved-x", app_chain=True)
    _ended(store=bucket, project=factory_work_item_project, session_id="build", prompt=MARKED_PROMPT)
    _marker(bucket).write_text(_asked_now())
    _restore_files(store=bucket, names=files)
    dispose_engines()

    with caplog.at_level(logging.WARNING, logger=records_delete.__name__):
        apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert _marker(bucket).exists()
    assert read_session_record(db_uri=bucket.db_uri, session_id="build") is not None
    assert _deletions_log(store=bucket) == []
    assert [record.levelno for record in caplog.records
            if getattr(record, "event", None) == "factory_records_marker_deferred"] == [logging.WARNING]


@pytest.mark.sqlite_only
@pytest.mark.parametrize("files", [
    pytest.param((RESTORE_MARKER_SUFFIX,), id="restore_marker_after_a_finished_swap"),
    pytest.param((RESTORE_MARKER_SUFFIX, RESTORE_TEMP_SUFFIX), id="factory_copy_whose_swap_never_began"),
    pytest.param((RESTORE_MARKER_SUFFIX, "-wal" + SET_ASIDE_SUFFIX), id="factory_swap_with_only_deletes_left"),
    pytest.param((RESTORING_SUFFIX,), id="migration_intent_with_no_copy"),
    pytest.param((BACKUP_SUFFIX,), id="migration_copy_with_no_intent"),
])
def test_a_bucket_that_no_restore_can_bring_back_has_its_marker_applied(
    store, factory_work_item_project, caplog, files,
):
    """Desktop main's restore files that outlive the restore, or that no restore puts back, hold no marker
    back: the factory's restore marker stays until the store's own next start, a copy whose swap never began
    is dropped, a swap whose copy is gone has only deletes left, and a migration intent with no copy leaves no
    copy to put back, whether the rename happened or the copy is gone. A bucket that is never served again
    would otherwise keep its marker and its records for good."""
    bucket = _other_store(home=store.home / "orgs" / "_unresolved-x", app_chain=True)
    _ended(store=bucket, project=factory_work_item_project, session_id="build", prompt=MARKED_PROMPT)
    _marker(bucket).write_text(_asked_now())
    _restore_files(store=bucket, names=files)
    dispose_engines()

    with caplog.at_level(logging.WARNING, logger=records_delete.__name__):
        apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert not _marker(bucket).exists()
    assert read_session_record(db_uri=bucket.db_uri, session_id="build") is None
    assert [line["operation"] for line in _deletions_log(store=bucket)] == ["marker"]
    assert [record for record in caplog.records
            if getattr(record, "event", None) == "factory_records_marker_deferred"] == []


@pytest.mark.sqlite_only
@pytest.mark.parametrize("names", ["the_database", "another_file"])
def test_a_migration_intent_with_no_copy_holds_the_marker_back_while_it_names_the_database(
    store, factory_work_item_project, caplog, names,
):
    """The app's restore renames its copy over the database before it drops its intent, so an intent with no
    copy that names the database as it stands means the rename happened, and desktop main drops the intent at
    the store's next spawn. A marker applied first would change the database, and desktop main would then refuse
    that spawn as backup-missing for good, so the marker waits. An intent that names another file holds nothing
    back, since desktop main refuses that restore whatever happens here."""
    bucket = _other_store(home=store.home / "orgs" / "_unresolved-x", app_chain=True)
    _ended(store=bucket, project=factory_work_item_project, session_id="build", prompt=MARKED_PROMPT)
    _marker(bucket).write_text(_asked_now())
    dispose_engines()
    found = bucket.database.stat()
    ino = found.st_ino if names == "the_database" else found.st_ino + 1
    bucket.database.with_name(bucket.database.name + RESTORING_SUFFIX).write_text(json.dumps(
        {"ino": str(ino), "size": str(found.st_size), "mtimeNs": str(found.st_mtime_ns)},
    ))

    with caplog.at_level(logging.WARNING, logger=records_delete.__name__):
        apply_pending_records_delete_at_start(db_uri=store.db_uri)

    deferrals = [(record.levelno, record.store_folder) for record in caplog.records
                 if getattr(record, "event", None) == "factory_records_marker_deferred"]
    if names == "the_database":
        assert _marker(bucket).exists() and bucket.database.stat().st_mtime_ns == found.st_mtime_ns
        assert read_session_record(db_uri=bucket.db_uri, session_id="build") is not None
        assert deferrals == [(logging.WARNING, "orgs/_unresolved-x")]
    else:
        assert not _marker(bucket).exists()
        assert read_session_record(db_uri=bucket.db_uri, session_id="build") is None
        assert deferrals == []


def _leave_a_hot_journal(*, store: FactoryHome) -> None:
    """Leave the database and its rollback journal as a build without the connection rules leaves them when it
    dies mid-write: the write spilled pages into the database file, and the journal holds the pages it replaced."""
    connection = sqlite3.connect(store.database, isolation_level=None)
    try:
        connection.execute("PRAGMA journal_mode=DELETE")
        connection.execute("PRAGMA cache_size=2")
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("CREATE TABLE killed_write (value TEXT)")
        for _ in range(50):
            connection.execute("INSERT INTO killed_write VALUES (?)", ("x" * 3000,))
        journal = store.database.with_name("cowork.db-journal").read_bytes()
        database = store.database.read_bytes()
        connection.execute("ROLLBACK")
    finally:
        connection.close()
    store.database.write_bytes(database)
    store.database.with_name("cowork.db-journal").write_bytes(journal)


@pytest.mark.sqlite_only
@pytest.mark.parametrize("journal", [False, True], ids=["no_journal", "hot_journal"])
def test_a_bucket_the_factory_lineage_never_ran_on_has_its_copies_and_its_marker_removed(store, caplog, journal):
    """A store the factory lineage never ran on holds no factory table, so it holds no factory record: its marker
    goes with the copies of its database, and the start logs that. A bucket that a build without the connection
    rules left with a hot rollback journal has the journal rolled back first, since no start of its own ever
    does, and the read-only look can't read past it."""
    home = store.home / "orgs" / "_unresolved-x"
    home.mkdir(parents=True)
    bucket = FactoryHome(home=home, database=home / "cowork.db", db_uri=f"sqlite:///{home / 'cowork.db'}")
    run_schema_migrations(get_engine(bucket.db_uri), bucket.db_uri)
    db_session._engines.pop(bucket.db_uri).dispose()
    _marker(bucket).write_text(_asked_now())
    backup = home / ("cowork.db" + FACTORY_BACKUP_SUFFIX)
    _copy_beside(store=bucket, name=backup.name)
    if journal:
        _leave_a_hot_journal(store=bucket)

    with caplog.at_level(logging.WARNING, logger=records_delete.__name__):
        apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert not _marker(bucket).exists() and not backup.exists()
    assert not bucket.database.with_name("cowork.db-journal").exists()
    assert bucket.rows(sql="SELECT count(*) FROM sqlite_master WHERE name = 'killed_write'") == [(0,)]
    assert _deletions_log(store=bucket) == []
    assert [(record.levelno, record.store_folder) for record in caplog.records
            if getattr(record, "event", None) == "factory_records_marker_cleared"] == [
        (logging.WARNING, "orgs/_unresolved-x"),
    ]
    assert [record for record in caplog.records if record.levelno >= logging.ERROR] == []


@pytest.mark.sqlite_only
@pytest.mark.parametrize("folder", ["org-left", "_unresolved-live"])
def test_a_store_whose_marker_says_no_process_serves_it_again_is_applied_on_a_migrated_copy(
    store, factory_work_item_project, monkeypatch, caplog, folder,
):
    """Desktop main writes ``served_again`` false for an organization the person left, and a start then treats
    that store as a quarantine bucket: behind this build's heads, its marker applies on a migrated copy and
    every file of it loses the text. The bucket the spawning process makes stays that process's own whatever
    its marker says, so behind the heads it waits, as an organization's store does."""
    monkeypatch.setenv(PROCESS_QUARANTINE_BUCKET_ENV, "_unresolved-live")
    other = _other_store(home=store.home / "orgs" / folder, app_chain=True)
    _ended(store=other, project=factory_work_item_project, session_id="build", prompt=MARKED_PROMPT)
    _marker(other).write_text(_asked_now(served_again=False))
    dispose_engines()
    _one_revision_behind(store=other, lineage="app")

    with caplog.at_level(logging.WARNING, logger=records_delete.__name__):
        apply_pending_records_delete_at_start(db_uri=store.db_uri)

    deferrals = [record.store_folder for record in caplog.records
                 if getattr(record, "event", None) == "factory_records_marker_deferred"]
    if folder == "org-left":
        assert not _marker(other).exists() and read_session_record(db_uri=other.db_uri, session_id="build") is None
        assert factory_start.store_schema(database=other.database, db_uri=other.db_uri) == "at_heads"
        assert _files_under(store=other, text=MARKED_PROMPT) == [] and _copy_files(store=other) == []
        assert deferrals == []
    else:
        assert _marker(other).exists()
        assert factory_start.store_schema(database=other.database, db_uri=other.db_uri) == "behind"
        assert deferrals == ["orgs/_unresolved-live"]
        # The server's log keeps only the fields the JSON formatter allows, so the rendered line must name the store.
        [deferral] = [record for record in caplog.records
                      if getattr(record, "event", None) == "factory_records_marker_deferred"]
        monkeypatch.setenv("LOG_FORMAT", "json")
        assert json.loads(make_formatter().format(deferral))["store_folder"] == "orgs/_unresolved-live"


def _copy_beside(*, store: FactoryHome, name: str) -> None:
    """A snapshot of the store's database, which holds whatever the database holds, at ``name`` beside it."""
    connection = sqlite3.connect(f"{store.database.as_uri()}?mode=ro", uri=True, autocommit=True)
    try:
        connection.execute("VACUUM INTO ?", (str(store.database.with_name(name)),))
    finally:
        connection.close()


@pytest.mark.sqlite_only
@pytest.mark.parametrize("leftover", [
    pytest.param("cowork.db" + FACTORY_BACKUP_SUFFIX, id="factory_backup"),
    pytest.param("cowork.db" + FACTORY_BACKUP_TEMP_SUFFIX, id="factory_backup_temp"),
    pytest.param("cowork.db" + BACKUP_SUFFIX, id="migration_copy_with_no_intent"),
    pytest.param("cowork.db" + TEMP_SUFFIX, id="migration_copy_temp"),
    pytest.param("cowork.db" + RESTORE_TEMP_SUFFIX, id="factory_restore_copy_with_nothing_set_aside"),
    pytest.param("cowork.db-wal" + SET_ASIDE_SUFFIX, id="set_aside_wal_with_no_restore_copy"),
    pytest.param("cowork.db-journal" + SET_ASIDE_SUFFIX, id="set_aside_journal_with_no_restore_copy"),
    pytest.param("cowork.db-shm" + SET_ASIDE_SUFFIX, id="set_aside_shm_with_no_restore_copy"),
])
def test_another_stores_copies_that_hold_the_deleted_text_go_with_its_marker(
    store, factory_work_item_project, leftover,
):
    """A copy of a store's database that no restore can put back still holds the records its marker deletes:
    the factory's backup and its temp, the app's migration copy and its temp with no restore intent, the
    factory's restore copy whose swap never began, and a companion set aside by a swap whose copy is gone. Once
    the marker's delete committed, each goes before the marker does, so no file of the store holds the text."""
    bucket = _other_store(home=store.home / "orgs" / "_unresolved-x", app_chain=True)
    _ended(store=bucket, project=factory_work_item_project, session_id="build", prompt=MARKED_PROMPT)
    _marker(bucket).write_text(_asked_now())
    dispose_engines()
    _copy_beside(store=bucket, name=leftover)
    assert _files_holding(store=bucket, text=MARKED_PROMPT) == sorted(["cowork.db", leftover])

    apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert not _marker(bucket).exists()
    assert _files_holding(store=bucket, text=MARKED_PROMPT) == []


@pytest.mark.sqlite_only
def test_a_backup_copy_whose_removal_fails_leaves_the_other_copies_removed(store, factory_work_item_project):
    """Each of the served store's backup copies goes whatever another's removal does, and the delete then
    raises the committed delete's failure, so a retry tries the one that stayed."""
    item = _item(store=store, project=factory_work_item_project)
    _end_agent(store=store, turn=_measured(store=store, item=item, session_id="build", first=True))
    (store.home / ("cowork.db" + FACTORY_BACKUP_TEMP_SUFFIX)).mkdir()
    copies = [store.home / ("cowork.db" + FACTORY_BACKUP_SUFFIX), store.home / ("cowork.db" + BACKUP_SUFFIX)]
    for copy in copies:
        copy.write_bytes(b"copy")

    with pytest.raises(RecordsDeleteCleanupFailed) as failed:
        delete_all_records(db_uri=store.db_uri, user_id=OWNER)

    assert failed.value.scrubbed and isinstance(failed.value.__cause__, OSError)
    assert [copy.name for copy in copies if copy.exists()] == []
    assert read_session_record(db_uri=store.db_uri, session_id="build") is None


@pytest.mark.sqlite_only
def test_a_copy_whose_removal_fails_keeps_the_marker_for_the_next_start(
    store, factory_work_item_project, monkeypatch, caplog,
):
    """The marker goes only once the store's copies are gone, so a later start removes a copy that one start
    could not."""
    bucket = _other_store(home=store.home / "orgs" / "_unresolved-x", app_chain=True)
    _ended(store=bucket, project=factory_work_item_project, session_id="build", prompt=MARKED_PROMPT)
    _marker(bucket).write_text(_asked_now())
    dispose_engines()
    _copy_beside(store=bucket, name="cowork.db" + FACTORY_BACKUP_SUFFIX)

    def held(**_) -> None:
        raise PermissionError("the copy is held")

    # Only this patch is undone below, so the next start still reads the fixture's COWORK_HOME as the account root.
    with monkeypatch.context() as patched, caplog.at_level(logging.ERROR, logger=records_delete.__name__):
        patched.setattr(records_delete, "_remove_backup_copies", held)
        apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert _marker(bucket).exists()
    assert _files_holding(store=bucket, text=MARKED_PROMPT) == ["cowork.db" + FACTORY_BACKUP_SUFFIX]
    assert [record.error_class for record in caplog.records if record.name == records_delete.__name__
            and getattr(record, "event", None) == "factory_records_marker_failed"] == ["PermissionError"]

    apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert not _marker(bucket).exists()
    assert _files_holding(store=bucket, text=MARKED_PROMPT) == []


@pytest.mark.sqlite_only
@pytest.mark.parametrize("schema", ["at_heads", "behind"])
def test_a_step_that_fails_after_another_stores_delete_leaves_no_copy_that_holds_the_text(
    store, factory_work_item_project, monkeypatch, caplog, schema,
):
    """Once another store's delete committed, the copies of its database that hold the deleted text go in the same
    start, whatever the other steps after the delete do: the factory's backup, and for a bucket brought to this
    build's heads on a copy, the old WAL that the swap set aside. Here an engine agent's Code task can't be
    removed, so the marker stays for a later start, and still no file under the store holds the text."""
    bucket = _other_store(home=store.home / "orgs" / "_unresolved-x", app_chain=True)
    _ended(store=bucket, project=factory_work_item_project, session_id="build", prompt=MARKED_PROMPT)
    _ended(store=bucket, project=factory_work_item_project, session_id="engine-task", harness="codex_engine")
    _engine_task(root=bucket.home / "coding", session_id="engine-task", thread_id="thread-1")
    _marker(bucket).write_text(_asked_now())
    dispose_engines()
    if schema == "behind":
        _one_revision_behind(store=bucket, lineage="app")
        _leave_writes_in_the_wal(store=bucket, statements=_KILLED_WRITES)
    _copy_beside(store=bucket, name="cowork.db" + FACTORY_BACKUP_SUFFIX)
    assert "cowork.db" + FACTORY_BACKUP_SUFFIX in _files_under(store=bucket, text=MARKED_PROMPT)

    def locked(**_) -> None:
        raise PermissionError("operation not permitted")

    monkeypatch.setattr(records_delete, "_remove_engine_files", locked)
    with caplog.at_level(logging.ERROR, logger=records_delete.__name__):
        apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert read_session_record(db_uri=bucket.db_uri, session_id="build") is None
    assert _files_under(store=bucket, text=MARKED_PROMPT) == []
    assert _copy_files(store=bucket) == []
    assert _marker(bucket).exists()
    assert [record.error_class for record in caplog.records if record.name == records_delete.__name__
            and getattr(record, "event", None) == "factory_records_marker_failed"] == ["PermissionError"]


@pytest.mark.sqlite_only
def test_a_copy_removal_that_fails_still_lets_the_other_copies_go(
    store, factory_work_item_project, monkeypatch, caplog,
):
    """Each removal of the copies step runs whatever another does. When a bucket's factory backup can't be
    removed, the old WAL that its swap set aside still goes in the same start, and the marker stays for the
    backup."""
    bucket = _other_store(home=store.home / "orgs" / "_unresolved-x", app_chain=True)
    _ended(store=bucket, project=factory_work_item_project, session_id="build", prompt=MARKED_PROMPT)
    _marker(bucket).write_text(_asked_now())
    dispose_engines()
    _one_revision_behind(store=bucket, lineage="app")
    _leave_writes_in_the_wal(store=bucket, statements=_KILLED_WRITES)
    _copy_beside(store=bucket, name="cowork.db" + FACTORY_BACKUP_SUFFIX)

    def held(**_) -> None:
        raise PermissionError("the copy is held")

    with monkeypatch.context() as patched, caplog.at_level(logging.ERROR, logger=records_delete.__name__):
        patched.setattr(records_delete, "_remove_backup_copies", held)
        apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert read_session_record(db_uri=bucket.db_uri, session_id="build") is None
    assert _files_under(store=bucket, text=MARKED_PROMPT) == ["cowork.db" + FACTORY_BACKUP_SUFFIX]
    assert _copy_files(store=bucket) == []
    assert _marker(bucket).exists()
    assert [record.error_class for record in caplog.records if record.name == records_delete.__name__
            and getattr(record, "event", None) == "factory_records_marker_failed"] == ["PermissionError"]


@pytest.mark.sqlite_only
def test_a_bucket_whose_marker_fails_keeps_it_and_the_start_goes_on(
    store, factory_work_item_project, monkeypatch, caplog,
):
    """One store's failure logs its error's class, and the served store's own steps still run."""
    bucket = _other_store(home=store.home / "orgs" / "_unresolved-x", app_chain=True)
    _ended(store=bucket, project=factory_work_item_project, session_id="build")
    _marker(bucket).write_text(_asked_now())
    checkpoints: list[str] = []
    monkeypatch.setattr(records_delete, "checkpoint_truncate", lambda *, db_uri: checkpoints.append(db_uri))

    def locked(**_):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(records_delete, "_delete_all", locked)
    with caplog.at_level(logging.ERROR, logger=records_delete.__name__):
        apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert _marker(bucket).exists()
    assert [record.error_class for record in caplog.records
            if getattr(record, "event", None) == "factory_records_marker_failed"] == ["OperationalError"]
    assert checkpoints == [store.db_uri]
    assert bucket.db_uri not in write_path._engines


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="POSIX modes, enforced for non-root")
@pytest.mark.parametrize(("served_at", "locked", "mode"), [
    pytest.param(".", "orgs/_locked", 0, id="a_store_folder"),
    pytest.param(".", "orgs", 0, id="orgs"),
    pytest.param("orgs/served", "orgs", 0o100, id="orgs_that_the_served_store_under_it_can_cross_but_not_list"),
])
def test_a_folder_the_start_cannot_read_skips_only_the_stores_it_holds(
    factory_work_item_project, tmp_path, monkeypatch, caplog, served_at, locked, mode,
):
    """A store's folder under ``orgs`` that the start can't read skips that store alone, and an ``orgs`` it
    can't list skips only the stores in it. That holds when the served store is one of them, whose start can
    still cross ``orgs`` to reach its own folder: the account root's own store still has its marker applied.
    Each logs its error's class, and the served store's own marker, checkpoint and engine sweep still run."""
    account = tmp_path / "account"
    root = _other_store(home=account, app_chain=True)
    monkeypatch.setenv("COWORK_HOME", str(account))
    served = root if served_at == "." else _other_store(home=account / served_at, app_chain=True)
    (account / "orgs" / "_locked").mkdir(parents=True, exist_ok=True)
    bucket = _other_store(home=account / "orgs" / "_unresolved-x", app_chain=True)
    stores = {each.db_uri: each for each in (root, served, bucket)}
    for each in stores.values():
        _ended(store=each, project=factory_work_item_project, session_id="build")
        _marker(each).write_text(_asked_now())
    dispose_engines()
    ran: list[tuple[str, str]] = []

    def recorded(name: str):
        step = getattr(records_delete, name)

        def run(*, db_uri: str, **options) -> None:
            ran.append((name, db_uri))
            step(db_uri=db_uri, **options)

        return run

    for name in ("checkpoint_truncate", "remove_ended_engine_files"):
        monkeypatch.setattr(records_delete, name, recorded(name))
    folder = account / locked
    folder.chmod(mode)
    try:
        with caplog.at_level(logging.ERROR, logger=records_delete.__name__):
            apply_pending_records_delete_at_start(db_uri=served.db_uri)
    finally:
        folder.chmod(0o700)

    assert [name for name, db_uri in ran if db_uri == served.db_uri] == [
        "checkpoint_truncate", "remove_ended_engine_files",
    ]
    assert [record.error_class for record in caplog.records
            if getattr(record, "event", None) == "factory_records_marker_failed"] == ["PermissionError"]
    # The served store and the account root's store always had their markers applied, and a bucket the start
    # could list too.
    applied = {served.db_uri, root.db_uri} | ({bucket.db_uri} if locked != "orgs" else set())
    assert {uri for uri, each in stores.items() if not _marker(each).exists()} == applied
    assert {uri for uri, each in stores.items()
            if read_session_record(db_uri=uri, session_id="build") is None} == applied


@pytest.mark.skipif(os.name == "nt", reason="a POSIX link stands for a linked COWORK_HOME")
def test_a_linked_account_root_has_its_marker_applied_at_an_organizations_start(
    factory_work_item_project, tmp_path, monkeypatch,
):
    """``COWORK_HOME`` may be a link, and the account root's own store is reached through it, so the start of an
    organization's store applies the root's marker and leaves no file of the root holding the deleted text."""
    real = tmp_path / "real-account"
    _other_store(home=real, app_chain=True)
    account = tmp_path / "account"
    account.symlink_to(real, target_is_directory=True)
    monkeypatch.setenv("COWORK_HOME", str(account))
    root = FactoryHome(home=account, database=account / "cowork.db", db_uri=f"sqlite:///{account / 'cowork.db'}")
    served = _other_store(home=account / "orgs" / "served", app_chain=True)
    for each in (root, served):
        _ended(store=each, project=factory_work_item_project, session_id="build", prompt=MARKED_PROMPT)
        _marker(each).write_text(_asked_now())
    dispose_engines()

    apply_pending_records_delete_at_start(db_uri=served.db_uri)

    assert not _marker(root).exists()
    assert read_session_record(db_uri=root.db_uri, session_id="build") is None
    assert _files_holding(store=root, text=MARKED_PROMPT) == []


@pytest.mark.sqlite_only
@pytest.mark.parametrize("unchecked", ["_unchecked-a", "_unchecked-z"])
def test_an_entry_under_orgs_that_cannot_be_checked_skips_that_store_alone(
    store, factory_work_item_project, monkeypatch, caplog, unchecked,
):
    """An entry of ``orgs`` whose check fails, before or after a bucket in the listing, logs its error's class
    and is skipped, and the start still applies the bucket's marker."""
    bucket = _other_store(home=store.home / "orgs" / "_unresolved-x", app_chain=True)
    _ended(store=bucket, project=factory_work_item_project, session_id="build")
    _marker(bucket).write_text(_asked_now())
    (store.home / "orgs" / unchecked).mkdir()
    dispose_engines()
    is_dir = Path.is_dir

    def failing(path: Path) -> bool:
        if path.name == unchecked:
            raise PermissionError("operation not permitted")
        return is_dir(path)

    with monkeypatch.context() as patched, caplog.at_level(logging.ERROR, logger=records_delete.__name__):
        patched.setattr(Path, "is_dir", failing)
        apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert not _marker(bucket).exists()
    assert read_session_record(db_uri=bucket.db_uri, session_id="build") is None
    assert [record.error_class for record in caplog.records
            if getattr(record, "event", None) == "factory_records_marker_failed"] == ["PermissionError"]


class OpenEngineBucket(NamedTuple):
    """A quarantine bucket whose engine agent's launch is still open (``_bucket_with_an_open_engine_launch``)."""

    store: FactoryHome
    #: The Code task's rollouts, archived and not.
    rollouts: list[Path]
    #: The Code task's control-plane record.
    control: Path
    #: The agent's event envelope, with its source, as ``_launch`` returns it.
    turn: dict


def _bucket_with_an_open_engine_launch(*, store, folder: str = "_unresolved-x") -> OpenEngineBucket:
    """A quarantine bucket whose engine agent nobody ended, so its launch on a work item is still open, as a
    quit leaves it, with its first turn running, its Code task in the bucket's own Code root and the bucket's
    marker. With another ``folder`` under ``orgs``, the store is an organization's."""
    return _store_with_an_open_engine_launch(home=store.home / "orgs" / folder)


def _store_with_an_open_engine_launch(*, home: Path) -> OpenEngineBucket:
    """Another store in ``home`` whose engine agent nobody ended (``_bucket_with_an_open_engine_launch``)."""
    bucket = _other_store(home=home, app_chain=True)
    with Session(get_engine(bucket.db_uri)) as session:
        project = Project(name="alpha", path=str(bucket.home / "projects" / "alpha"))
        session.add(project)
        session.commit()
        project_id = str(project.id)
    item = _item(store=bucket, project=project_id)
    turn = _launch(store=bucket, item=item, session_id="engine-task", agent="build", harness="codex_engine",
                   first=True)
    rollouts = _engine_task(root=bucket.home / "coding", session_id="engine-task", thread_id="thread-1")
    control = _control_task(root=bucket.home / "coding", task_id="engine-task")
    _marker(bucket).write_text(_asked_now())
    dispose_engines()
    return OpenEngineBucket(store=bucket, rollouts=rollouts, control=control, turn=turn)


@pytest.mark.sqlite_only
def test_a_buckets_engine_agent_whose_launch_is_still_open_loses_its_code_task(
    store, tmp_path, monkeypatch, codex,
):
    """No process runs on a bucket, so none of its agents runs, and its engine agent's Code task goes with its
    records although its launch is still open: the task's folder, its control-plane task and its rollouts, and
    Codex deletes its thread through a short-lived app-server. It keeps its launch event and gets an empty
    record, as any open launch does, its mark clears, and the marker goes."""
    served_coding, runtime = _running_coding(root=tmp_path / "coding")
    monkeypatch.setattr(records_delete, "running_coding_service", lambda: served_coding)
    bucket, rollouts, control, _ = _bucket_with_an_open_engine_launch(store=store)

    apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert not (bucket.home / "coding" / "sessions" / "engine-task").exists() and not control.exists()
    assert [path for path in rollouts if path.exists()] == []
    assert codex.deleted == [("thread-1", ["engine-task"])] and codex.scrubbed == [bucket.home / "coding"]
    assert (runtime.deleted, runtime.is_closed) == ([], False)
    assert _event_kinds(store=bucket, session_id="engine-task") == ["session.launching"]
    assert read_session_record(db_uri=bucket.db_uri, session_id="engine-task") is not None
    # With its task gone the agent can't run another turn, so its row says its records were deleted. The row was
    # Working when the store last served, and went idle, since the delete removed its open turn's start.
    row = _row(store=bucket, session_id="engine-task")
    assert (row.state, row.turn_index, row.engine_files_pending, row.records_deleted) == ("idle", None, False, True)
    assert not _marker(bucket).exists()


@pytest.mark.sqlite_only
def test_a_later_start_that_serves_the_bucket_runs_and_end_agent_finds_nothing_left_to_remove(
    store, monkeypatch, codex,
):
    """A start that later serves the bucket, as after the person rejoins that organization, meets the engine
    agent with its launch open and its Code task gone. The start, the bucket's coding service and its engine
    event adapter run without the task, and End agent ends the agent and finds nothing left to remove. The row
    says its records were deleted before End and after it, so the agent's tab shows that line in place of a chat
    that can't open."""
    bucket = _bucket_with_an_open_engine_launch(store=store).store
    apply_pending_records_delete_at_start(db_uri=store.db_uri)
    engine = FakeEngine()
    engine.id = "codex"
    coding = service_with(bucket.home, engine, factory_db_uri=bucket.db_uri)
    monkeypatch.setattr(records_delete, "running_coding_service", lambda: coding)
    monkeypatch.setattr(session_end, "get_coding_service", lambda: coding)
    window = "SELECT through_seq FROM engine_adapter_windows WHERE session_id = ?"
    try:
        apply_pending_records_delete_at_start(db_uri=bucket.db_uri)
        coding.engine_events.drain(session_id="engine-task")
        assert coding.store.list_sessions() == []
        assert bucket.rows(sql=window, parameters=("engine-task",)) == [(None,)]
        assert _row(store=bucket, session_id="engine-task").records_deleted is True

        session_end.end_session(db_uri=bucket.db_uri, session_id="engine-task")
        coding.engine_events.drain(session_id="engine-task")
    finally:
        # The adapter's thread stops before the store's connections close.
        coding.close_all()

    row = _row(store=bucket, session_id="engine-task")
    assert (row.state, row.engine_files_pending, row.records_deleted) == ("done", False, True)
    assert "session.ended" in _event_kinds(store=bucket, session_id="engine-task")
    # The end closed the launch's window in the Code log, which the task's absence leaves empty.
    assert bucket.rows(sql=window, parameters=("engine-task",)) == [(0,)]
    assert not (bucket.home / "coding" / "sessions" / "engine-task").exists()
    assert codex.deleted == [("thread-1", ["engine-task"])] and codex.scrubbed == [bucket.home / "coding"]


@pytest.mark.sqlite_only
def test_a_kept_marker_applied_again_leaves_the_record_it_seeded_for_an_open_launch(
    store, factory_work_item_project, monkeypatch, caplog, codex,
):
    """A bucket keeps its marker while another engine agent's Code task can't be removed, and each start applies
    it again. The engine agent whose launch is still open lost its records and its Code task at the first
    application, which seeded its empty record and run rollup. The later applications find nothing recorded
    since, so they neither delete nor seed it again, and write no WARNING line and no ``records-deletions.jsonl``
    line for it."""
    bucket = _bucket_with_an_open_engine_launch(store=store).store
    _ended(store=bucket, project=factory_work_item_project, session_id="stuck", harness="codex_engine")
    _engine_task(root=bucket.home / "coding", session_id="stuck", thread_id="thread-9")
    _marker(bucket).write_text(_asked_now())
    dispose_engines()
    remove = records_delete._remove_engine_files

    def stuck(*, session_id: str, **kwargs) -> None:
        if session_id == "stuck":
            raise PermissionError("operation not permitted")
        remove(session_id=session_id, **kwargs)

    monkeypatch.setattr(records_delete, "_remove_engine_files", stuck)
    seeded = _counted_reseeds(monkeypatch=monkeypatch)

    with caplog.at_level(logging.WARNING, logger=records_delete.__name__):
        for _ in range(3):
            apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert _marker(bucket).exists()
    assert seeded == ["engine-task"]
    assert _deleted_lines(caplog=caplog) == ["engine-task", "stuck"]
    assert [(line["operation"], line["session_id"]) for line in _deletions_log(store=bucket)] == [
        ("marker", "engine-task"), ("marker", "stuck"),
    ]
    assert read_session_record(db_uri=bucket.db_uri, session_id="engine-task") is not None
    row = _row(store=bucket, session_id="engine-task")
    assert (row.engine_files_pending, row.records_deleted) == (False, True)
    assert _row(store=bucket, session_id="stuck").engine_files_pending is True


@pytest.mark.sqlite_only
@pytest.mark.parametrize("turn", ["running", "ended"])
def test_stop_and_end_agent_keep_the_flag_of_a_buckets_engine_agent_whose_task_went(
    store, monkeypatch, codex, turn,
):
    """At a later start that serves the bucket, Stop on the engine agent whose Code task went moves its row and
    keeps ``records_deleted``. The delete left the row idle whether its turn was running or had ended, since it
    removed the turn's start, so Stop stops the agent at once. End agent then ends it, and the flag stays."""
    bucket = _bucket_with_an_open_engine_launch(store=store)
    if turn == "ended":
        _end(store=bucket.store, turn=bucket.turn)
    apply_pending_records_delete_at_start(db_uri=store.db_uri)
    coding, _ = _running_coding(root=bucket.store.home / "coding", cancel=lambda session_id: None)
    monkeypatch.setattr(records_delete, "running_coding_service", lambda: coding)
    monkeypatch.setattr(session_end, "get_coding_service", lambda: coding)
    apply_pending_records_delete_at_start(db_uri=bucket.store.db_uri)
    assert _row(store=bucket.store, session_id="engine-task").records_deleted is True

    request_stops(db_uri=bucket.store.db_uri, owner=OWNER, request=StopRequest(session_id="engine-task"))

    stopped = _row(store=bucket.store, session_id="engine-task")
    assert (stopped.line_code, stopped.records_deleted) == ("stopped", True)
    session_end.end_session(db_uri=bucket.store.db_uri, session_id="engine-task")
    ended = _row(store=bucket.store, session_id="engine-task")
    assert (ended.state, ended.engine_files_pending, ended.records_deleted) == ("done", False, True)


@pytest.mark.sqlite_only
def test_another_stores_marker_stays_until_its_engine_sweep_leaves_no_marked_agent(
    store, factory_work_item_project, monkeypatch, caplog, codex,
):
    """A delete that ran while the bucket's store served removed an engine agent's events and failed to
    remove its Code task, so the bucket's marker no longer finds the agent and only the bucket's engine sweep
    removes the task. A sweep that fails keeps the marker, which the next start applies again: it deletes
    nothing new, the sweep removes the task, and the marker goes."""
    bucket = _other_store(home=store.home / "orgs" / "_unresolved-x", app_chain=True)
    _ended(store=bucket, project=factory_work_item_project, session_id="engine-task", harness="codex_engine")
    rollouts = _engine_task(root=bucket.home / "coding", session_id="engine-task", thread_id="thread-1")
    remove = records_delete._remove_engine_files

    def locked(**_):
        raise PermissionError("operation not permitted")

    monkeypatch.setattr(records_delete, "_remove_engine_files", locked)
    with pytest.raises(RecordsDeleteCleanupFailed) as failed:
        delete_all_records(db_uri=bucket.db_uri, user_id=OWNER)
    assert type(failed.value.__cause__) is PermissionError
    assert _event_kinds(store=bucket, session_id="engine-task") == []
    _marker(bucket).write_text(_asked_now())
    _ended(store=bucket, project=factory_work_item_project, session_id="after")
    dispose_engines()

    with caplog.at_level(logging.WARNING, logger=records_delete.__name__):
        apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert _marker(bucket).exists() and (bucket.home / "coding" / "sessions" / "engine-task").exists()
    assert _row(store=bucket, session_id="engine-task").engine_files_pending is True
    assert [record.levelno for record in caplog.records
            if getattr(record, "event", None) == "factory_records_marker_kept"] == [logging.WARNING]

    monkeypatch.setattr(records_delete, "_remove_engine_files", remove)
    apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert not _marker(bucket).exists() and not (bucket.home / "coding" / "sessions" / "engine-task").exists()
    assert [path for path in rollouts if path.exists()] == []
    # Codex deletes the thread before the files go, so both starts asked it.
    assert codex.deleted == [("thread-1", ["engine-task"])] * 2
    row = _row(store=bucket, session_id="engine-task")
    assert (row.engine_files_pending, row.records_deleted) == (False, True)
    # The agent that started after the person asked kept its records through both applications.
    assert read_session_record(db_uri=bucket.db_uri, session_id="after") is not None
    assert [line["operation"] for line in _deletions_log(store=bucket)] == ["all"]


@pytest.mark.sqlite_only
def test_a_served_delete_removes_the_backup_copies(store, factory_work_item_project):
    item = _item(store=store, project=factory_work_item_project)
    _end_agent(store=store, turn=_measured(store=store, item=item, session_id="build", first=True))
    copies = ["cowork.db.factory-backup", "cowork.db.factory-backup.tmp", "cowork.db.pre-migration",
              "cowork.db.pre-migration.tmp"]
    for name in copies:
        (store.home / name).write_bytes(b"copy")

    delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="build")

    assert [name for name in copies if (store.home / name).exists()] == []


def test_a_restore_in_progress_keeps_the_pre_migration_copy(store, factory_work_item_project):
    item = _item(store=store, project=factory_work_item_project)
    _end_agent(store=store, turn=_measured(store=store, item=item, session_id="build", first=True))
    (store.home / "cowork.db.pre-migration").write_bytes(b"copy")
    (store.home / "cowork.db.pre-migration.restoring").write_bytes(b"intent")

    delete_all_records(db_uri=store.db_uri, user_id=OWNER)

    assert (store.home / "cowork.db.pre-migration").exists()


# --- Engine files ---------------------------------------------------------------


@pytest.fixture(autouse=True)
def codex(monkeypatch):
    """Codex in place of the real app-server: each thread it was asked to delete, with the Code
    task folders still there then, the threads of each app-server it started (``asks``), and the
    Code roots whose stores it rewrote. A thread in ``kept``
    is one Codex can't be shown to have deleted, and ``clean`` is what each scrub answers."""
    calls = SimpleNamespace(deleted=[], asks=[], scrubbed=[])

    def delete_threads(*, cowork_root: Path, thread_ids) -> list[str]:
        folders = sorted(path.name for path in (cowork_root / "sessions").iterdir())
        calls.deleted += [(thread_id, folders) for thread_id in thread_ids]
        if thread_ids:
            # No app-server starts for no thread.
            calls.asks.append(list(thread_ids))
        return [thread_id for thread_id in thread_ids if thread_id in calls.kept]

    def scrub_stores(*, cowork_root: Path) -> bool:
        calls.scrubbed.append(cowork_root)
        return calls.clean

    calls.kept, calls.clean = set(), True
    monkeypatch.setattr(records_delete.codex_threads, "delete_threads", delete_threads)
    monkeypatch.setattr(records_delete.codex_threads, "scrub_stores", scrub_stores)
    return calls


@pytest.fixture
def coding_root(tmp_path, monkeypatch) -> Path:
    """A fake Code store, with no coding service running."""
    root = tmp_path / "coding"
    monkeypatch.setattr(records_delete, "desktop_coding_root", lambda: root)
    monkeypatch.setattr(records_delete, "running_coding_service", lambda: None)
    return root


def _engine_task(*, root: Path, session_id: str, thread_id: str, text: str = "{}") -> list[Path]:
    """A Code task with its Codex thread's rollouts, archived and not, each holding ``text``; returns the rollouts."""
    CodingStore(root).save_session(CodingSession(
        id=session_id, title="task", engine_id="codex", engine_adapter_version="1", model="gpt",
        source_path=str(root), workspace_path=str(root), workspace_kind=WorkspaceKind.direct_folder,
        engine_session_id=thread_id, factory_owned=True,
    ))
    rollouts = [
        root / "codex-home" / "sessions" / "2026" / "12" / "06" / f"rollout-2026-12-06T10-00-00-{thread_id}.jsonl",
        root / "codex-home" / "archived_sessions" / f"rollout-2026-12-05T09-00-00-{thread_id}.jsonl.zst",
    ]
    for rollout in rollouts:
        rollout.parent.mkdir(parents=True, exist_ok=True)
        rollout.write_text(text)
    return rollouts


def _control_task(*, root: Path, task_id: str) -> Path:
    """The Code task's control-plane record, which holds its start line; returns its file."""
    LocalControlPlaneStore(root).save_task(CodeTask(id=task_id, title="task", prompt=MARKED_PROMPT))
    return root / "control" / "tasks" / f"{task_id}.json"


def test_an_ended_engine_agent_loses_its_task_folder_and_rollout(store, factory_work_item_project, coding_root,
                                                                   codex):
    item = _item(store=store, project=factory_work_item_project)
    turn = _launch(store=store, item=item, session_id="engine-task", agent="build", harness="codex_engine", first=True)
    _end_agent(store=store, turn=turn)
    rollouts = _engine_task(root=coding_root, session_id="engine-task", thread_id="thread-1")
    other = _engine_task(root=coding_root, session_id="other-task", thread_id="thread-2")
    control, other_control = (_control_task(root=coding_root, task_id=name) for name in ("engine-task", "other-task"))
    assert MARKED_PROMPT in control.read_text()
    snapshots = coding_root / "skill-library" / "snapshots"
    for name in ("engine-task", "other-task"):
        (snapshots / name / "start-work").mkdir(parents=True)
        (snapshots / name / "start-work" / "SKILL.md").write_text("The agent's skill.\n", encoding="utf-8")

    delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="engine-task")

    assert not (coding_root / "sessions" / "engine-task").exists()
    assert [path for path in rollouts if path.exists()] == []
    assert not control.exists()
    # Its skill snapshot goes with its task.
    assert not (snapshots / "engine-task").exists() and (snapshots / "other-task").exists()
    assert all(path.exists() for path in other) and (coding_root / "sessions" / "other-task").exists()
    assert other_control.exists()
    # Codex deleted the thread while the task's folder, which holds its profile, was still there.
    assert codex.deleted == [("thread-1", ["engine-task", "other-task"])] and codex.scrubbed == [coding_root]


def _running_coding(*, root: Path, refuse: bool = False, cancel=None):
    """A running coding service's parts a delete and End agent use, with an open runtime for ``engine-task``."""
    runtimes = RuntimeManager(root, registry=None, requests_for_session=lambda _: None)
    runtime = _Runtime(refuse=refuse)
    runtimes._runtimes["engine-task"] = runtime
    coding = SimpleNamespace(store=CodingStore(root), runtimes=runtimes,
                             control=SimpleNamespace(store=LocalControlPlaneStore(root)), cancel=cancel)
    return coding, runtime


class _Runtime:
    """An open engine runtime that records the thread it deletes and its close."""

    def __init__(self, *, refuse: bool = False) -> None:
        self.deleted: list[str] = []
        self.is_closed = False
        self.refuse = refuse

    def discard_unpublished_fork(self, thread_id: str) -> None:
        self.deleted.append(thread_id)
        if self.refuse:
            raise RuntimeError("app-server is gone")

    def close(self) -> None:
        self.is_closed = True


@pytest.mark.parametrize("refuse", [False, True])
def test_a_running_coding_service_deletes_the_thread_through_its_runtime(store, factory_work_item_project, tmp_path,
                                                                         monkeypatch, refuse, codex):
    """Codex deletes the thread through its runtime when it is open. After a refusal there, a
    short-lived app-server asks again, and the files still go by name."""
    root = tmp_path / "coding"
    rollouts = _engine_task(root=root, session_id="engine-task", thread_id="thread-1")
    coding, runtime = _running_coding(root=root, refuse=refuse)
    control = _control_task(root=root, task_id="engine-task")
    monkeypatch.setattr(records_delete, "running_coding_service", lambda: coding)
    item = _item(store=store, project=factory_work_item_project)
    turn = _launch(store=store, item=item, session_id="engine-task", agent="build", harness="codex_engine", first=True)
    _end_agent(store=store, turn=turn)

    delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="engine-task")

    assert (runtime.deleted, runtime.is_closed) == (["thread-1"], True)
    assert coding.runtimes.delete_threads_and_close("engine-task", ["thread-1"]) is False
    assert not (root / "sessions" / "engine-task").exists()
    assert [path for path in rollouts if path.exists()] == [] and not control.exists()
    assert codex.deleted == ([("thread-1", ["engine-task"])] if refuse else []) and codex.scrubbed == [root]


def test_a_running_engine_agent_keeps_its_files_until_its_end(store, factory_work_item_project, tmp_path,
                                                              monkeypatch, codex):
    """End agent removes them while the runtime is open, so Codex deletes the thread, and then the runtime closes."""
    root = tmp_path / "coding"
    item = _item(store=store, project=factory_work_item_project)
    _launch(store=store, item=item, session_id="engine-task", agent="build", harness="codex_engine", first=True)
    rollouts = _engine_task(root=root, session_id="engine-task", thread_id="thread-1")
    control = _control_task(root=root, task_id="engine-task")
    cancelled: list[str] = []
    coding, runtime = _running_coding(root=root, cancel=cancelled.append)
    monkeypatch.setattr(records_delete, "running_coding_service", lambda: coding)
    monkeypatch.setattr(session_end, "get_coding_service", lambda: coding)

    delete_all_records(db_uri=store.db_uri, user_id=OWNER)

    assert (root / "sessions" / "engine-task").exists() and all(path.exists() for path in rollouts)
    assert control.exists() and (runtime.deleted, runtime.is_closed) == ([], False)
    assert (codex.deleted, codex.scrubbed) == ([], [])
    row = _row(store=store, session_id="engine-task")
    assert (row.engine_files_pending, row.records_deleted) == (True, False)

    session_end.end_session(db_uri=store.db_uri, session_id="engine-task")

    assert cancelled == ["engine-task"]
    assert (runtime.deleted, runtime.is_closed) == (["thread-1"], True)
    assert (codex.deleted, codex.scrubbed) == ([], [root])
    assert not (root / "sessions" / "engine-task").exists() and not control.exists()
    assert [path for path in rollouts if path.exists()] == []
    row = _row(store=store, session_id="engine-task")
    # Its chat view went with its task, so its row now says its records were deleted.
    assert (row.engine_files_pending, row.records_deleted, row.state) == (False, True, "done")


def test_a_start_removes_the_files_an_ended_engine_agent_still_waits_on(store, factory_work_item_project,
                                                                        coding_root, codex):
    """An engine agent that reached Ended without End agent's removal, as through a failed launch."""
    item = _item(store=store, project=factory_work_item_project)
    turn = _launch(store=store, item=item, session_id="engine-task", agent="build", harness="codex_engine", first=True)
    _engine_task(root=coding_root, session_id="engine-task", thread_id="thread-1")
    delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    _end_agent(store=store, turn=turn)
    assert _row(store=store, session_id="engine-task").engine_files_pending is True
    still_running = _launch(store=store, item=item, session_id="other-task", agent="review",
                            harness="codex_engine", first=False)
    _engine_task(root=coding_root, session_id="other-task", thread_id="thread-2")
    with write_transaction(db_uri=store.db_uri) as session:
        stored = session.get(FactorySessionRow, "other-task")
        stored.projection = {**stored.projection, "engine_files_pending": True}
    assert still_running

    apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert not (coding_root / "sessions" / "engine-task").exists()
    assert codex.deleted == [("thread-1", ["engine-task", "other-task"])] and codex.scrubbed == [coding_root]
    ended = _row(store=store, session_id="engine-task")
    assert (ended.engine_files_pending, ended.records_deleted) == (False, True)
    # A running agent's files wait for its end.
    assert (coding_root / "sessions" / "other-task").exists()
    assert _row(store=store, session_id="other-task").engine_files_pending is True


@pytest.mark.sqlite_only
def test_the_served_marker_goes_once_its_delete_commits_and_a_later_sweep_removes_the_engine_agents_files(
    store, factory_work_item_project, coding_root, monkeypatch, caplog, codex,
):
    """The first start deletes every event of the ended agent and fails to remove its Code task. The delete
    committed and its scrub came out clean, so the marker goes: the store serves next, and a marker applied
    again would take what its sessions record from then on. The row's mark keeps the task for the next start's
    engine sweep, which removes it."""
    launch_without_item(store=store, project=factory_work_item_project, session_id="engine-task",
                        work_item_id=None, harness="codex_engine")
    _end_agent(store=store, turn={"user_id": OWNER, "project_id": factory_work_item_project,
                                  "session_id": "engine-task", "work_item_id": None, "harness": "codex_engine"})
    rollouts = _engine_task(root=coding_root, session_id="engine-task", thread_id="thread-1")
    control = _control_task(root=coding_root, task_id="engine-task")
    _marker(store).write_text(_asked_now())
    remove = records_delete._remove_engine_files

    def locked(**_):
        raise PermissionError("operation not permitted")

    monkeypatch.setattr(records_delete, "_remove_engine_files", locked)
    with caplog.at_level(logging.ERROR, logger=records_delete.__name__):
        apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert not _marker(store).exists() and _event_kinds(store=store, session_id="engine-task") == []
    assert (coding_root / "sessions" / "engine-task").exists() and control.exists()
    row = _row(store=store, session_id="engine-task")
    assert (row.engine_files_pending, row.records_deleted) == (True, True)
    assert [record.error_class for record in caplog.records if record.name == records_delete.__name__
            and getattr(record, "event", None) == "factory_records_marker_failed"] == ["PermissionError"]

    monkeypatch.setattr(records_delete, "_remove_engine_files", remove)
    apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert not (coding_root / "sessions" / "engine-task").exists() and not control.exists()
    assert [path for path in rollouts if path.exists()] == []
    # Codex deletes the thread before the files go, so each try asked it again: the marker's delete and the
    # engine sweep of the first start, and the engine sweep of the second.
    assert [line["session_id"] for line in _deletions_log(store=store)] == ["engine-task"]
    assert codex.deleted == [("thread-1", ["engine-task"])] * 3 and codex.scrubbed[-1] == coding_root
    row = _row(store=store, session_id="engine-task")
    assert (row.engine_files_pending, row.records_deleted) == (False, True)


@pytest.mark.parametrize("state", ["failed", "interrupted"])
def test_a_start_removes_the_files_of_a_marked_engine_agent_in_any_stopped_state(
    store, factory_work_item_project, coding_root, codex, state,
):
    """The sweep takes every marked row whose launch is closed, not only an Ended one."""
    item = _item(store=store, project=factory_work_item_project)
    turn = _launch(store=store, item=item, session_id="engine-task", agent="build", harness="codex_engine", first=True)
    _engine_task(root=coding_root, session_id="engine-task", thread_id="thread-1")
    delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    _end_agent(store=store, turn=turn)
    with write_transaction(db_uri=store.db_uri) as session:
        stored = session.get(FactorySessionRow, "engine-task")
        stored.projection = {**stored.projection, "state": state}
    assert _row(store=store, session_id="engine-task").engine_files_pending is True

    apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert not (coding_root / "sessions" / "engine-task").exists()
    assert codex.deleted == [("thread-1", ["engine-task"])]
    row = _row(store=store, session_id="engine-task")
    assert (row.engine_files_pending, row.records_deleted, row.state) == (False, True, state)


def test_one_agents_failed_removal_leaves_the_other_steps_running(store, factory_work_item_project, coding_root,
                                                                   monkeypatch, caplog):
    item = _item(store=store, project=factory_work_item_project)
    for name in ("engine-a", "engine-b"):
        turn = _launch(store=store, item=item, session_id=name, agent="build", harness="codex_engine",
                       first=name == "engine-a")
        _end_agent(store=store, turn=turn)
        _engine_task(root=coding_root, session_id=name, thread_id=f"thread-{name}")
    # A backup copy is a file beside a SQLite database, and a PostgreSQL store has none to remove.
    if store.database is not None:
        (store.home / "cowork.db.factory-backup").write_bytes(b"copy")
    remove = records_delete._remove_engine_files

    def fail_the_first(*, session_id, **kwargs):
        if session_id == "engine-a":
            raise PermissionError("operation not permitted")
        remove(session_id=session_id, **kwargs)

    monkeypatch.setattr(records_delete, "_remove_engine_files", fail_the_first)
    with caplog.at_level(logging.WARNING, logger=records_delete.__name__), pytest.raises(
        RecordsDeleteCleanupFailed,
    ) as failed:
        delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    assert type(failed.value.__cause__) is PermissionError and failed.value.scrubbed

    assert (coding_root / "sessions" / "engine-a").exists()
    assert not (coding_root / "sessions" / "engine-b").exists()
    # The agent whose task stayed keeps its mark, so a start removes the task later.
    assert [_row(store=store, session_id=name).engine_files_pending for name in ("engine-a", "engine-b")] == [
        True, False,
    ]
    if store.database is not None:
        assert not (store.home / "cowork.db.factory-backup").exists()
    if _logs_deletions(store):
        assert sorted(line["session_id"] for line in _deletions_log(store=store)) == ["engine-a", "engine-b"]
    # The engine agents share one step, which names the agent whose removal failed.
    assert [(record.session_id, record.error_class) for record in caplog.records
            if getattr(record, "event", None) == "factory_engine_files_removal_failed"] == [
        ("engine-a", "PermissionError"),
    ]
    assert [record.error_class for record in caplog.records
            if getattr(record, "event", None) == "factory_records_delete_cleanup_failed"] == ["PermissionError"]


def _holding(*, root: Path, text: str) -> list[str]:
    """Every file under ``root`` that holds ``text``, by its path from ``root``."""
    return sorted(str(path.relative_to(root)) for path in root.rglob("*")
                  if path.is_file() and not path.is_symlink() and text.encode() in path.read_bytes())


def _codex_index(*, root: Path, threads: dict[str, Path], edges: tuple[tuple[str, str], ...] = ()) -> None:
    """Code's Codex thread index with Codex's two thread tables: each thread's rollout path, and who spawned whom."""
    index = persistent_home(root)
    index.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(index / "state_5.sqlite")
    try:
        connection.execute("CREATE TABLE threads (id TEXT PRIMARY KEY, rollout_path TEXT NOT NULL)")
        connection.execute("CREATE TABLE thread_spawn_edges (parent_thread_id TEXT, child_thread_id TEXT PRIMARY KEY)")
        connection.executemany("INSERT INTO threads VALUES (?, ?)", [(name, str(path)) for name, path in threads.items()])
        connection.executemany("INSERT INTO thread_spawn_edges VALUES (?, ?)", edges)
        connection.commit()
    finally:
        connection.close()


def _profile_rollout(*, root: Path, session_id: str, thread_id: str) -> Path:
    """Where Codex's index says a thread's rollout is when Codex wrote it through the task's own Codex home."""
    return (root.resolve() / "sessions" / session_id / "factory-codex-home" / "sessions" / "2026" / "12" / "06"
            / f"rollout-2026-12-06T10-00-00-{thread_id}.jsonl")


def _ended_engine_agent(*, store, project: str, session_id: str = "engine-task") -> None:
    item = _item(store=store, project=project)
    turn = _launch(store=store, item=item, session_id=session_id, agent="build", harness="codex_engine", first=True)
    _end_agent(store=store, turn=turn)


def test_a_stopped_engine_agents_row_delete_leaves_nothing_of_it_under_the_code_root(
    store, factory_work_item_project, coding_root, codex,
):
    """Stop leaves an engine agent's launch open until End agent, and nothing runs its thread meanwhile, so the
    row delete removes its Code task at once: its thread, its rollouts, its control-plane task and its folder."""
    item = _item(store=store, project=factory_work_item_project)
    _launch(store=store, item=item, session_id="engine-task", agent="build", harness="codex_engine", first=True)
    _stopped(store=store, session_id="engine-task")
    _engine_task(root=coding_root, session_id="engine-task", thread_id="thread-1", text=MARKED_PROMPT)
    _control_task(root=coding_root, task_id="engine-task")
    assert _holding(root=coding_root, text=MARKED_PROMPT)
    with write_transaction(db_uri=store.db_uri) as session:
        opened, _ = record_opening_in_transaction(
            db=session, user_id=OWNER, project_id=item.project_id, source="sidecar",
            ask=kept_card(original_id="question", ask_id="kept", session_id="engine-task", work_item_id=item.id)
            .model_copy(update={"harness": "codex_engine"}),
        )
        assert opened is not None

    delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="engine-task")

    with read_transaction(db_uri=store.db_uri) as session:
        # No answer can reach the agent any more.
        assert session.get(AskRow, "kept").state == "withdrawn"
    assert _holding(root=coding_root, text=MARKED_PROMPT) == []
    assert not (coding_root / "sessions" / "engine-task").exists()
    assert codex.deleted == [("thread-1", ["engine-task"])] and codex.scrubbed == [coding_root]
    row = _row(store=store, session_id="engine-task")
    assert (row.state, row.engine_files_pending, row.records_deleted) == ("stopped", False, True)
    # A delete keeps the ask events.
    assert _event_kinds(store=store, session_id="engine-task") == ["session.launching", "ask.opened", "ask.withdrawn"]


def test_code_refuses_to_continue_an_engine_agent_whose_records_were_deleted(
    store, factory_work_item_project, coding_root, tmp_path, codex,
):
    """The delete couldn't remove the stopped engine agent's Code task, which stays for a retry, and nothing
    continues its thread meanwhile: a turn, a steer, a queued instruction, the open of its runtime and a fork of
    its task each answer ``records_deleted`` before the engine sees anything. A Code task that isn't a Factory
    agent's passes."""
    item = _item(store=store, project=factory_work_item_project)
    # An answer agent holds no branch, so Code's branch check lets its turn through to this refusal.
    _launch(store=store, item=item, session_id="engine-task", agent="answer", harness="codex_engine", first=True)
    _stopped(store=store, session_id="engine-task")
    _engine_task(root=coding_root, session_id="engine-task", thread_id="thread-1")
    codex.kept = {"thread-1"}
    with pytest.raises(RecordsDeleteCleanupFailed) as failed:
        delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="engine-task")
    assert type(failed.value.__cause__) is CodexThreadsKept
    row = _row(store=store, session_id="engine-task")
    assert (row.engine_files_pending, row.records_deleted) == (True, True)
    engine = FakeEngine()
    coding = service_with(tmp_path, engine, factory_db_uri=store.db_uri)
    task = coding.store.load_session("engine-task")

    with pytest.raises(EngineRecordsDeleted) as refused:
        coding.submit_turn("engine-task", "carry on", None)
    with pytest.raises(EngineRecordsDeleted):
        coding.steer("engine-task", "carry on")
    with pytest.raises(EngineRecordsDeleted):
        coding.queue_turn("engine-task", "carry on")
    with pytest.raises(EngineRecordsDeleted):
        coding.runtimes.open(task, None)
    with pytest.raises(EngineRecordsDeleted), coding.runtimes.fork_thread(parent=task, child=task, credentials=None):
        pass

    assert refused.value.code == "records_deleted"
    assert (engine.prompts, engine.existing_ids) == ([], [])
    records_delete.refuse_deleted_engine_thread(db_uri=store.db_uri, session_id="plain-task")


@pytest.mark.sqlite_only
@pytest.mark.parametrize("served_again", [True, False], ids=["served_again", "never_served_again"])
def test_an_organizations_running_engine_agent_keeps_its_code_task_until_it_stops(
    store, monkeypatch, codex, served_again,
):
    """An organization's store serves again, and its engine agent nobody ended runs again with it, so the marker
    another store's start applies deletes the agent's records and leaves its Code task, and the marker goes. The
    organization's own start removes the task once the agent stopped. A store desktop main says no process serves
    again, as an organization the person left, loses the task at once, as a quarantine bucket does."""
    org = _bucket_with_an_open_engine_launch(store=store, folder="org-a")
    if not served_again:
        _marker(org.store).write_text(_asked_now(served_again=False))
    task = org.store.home / "coding" / "sessions" / "engine-task"

    apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert not _marker(org.store).exists()
    assert _event_kinds(store=org.store, session_id="engine-task") == ["session.launching"]
    row = _row(store=org.store, session_id="engine-task")
    if not served_again:
        assert not task.exists() and codex.deleted == [("thread-1", ["engine-task"])]
        assert (row.engine_files_pending, row.records_deleted) == (False, True)
        return
    assert task.exists() and all(path.exists() for path in org.rollouts) and org.control.exists()
    assert (codex.deleted, codex.scrubbed) == ([], [])
    # Its Working row went idle, since the delete removed its open turn's start, and idle keeps the task.
    assert (row.state, row.engine_files_pending, row.records_deleted) == ("idle", True, False)

    # The organization's store serves again, and its agent stops.
    _stopped(store=org.store, session_id="engine-task")
    monkeypatch.setattr(records_delete, "desktop_coding_root", lambda: org.store.home / "coding")
    monkeypatch.setattr(records_delete, "running_coding_service", lambda: None)
    apply_pending_records_delete_at_start(db_uri=org.store.db_uri)

    assert not task.exists() and [path for path in org.rollouts if path.exists()] == [] and not org.control.exists()
    assert codex.deleted == [("thread-1", ["engine-task"])]
    row = _row(store=org.store, session_id="engine-task")
    assert (row.engine_files_pending, row.records_deleted) == (False, True)


def test_the_account_roots_marker_cannot_say_no_process_serves_it_again(factory_home, tmp_path, monkeypatch, codex):
    """``served_again`` false is desktop main's word for an organization the person left, which only a store under
    ``orgs`` can be. The account root serves again whatever its marker says, so an organization's start leaves the
    Code task of the root's running engine agent, as for any store that serves again."""
    account = tmp_path / "account"
    monkeypatch.setenv("COWORK_HOME", str(account))
    root = _store_with_an_open_engine_launch(home=account)
    _marker(root.store).write_text(_asked_now(served_again=False))
    served = _other_store(home=account / "orgs" / "served", app_chain=True)
    monkeypatch.setattr(records_delete, "desktop_coding_root", lambda: served.home / "coding")
    monkeypatch.setattr(records_delete, "running_coding_service", lambda: None)
    dispose_engines()

    apply_pending_records_delete_at_start(db_uri=served.db_uri)

    assert not _marker(root.store).exists()
    assert _event_kinds(store=root.store, session_id="engine-task") == ["session.launching"]
    assert (account / "coding" / "sessions" / "engine-task").exists() and root.control.exists()
    assert all(path.exists() for path in root.rollouts) and codex.deleted == []
    row = _row(store=root.store, session_id="engine-task")
    assert (row.engine_files_pending, row.records_deleted) == (True, False)


def test_delete_all_again_starts_no_codex_for_an_engine_agent_whose_task_already_went(
    store, factory_work_item_project, coding_root, codex,
):
    _ended_engine_agent(store=store, project=factory_work_item_project)
    _engine_task(root=coding_root, session_id="engine-task", thread_id="thread-1")
    delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    assert (codex.asks, codex.scrubbed) == ([["thread-1"]], [coding_root])

    delete_all_records(db_uri=store.db_uri, user_id=OWNER)

    assert (codex.asks, codex.scrubbed) == ([["thread-1"]], [coding_root])
    row = _row(store=store, session_id="engine-task")
    assert (row.engine_files_pending, row.records_deleted) == (False, True)


def test_a_thread_codex_kept_keeps_the_task_and_its_mark_for_the_next_start(
    store, factory_work_item_project, coding_root, codex, caplog,
):
    """Codex can't be shown to have deleted the thread, so the task's folder, whose task file names the thread,
    its rollouts and its control-plane task stay, the agent keeps its mark, and the next start removes them."""
    _ended_engine_agent(store=store, project=factory_work_item_project)
    rollouts = _engine_task(root=coding_root, session_id="engine-task", thread_id="thread-1")
    control = _control_task(root=coding_root, task_id="engine-task")
    codex.kept = {"thread-1"}

    with caplog.at_level(logging.WARNING, logger=records_delete.__name__), pytest.raises(
        RecordsDeleteCleanupFailed,
    ) as failed:
        delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    assert type(failed.value.__cause__) is CodexThreadsKept

    assert (coding_root / "sessions" / "engine-task").exists() and control.exists()
    assert all(path.exists() for path in rollouts)
    assert _row(store=store, session_id="engine-task").engine_files_pending is True
    assert [record.session_id for record in caplog.records
            if getattr(record, "event", None) == "factory_engine_files_removal_failed"] == ["engine-task"]

    codex.kept = set()
    apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert not (coding_root / "sessions" / "engine-task").exists() and not control.exists()
    assert [path for path in rollouts if path.exists()] == []
    row = _row(store=store, session_id="engine-task")
    assert (row.engine_files_pending, row.records_deleted) == (False, True)


def test_one_codex_and_one_scrub_serve_every_engine_agent_of_a_delete(
    store, factory_work_item_project, coding_root, codex,
):
    item = _item(store=store, project=factory_work_item_project)
    for name in ("engine-a", "engine-b"):
        turn = _launch(store=store, item=item, session_id=name, agent="build", harness="codex_engine",
                       first=name == "engine-a")
        _end_agent(store=store, turn=turn)
        _engine_task(root=coding_root, session_id=name, thread_id=f"thread-{name}")

    delete_all_records(db_uri=store.db_uri, user_id=OWNER)

    assert codex.asks == [["thread-engine-a", "thread-engine-b"]] and codex.scrubbed == [coding_root]
    assert [name for name in ("engine-a", "engine-b") if (coding_root / "sessions" / name).exists()] == []


def test_the_threads_an_engine_agent_spawned_go_before_its_own_with_their_rollouts(
    store, factory_work_item_project, coding_root, codex,
):
    """Codex's delete leaves the threads a thread spawned, so the delete reads them from Codex's index first: a
    sub-agent's thread, and the thread that one spawned, go before the agent's own, rollouts and all."""
    _ended_engine_agent(store=store, project=factory_work_item_project)
    rollouts = [
        *_engine_task(root=coding_root, session_id="engine-task", thread_id="thread-1"),
        *_engine_task(root=coding_root, session_id="spawned", thread_id="sub-1"),
        *_engine_task(root=coding_root, session_id="spawned-again", thread_id="sub-2"),
    ]
    _codex_index(root=coding_root, threads={
        "thread-1": _profile_rollout(root=coding_root, session_id="engine-task", thread_id="thread-1"),
        "sub-1": coding_root / "codex-home" / "sessions" / "rollout-sub-1.jsonl",
        "sub-2": coding_root / "codex-home" / "sessions" / "rollout-sub-2.jsonl",
    }, edges=(("thread-1", "sub-1"), ("sub-1", "sub-2")))

    delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="engine-task")

    assert codex.asks == [["sub-2", "sub-1", "thread-1"]]
    assert [path for path in rollouts if path.exists()] == []
    # The spawned threads' Code tasks here stand in for their rollouts only, so their folders stay.
    assert not (coding_root / "sessions" / "engine-task").exists() and (coding_root / "sessions" / "spawned").exists()


@pytest.mark.parametrize("task_file", ["from_a_newer_build", "not_json", "json_null"])
def test_a_task_file_this_build_cannot_read_still_leads_to_its_thread(
    store, factory_work_item_project, coding_root, codex, task_file,
):
    """A task file a newer build wrote still names the thread through the one field the delete reads. One that
    isn't a JSON object names none, and the delete finds the thread Codex wrote through the task's own Codex
    home."""
    _ended_engine_agent(store=store, project=factory_work_item_project)
    rollouts = _engine_task(root=coding_root, session_id="engine-task", thread_id="thread-1")
    task_file_path = coding_root / "sessions" / "engine-task" / "session.json"
    if task_file == "from_a_newer_build":
        task_file_path.write_text(json.dumps({**json.loads(task_file_path.read_text()), "schema_version": 2}))
    else:
        task_file_path.write_bytes(b"null" if task_file == "json_null" else b'{"engine_session_id": "thread-1", "ti')
        _codex_index(root=coding_root, threads={
            "thread-1": _profile_rollout(root=coding_root, session_id="engine-task", thread_id="thread-1"),
        })

    delete_all_records(db_uri=store.db_uri, user_id=OWNER)

    assert codex.asks == [["thread-1"]]
    assert not (coding_root / "sessions" / "engine-task").exists()
    assert [path for path in rollouts if path.exists()] == []
    assert _row(store=store, session_id="engine-task").engine_files_pending is False


def test_a_task_whose_thread_cannot_be_found_keeps_its_folder_and_its_mark(
    store, factory_work_item_project, coding_root, codex,
):
    """A task file that isn't JSON names no thread, and Codex's index shows none in the task's folder, so the
    task, which may name one a later build can read, stays with its mark."""
    _ended_engine_agent(store=store, project=factory_work_item_project)
    rollouts = _engine_task(root=coding_root, session_id="engine-task", thread_id="thread-1")
    (coding_root / "sessions" / "engine-task" / "session.json").write_bytes(b"not json")

    with pytest.raises(RecordsDeleteCleanupFailed) as failed:
        delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    assert type(failed.value.__cause__) is CodexThreadUnknown

    assert (coding_root / "sessions" / "engine-task").exists() and all(path.exists() for path in rollouts)
    assert codex.asks == []
    assert _row(store=store, session_id="engine-task").engine_files_pending is True


def test_a_scrub_that_found_a_store_busy_runs_again_at_the_next_start(
    store, factory_work_item_project, coding_root, codex,
):
    """The mark that Codex's stores owe a scrub goes into Code's Codex index before Codex deletes the thread, and
    stays while a store comes out unclean, so the next start scrubs again before any Codex process starts. The
    scrub that comes out clean removes it, and a start after that scrubs nothing."""
    _ended_engine_agent(store=store, project=factory_work_item_project)
    _engine_task(root=coding_root, session_id="engine-task", thread_id="thread-1")
    mark = persistent_home(coding_root) / SCRUB_PENDING
    codex.clean = False

    with pytest.raises(RecordsDeleteCleanupFailed) as failed:
        delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    assert type(failed.value.__cause__) is CodexStoresUnclean and failed.value.scrubbed

    assert mark.exists() and codex.scrubbed == [coding_root]
    assert not (coding_root / "sessions" / "engine-task").exists()

    codex.clean = True
    apply_pending_records_delete_at_start(db_uri=store.db_uri)
    assert not mark.exists() and codex.scrubbed == [coding_root] * 2

    apply_pending_records_delete_at_start(db_uri=store.db_uri)
    assert codex.scrubbed == [coding_root] * 2


@pytest.mark.parametrize("retry", ["row", "all"])
def test_a_retry_of_a_delete_whose_codex_scrub_found_a_store_busy_scrubs_again(
    store, factory_work_item_project, coding_root, codex, retry,
):
    """Another engine agent's app-server keeps a Codex store busy, so the scrub after Codex deleted the stopped
    agent's thread comes out unclean, and the delete, which committed, fails its cleanup. The agent then has nothing
    left to delete, and the same delete, the row's or Delete all, still scrubs again: it fails while the store stays
    busy, and once the store is quiet it comes out clean and removes the mark."""
    _ended_engine_agent(store=store, project=factory_work_item_project)
    _engine_task(root=coding_root, session_id="engine-task", thread_id="thread-1")
    mark = persistent_home(coding_root) / SCRUB_PENDING
    codex.clean = False

    def delete() -> None:
        if retry == "row":
            delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="engine-task")
        else:
            delete_all_records(db_uri=store.db_uri, user_id=OWNER)

    with pytest.raises(RecordsDeleteCleanupFailed) as failed:
        delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="engine-task")
    assert type(failed.value.__cause__) is CodexStoresUnclean and failed.value.scrubbed
    assert mark.exists() and not (coding_root / "sessions" / "engine-task").exists()
    row = _row(store=store, session_id="engine-task")
    assert (row.engine_files_pending, row.records_deleted) == (False, True)

    with pytest.raises(RecordsDeleteCleanupFailed) as failed:
        delete()
    assert type(failed.value.__cause__) is CodexStoresUnclean
    assert mark.exists()

    codex.clean = True
    delete()

    assert not mark.exists() and codex.scrubbed == [coding_root] * 3
    # Codex deleted the thread once: the retries only scrubbed.
    assert codex.asks == [["thread-1"]]


@pytest.mark.skipif(os.name == "nt", reason="a POSIX link stands for a link or a junction")
def test_a_codex_home_that_is_a_link_gets_no_mark_and_codex_deletes_nothing_through_it(
    store, factory_work_item_project, coding_root, codex, tmp_path,
):
    """Code makes its Codex home a real folder. A link at its name points at another folder, as one to ``~/.codex``
    would, so the delete writes no mark through it, and no thread is deleted that the scrub can't reach: the agent
    keeps its task, its rollouts and its mark, and the delete, which committed, fails its cleanup."""
    _ended_engine_agent(store=store, project=factory_work_item_project)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    coding_root.mkdir()
    persistent_home(coding_root).symlink_to(elsewhere, target_is_directory=True)
    rollouts = _engine_task(root=coding_root, session_id="engine-task", thread_id="thread-1")

    with pytest.raises(RecordsDeleteCleanupFailed) as failed:
        delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="engine-task")
    assert type(failed.value.__cause__) is LinkedCodexHome

    assert not (elsewhere / SCRUB_PENDING).exists() and codex.asks == []
    assert (coding_root / "sessions" / "engine-task").exists() and all(path.exists() for path in rollouts)
    assert _row(store=store, session_id="engine-task").engine_files_pending is True


@pytest.mark.sqlite_only
def test_a_buckets_marker_stays_while_its_codex_stores_owe_a_scrub(store, codex):
    bucket = _bucket_with_an_open_engine_launch(store=store).store
    mark = persistent_home(bucket.home / "coding") / SCRUB_PENDING
    codex.clean = False

    apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert _marker(bucket).exists() and mark.exists()
    assert not (bucket.home / "coding" / "sessions" / "engine-task").exists()

    codex.clean = True
    apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert not _marker(bucket).exists() and not mark.exists()


@pytest.mark.sqlite_only
def test_a_start_reads_the_lineages_scripts_once_for_every_marked_store(
    store, factory_work_item_project, monkeypatch,
):
    buckets = []
    for name in ("_unresolved-a", "_unresolved-b"):
        bucket = _other_store(home=store.home / "orgs" / name, app_chain=True)
        _ended(store=bucket, project=factory_work_item_project, session_id="build")
        _marker(bucket).write_text(_asked_now())
        buckets.append(bucket)
    dispose_engines()
    reads: list[None] = []
    script = factory_start.factory_script
    monkeypatch.setattr(factory_start, "factory_script", lambda: reads.append(None) or script())

    apply_pending_records_delete_at_start(db_uri=store.db_uri)

    assert [bucket for bucket in buckets if _marker(bucket).exists()] == []
    assert len(reads) == 1


# --- Failures after the commit ---------------------------------------------------


@pytest.mark.sqlite_only
def test_a_vacuum_that_fails_after_the_commit_still_runs_the_checkpoint_and_the_steps_after_it(
    store, factory_work_item_project, monkeypatch, caplog,
):
    """The delete committed, so a VACUUM that fails still leaves the checkpoint to empty the WAL and the steps
    after the commit to run. The delete raises the committed delete's failure, whose cause is the scrub's, and
    logs the scrub's cause by its class. The retry runs the scrub again."""
    item = _item(store=store, project=factory_work_item_project)
    _end_agent(store=store, turn=_measured(store=store, item=item, session_id="build", first=True))
    (store.home / "cowork.db.factory-backup").write_bytes(b"copy")
    on_the_writer = write_path._on_the_writer
    checkpoint = write_path.checkpoint_truncate
    vacuums: list[str] = []
    checkpoints: list[bool] = []

    def locked_vacuum(*, engines, statement):
        if statement == "VACUUM":
            vacuums.append(statement)
            if len(vacuums) == 1:
                raise sqlite3.OperationalError("database is locked")
        return on_the_writer(engines=engines, statement=statement)

    def watched_checkpoint(*, db_uri: str) -> bool:
        checkpoints.append(checkpoint(db_uri=db_uri))
        return checkpoints[-1]

    monkeypatch.setattr(write_path, "_on_the_writer", locked_vacuum)
    monkeypatch.setattr(write_path, "checkpoint_truncate", watched_checkpoint)
    with caplog.at_level(logging.ERROR, logger=records_delete.__name__), pytest.raises(
        RecordsDeleteCleanupFailed,
    ) as failed:
        delete_all_records(db_uri=store.db_uri, user_id=OWNER)

    assert not failed.value.scrubbed and type(failed.value.__cause__) is ScrubFailed
    assert isinstance(failed.value.__cause__.__cause__, sqlite3.OperationalError)
    assert checkpoints == [True]
    assert [record.error_class for record in caplog.records if record.name == records_delete.__name__
            and getattr(record, "event", None) == "factory_records_scrub_failed"] == ["OperationalError"]
    assert read_session_record(db_uri=store.db_uri, session_id="build") is None
    assert [line["session_id"] for line in _deletions_log(store=store)] == ["build"]
    assert not (store.home / "cowork.db.factory-backup").exists()
    # The retry runs the scrub again.
    delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    assert vacuums == ["VACUUM", "VACUUM"]


def test_a_start_whose_checkpoint_fails_logs_it_and_goes_on(store, factory_work_item_project, coding_root,
                                                            monkeypatch, caplog):
    item = _item(store=store, project=factory_work_item_project)
    turn = _launch(store=store, item=item, session_id="engine-task", agent="build", harness="codex_engine", first=True)
    _engine_task(root=coding_root, session_id="engine-task", thread_id="thread-1")
    delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    _end_agent(store=store, turn=turn)

    def disk_full(**_):
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(records_delete, "checkpoint_truncate", disk_full)
    with caplog.at_level(logging.ERROR, logger=records_delete.__name__):
        apply_pending_records_delete_at_start(db_uri=store.db_uri)

    [failure] = [r for r in caplog.records if getattr(r, "event", None) == "factory_start_checkpoint_failed"]
    assert failure.error_class == "OperationalError" and "full" not in failure.getMessage()
    # The step after it still ran.
    assert not (coding_root / "sessions" / "engine-task").exists()


@pytest.mark.sqlite_only
@pytest.mark.skipif(os.name == "nt", reason="POSIX links and FIFOs")
@pytest.mark.parametrize("planted", ["link", "fifo"])
def test_a_deletions_log_that_cannot_take_its_line_rolls_the_delete_back(
    store, factory_work_item_project, tmp_path, planted,
):
    """The log's lines go in inside the delete's transaction, so a link at the log's name, which the append
    refuses to write through, or a FIFO there, which it refuses to wait on, rolls the delete back: the records
    stay, and nothing names a delete that didn't happen. Once the name is clear, the retry deletes and logs."""
    item = _item(store=store, project=factory_work_item_project)
    _end_agent(store=store, turn=_measured(store=store, item=item, session_id="build", first=True))
    target = tmp_path / "elsewhere.txt"
    target.write_text("untouched\n")
    log = store.database.with_name(DELETIONS_LOG)
    if planted == "link":
        log.symlink_to(target)
    else:
        os.mkfifo(log)

    with pytest.raises(OSError):
        delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="build")

    assert target.read_text() == "untouched\n"
    assert read_session_record(db_uri=store.db_uri, session_id="build") is not None

    log.unlink()
    delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="build")

    assert read_session_record(db_uri=store.db_uri, session_id="build") is None
    assert [line["session_id"] for line in _deletions_log(store=store)] == ["build"]


# --- The bytes on disk ------------------------------------------------------------


def _files_holding(*, store, text: str) -> list[str]:
    return sorted(path.name for path in store.home.glob("cowork.db*") if text.encode() in path.read_bytes())


def _marked_agent(*, store, project: str) -> None:
    item = _item(store=store, project=project)
    turn = _measured(store=store, item=item, session_id="build", first=True)
    append_event(db_uri=store.db_uri, event=ev.TurnStarted(
        **turn, at=_at(30), data=ev.TurnStartedData(turn_index=1, opened_by="user", prompt=MARKED_PROMPT),
    ))
    _end_agent(store=store, turn=turn)


@pytest.mark.sqlite_only
@pytest.mark.parametrize("delete", ["row", "all"])
def test_the_deleted_text_leaves_every_database_file(store, factory_work_item_project, delete, caplog):
    _marked_agent(store=store, project=factory_work_item_project)
    assert _files_holding(store=store, text=MARKED_PROMPT) != []

    with caplog.at_level(logging.INFO):
        if delete == "row":
            delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="build")
        else:
            delete_all_records(db_uri=store.db_uri, user_id=OWNER)

    # The pool is still open: the WAL was copied in and truncated, and freed pages were zeroed.
    assert _files_holding(store=store, text=MARKED_PROMPT) == []
    dispose_engines()
    assert _files_holding(store=store, text=MARKED_PROMPT) == []
    # The logs name ids and the time, never what was deleted.
    assert [set(line) for line in _deletions_log(store=store)] == [{"operation", "session_id", "work_item_id", "user_id", "at"}]
    assert MARKED_PROMPT not in store.database.with_name(DELETIONS_LOG).read_text()
    assert caplog.records and not [record for record in caplog.records if MARKED_PROMPT in repr(vars(record))]


@pytest.mark.sqlite_only
def test_a_row_delete_drops_text_an_older_build_freed_with_secure_delete_off(store, factory_work_item_project):
    """An older build consumed a prompt the window submitted to the agent while ``secure_delete`` was off,
    so the prompt's text stayed in a free page of ``cowork.db``. The row's delete rebuilds the database."""
    item = _item(store=store, project=factory_work_item_project)
    _end_agent(store=store, turn=_measured(store=store, item=item, session_id="build", first=True))
    launch_seq = store.rows(sql="SELECT seq FROM factory_events WHERE session_id = 'build' "
                                "AND kind = 'session.launching'")[0][0]
    older_build = store.connect()
    try:
        older_build.execute("PRAGMA secure_delete=OFF")
        older_build.execute(
            "INSERT INTO factory_prompt_submissions (launch_seq, id, kind, native_turn, at, prompt, spans) "
            "VALUES (?, 'next', 'prompt', 't1', '2026-12-06 10:00:00.000000', ?, '[]')",
            (launch_seq, MARKED_PROMPT),
        )
        older_build.commit()
        older_build.execute("DELETE FROM factory_prompt_submissions")
        older_build.commit()
        older_build.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        older_build.close()
    assert store.rows(sql="SELECT count(*) FROM factory_prompt_submissions")[0][0] == 0
    assert _files_holding(store=store, text=MARKED_PROMPT) == ["cowork.db"]

    delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="build")

    assert _files_holding(store=store, text=MARKED_PROMPT) == []
    dispose_engines()
    assert _files_holding(store=store, text=MARKED_PROMPT) == []


@pytest.mark.sqlite_only
def test_without_the_checkpoint_the_deleted_text_stays_in_the_wal(store, factory_work_item_project, monkeypatch):
    """The control: the same delete with the scrub's checkpoint patched out leaves the text behind."""
    _marked_agent(store=store, project=factory_work_item_project)
    monkeypatch.setattr(write_path, "checkpoint_truncate", lambda **_: True)
    monkeypatch.setattr(records_delete, "checkpoint_truncate", lambda **_: True)

    delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="build")

    assert _files_holding(store=store, text=MARKED_PROMPT) != []


def test_delete_all_keeps_another_accounts_agents_and_the_items_own_events(store, factory_work_item_project):
    item = _item(store=store, project=factory_work_item_project)
    _end_agent(store=store, turn=_measured(store=store, item=item, session_id="build", first=True))
    append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        user_id="someone-else", project_id=factory_work_item_project, session_id="theirs", harness="claude_code",
        source="launcher", at=_at(5), data=ev.SessionLaunchingData(
            name="theirs", flow_agent="build", mode="manual", started_by="user",
            launch=launch_pick(launched=ev.HarnessPick(harness="claude_code", mode="manual",
                                                       launch_mode="own_login")),
        ),
    ))
    theirs = _session_rows(store=store, session_id="theirs")
    item_events = store.rows(sql="SELECT seq FROM factory_events WHERE session_id IS NULL")
    assert theirs["factory_session_records"] == 1 and item_events

    delete_all_records(db_uri=store.db_uri, user_id=OWNER)

    assert _session_rows(store=store, session_id="theirs") == theirs
    assert store.rows(sql="SELECT seq FROM factory_events WHERE session_id IS NULL") == item_events
    assert read_session_record(db_uri=store.db_uri, session_id="build") is None


def test_a_delete_before_the_requests_settle_leaves_nothing_to_settle(store, factory_work_item_project):
    item = _item(store=store, project=factory_work_item_project)
    build = _measured(store=store, item=item, session_id="build", first=True)
    _end_agent(store=store, turn=build)
    assert _count(store=store, table="factory_pending_requests", session_id="build") == 1

    delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="build")
    _settle(store=store)

    assert store.rows(sql="SELECT count(*) FROM factory_pending_requests")[0][0] == 0
    assert read_session_record(db_uri=store.db_uri, session_id="build") is None


def test_a_turn_open_at_the_delete_ends_without_an_error(store, factory_work_item_project, caplog):
    item = _item(store=store, project=factory_work_item_project)
    build = _launch(store=store, item=item, session_id="build", agent="build", harness="claude_code", first=True)
    _submit(store=store, turn=build, request_id="during", seconds=1, model="claude-opus-5-5",
            tokens=Tokens(input_uncached=100, output=10), route="mindshub")

    delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    with caplog.at_level(logging.ERROR):
        _end(store=store, turn=build)
        _settle(store=store)

    assert [record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR] == []
    assert read_session_record(db_uri=store.db_uri, session_id="build") is not None
    assert store.rows(sql="SELECT count(*) FROM factory_pending_requests")[0][0] == 0
