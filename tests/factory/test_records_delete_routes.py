"""The records delete routes through the real app, and the marker at a real start."""

from __future__ import annotations

import errno
import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import uuid4

import httpx
import pytest
import uvicorn
from sqlmodel import select
from uvicorn.lifespan.on import LifespanOn

from cowork import app_secret, server
from cowork.coding.engines.codex_config import persistent_home
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.session import sqlite_database_file
from cowork.factory import events as ev
from cowork.factory import records_delete
from cowork.factory.contract import (
    ERROR_CODE_HEADER,
    FACTORY_ASSERTION_REQUIRED,
    FACTORY_RECORDS_PATH,
    FACTORY_SIGNED_IN_HEADER,
    PENDING_RECORDS_DELETE_MARKER,
    RECORDS_DELETE_CLEANUP_FAILED,
    SESSION_RECORDS_PATH,
)
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactoryEventRow, FactorySessionRow
from cowork.factory.records import launch_pick, read_session_record
from cowork.factory.session_state import SessionRow
from cowork.factory import write_path
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.server import create_app
from tests.factory.test_measurement_usage import _item, _launch

HANDOFF = app_secret.LaunchHandoff(app_secret="a" * 64, auth_token="b" * 64, window_proof="c" * 64)
BEARER = {"Authorization": "Bearer " + HANDOFF.auth_token}
WINDOW = {**BEARER, app_secret.WINDOW_PROOF_HEADER: HANDOFF.window_proof}
SIGNED_IN_WINDOW = {**WINDOW, FACTORY_SIGNED_IN_HEADER: "1"}
OWNER = "owner"


@dataclass(frozen=True)
class Store:
    db_uri: str
    project_id: str


@pytest.fixture
def store(factory_home, factory_work_item_project, monkeypatch) -> Store:
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    monkeypatch.setattr(app_secret, "_handoff", HANDOFF)
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    return Store(db_uri=factory_home.db_uri, project_id=factory_work_item_project)


def _client(*, raise_app_exceptions: bool = True) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=create_app(), raise_app_exceptions=raise_app_exceptions)
    return httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8769")


def _agent(store: Store, *, ended: bool, user_id: str = OWNER) -> str:
    """A launched Claude Code agent of ``user_id``'s with its session record, ended or still starting."""
    session_id = str(uuid4())
    envelope = {"user_id": user_id, "project_id": store.project_id, "session_id": session_id, "harness": "claude_code"}
    pick = ev.HarnessPick(harness="claude_code", model="opus", mode="manual", launch_mode="own_login")
    append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        **envelope, source="launcher", data=ev.SessionLaunchingData(
            name="build-12", flow_agent="build", mode="manual", model="opus", launch_mode="own_login",
            launch=launch_pick(launched=pick), started_by="user",
        ),
    ))
    if ended:
        append_event(db_uri=store.db_uri, event=ev.SessionEnded(
            **envelope, source="launcher", data=ev.ReasonData(reason=ev.END_AGENT_REASON),
        ))
    return session_id


def _ended_engine_agent(store: Store) -> str:
    """An ended Codex · MindsHub agent of the owner's on a work item, as End agent leaves it."""
    turn = _launch(store=store, item=_item(store=store, project=store.project_id), session_id=str(uuid4()),
                   agent="build", harness="codex_engine", first=True)
    append_event(db_uri=store.db_uri, event=ev.SessionEnded(
        **{key: turn[key] for key in ("user_id", "project_id", "session_id", "work_item_id", "harness")},
        source="launcher", data=ev.ReasonData(reason=ev.END_AGENT_REASON),
    ))
    return turn["session_id"]


def _event_count(store: Store, session_id: str) -> int:
    with read_transaction(db_uri=store.db_uri) as session:
        return len(session.exec(select(FactoryEventRow).where(FactoryEventRow.session_id == session_id)).all())


def _row(store: Store, session_id: str) -> SessionRow:
    with read_transaction(db_uri=store.db_uri) as session:
        return SessionRow.model_validate(session.get(FactorySessionRow, session_id).projection)


def _refusals(caplog, *, event: str = "request_refused") -> list[str]:
    return [
        record.reason for record in caplog.records
        if record.name == "cowork.common.request_logging" and getattr(record, "event", None) == event
    ]


def _held_reader(factory_home) -> sqlite3.Connection:
    """A connection whose open read snapshot keeps a checkpoint from truncating the WAL until it closes."""
    reader = factory_home.connect()
    reader.execute("BEGIN")
    reader.execute("SELECT count(*) FROM factory_events").fetchone()
    return reader


async def test_the_row_route_deletes_a_stopped_agents_records(store):
    session_id = _agent(store, ended=True)
    async with _client() as client:
        response = await client.delete(SESSION_RECORDS_PATH.format(session_id=session_id), headers=SIGNED_IN_WINDOW)
    assert response.status_code == 204
    assert read_session_record(db_uri=store.db_uri, session_id=session_id) is None
    assert _row(store, session_id).records_deleted is True


async def test_the_row_route_answers_204_again_for_a_stopped_agent_whose_launch_is_still_open(store):
    """A Stopped agent whose process still runs keeps its launch and gets an empty record at its first
    delete. A second delete finds nothing recorded since, so it deletes and logs nothing, and still
    answers 204."""
    session_id = _agent(store, ended=False)
    with write_transaction(db_uri=store.db_uri) as session:
        stored = session.get(FactorySessionRow, session_id)
        stored.projection = {**stored.projection, "state": "stopped", "line_code": "stopped"}
    async with _client() as client:
        first = await client.delete(SESSION_RECORDS_PATH.format(session_id=session_id), headers=SIGNED_IN_WINDOW)
        again = await client.delete(SESSION_RECORDS_PATH.format(session_id=session_id), headers=SIGNED_IN_WINDOW)
    assert (first.status_code, again.status_code) == (204, 204)
    assert read_session_record(db_uri=store.db_uri, session_id=session_id) is not None
    assert _row(store, session_id).records_deleted is True
    deletions = sqlite_database_file(db_uri=store.db_uri).with_name(records_delete.DELETIONS_LOG)
    assert [json.loads(line)["session_id"] for line in deletions.read_text().splitlines()] == [session_id]


async def test_the_row_route_refuses_unknown_and_running_agents_with_their_reasons(store, caplog):
    running = _agent(store, ended=False)
    async with _client() as client:
        with caplog.at_level(logging.WARNING, logger="cowork.common.request_logging"):
            unknown = await client.delete(SESSION_RECORDS_PATH.format(session_id=str(uuid4())),
                                          headers=SIGNED_IN_WINDOW)
            busy = await client.delete(SESSION_RECORDS_PATH.format(session_id=running), headers=SIGNED_IN_WINDOW)
    assert (unknown.status_code, unknown.json()["detail"]) == (404, "unknown_agent")
    assert (busy.status_code, busy.json()["detail"]) == (409, "agent_running")
    assert _refusals(caplog) == ["unknown_agent", "agent_running"]
    assert read_session_record(db_uri=store.db_uri, session_id=running) is not None


async def test_the_row_route_refuses_another_accounts_agent_and_deletes_nothing(store, caplog):
    """The route deletes only the signed-in account's agents. Another account's ended agent in the same store
    answers as an unknown one, and its record, events and row stay as they were."""
    theirs = _agent(store, ended=True, user_id="someone-else")
    events = _event_count(store, theirs)
    async with _client() as client:
        with caplog.at_level(logging.WARNING, logger="cowork.common.request_logging"):
            response = await client.delete(SESSION_RECORDS_PATH.format(session_id=theirs), headers=SIGNED_IN_WINDOW)
    assert (response.status_code, response.json()["detail"]) == (404, "unknown_agent")
    assert _refusals(caplog) == ["unknown_agent"]
    assert read_session_record(db_uri=store.db_uri, session_id=theirs) is not None
    assert _event_count(store, theirs) == events
    assert _row(store, theirs).records_deleted is False
    assert not sqlite_database_file(db_uri=store.db_uri).with_name(records_delete.DELETIONS_LOG).exists()


async def test_both_routes_need_a_signed_in_account(store, caplog, monkeypatch):
    """A sidecar with an owner refuses a request without desktop main's signed-in header with its own reason, and a
    sidecar with no owner refuses even a marked one as signed out."""
    session_id = _agent(store, ended=True)
    async with _client() as client:
        with caplog.at_level(logging.WARNING, logger="cowork.common.request_logging"):
            unmarked_row = await client.delete(SESSION_RECORDS_PATH.format(session_id=session_id), headers=WINDOW)
            unmarked_every = await client.delete(FACTORY_RECORDS_PATH, headers=WINDOW)
            monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "")
            signed_out_row = await client.delete(
                SESSION_RECORDS_PATH.format(session_id=session_id), headers=SIGNED_IN_WINDOW,
            )
            signed_out_every = await client.delete(FACTORY_RECORDS_PATH, headers=SIGNED_IN_WINDOW)
    answers = (unmarked_row, unmarked_every, signed_out_row, signed_out_every)
    assert [(r.status_code, r.json()["detail"]) for r in answers] == [
        (401, FACTORY_ASSERTION_REQUIRED), (401, FACTORY_ASSERTION_REQUIRED),
        (401, "signed_in_account_required"), (401, "signed_in_account_required"),
    ]
    assert _refusals(caplog) == [
        FACTORY_ASSERTION_REQUIRED, FACTORY_ASSERTION_REQUIRED,
        "signed_in_account_required", "signed_in_account_required",
    ]
    assert read_session_record(db_uri=store.db_uri, session_id=session_id) is not None


async def test_both_routes_refuse_a_caller_without_the_window_proof(store, monkeypatch):
    session_id = _agent(store, ended=True)
    async with _client() as client:
        bearer_only = {**BEARER, FACTORY_SIGNED_IN_HEADER: "1"}
        row = await client.delete(SESSION_RECORDS_PATH.format(session_id=session_id), headers=bearer_only)
        every = await client.delete(FACTORY_RECORDS_PATH, headers=bearer_only)
        # A server that holds no hand-off has no window to prove, and refuses too.
        monkeypatch.setattr(app_secret, "_handoff", None)
        no_handoff_row = await client.delete(SESSION_RECORDS_PATH.format(session_id=session_id), headers=bearer_only)
        no_handoff = await client.delete(FACTORY_RECORDS_PATH, headers=bearer_only)
    for response in (row, every, no_handoff_row, no_handoff):
        assert (response.status_code, response.headers.get("X-Cowork-Reason")) == (403, "window_proof_required")
    assert read_session_record(db_uri=store.db_uri, session_id=session_id) is not None


@pytest.mark.parametrize("route", ["row", "all"])
async def test_a_delete_whose_wal_a_reader_holds_answers_its_cleanup_failure_and_a_retry_finishes_it(
    store, factory_home, monkeypatch, caplog, route,
):
    """A reader that holds the WAL keeps the delete's checkpoint from truncating it, so the WAL keeps the
    deleted pages. The delete committed, so the route answers 500 with the detail and the error code header that
    say so, and the request log names it. Once the reader closed, the same delete answers 204 and leaves the WAL
    empty."""
    session_id = _agent(store, ended=True)
    monkeypatch.setattr(write_path, "CHECKPOINT_ATTEMPTS", 1)
    path = SESSION_RECORDS_PATH.format(session_id=session_id) if route == "row" else FACTORY_RECORDS_PATH
    reader = _held_reader(factory_home)
    try:
        async with _client() as client:
            with caplog.at_level(logging.ERROR, logger="cowork.common.request_logging"):
                held = await client.delete(path, headers=SIGNED_IN_WINDOW)
    finally:
        reader.close()
    assert (held.status_code, held.json()["detail"]) == (500, RECORDS_DELETE_CLEANUP_FAILED)
    assert held.headers.get(ERROR_CODE_HEADER) == RECORDS_DELETE_CLEANUP_FAILED
    assert _refusals(caplog, event="request_failed") == [RECORDS_DELETE_CLEANUP_FAILED]
    assert read_session_record(db_uri=store.db_uri, session_id=session_id) is None

    async with _client() as client:
        retried = await client.delete(path, headers=SIGNED_IN_WINDOW)

    assert retried.status_code == 204
    assert factory_home.database.with_name("cowork.db-wal").stat().st_size == 0


@pytest.mark.parametrize("route", ["row", "all"])
async def test_a_delete_whose_backup_removal_fails_answers_its_cleanup_failure_and_a_retry_finishes_it(
    store, monkeypatch, caplog, route,
):
    """A step after the commit other than the scrub, here the removal of the app's migration copy, fails once.
    The records are gone, so the route answers 500 with the detail that says so, and the same delete then runs
    the step again and answers 204."""
    session_id = _agent(store, ended=True)
    path = SESSION_RECORDS_PATH.format(session_id=session_id) if route == "row" else FACTORY_RECORDS_PATH
    removal = records_delete.remove_backup_after_delete
    removals: list[bool] = []

    def held_once(*, database_file) -> None:
        removals.append(True)
        if len(removals) == 1:
            raise PermissionError("held by another process")
        removal(database_file=database_file)

    monkeypatch.setattr(records_delete, "remove_backup_after_delete", held_once)
    async with _client() as client:
        with caplog.at_level(logging.ERROR, logger="cowork.common.request_logging"):
            held = await client.delete(path, headers=SIGNED_IN_WINDOW)
        retried = await client.delete(path, headers=SIGNED_IN_WINDOW)

    assert (held.status_code, held.json()["detail"]) == (500, RECORDS_DELETE_CLEANUP_FAILED)
    assert held.headers.get(ERROR_CODE_HEADER) == RECORDS_DELETE_CLEANUP_FAILED
    assert _refusals(caplog, event="request_failed") == [RECORDS_DELETE_CLEANUP_FAILED]
    assert retried.status_code == 204
    assert ERROR_CODE_HEADER not in retried.headers
    assert removals == [True, True]
    assert read_session_record(db_uri=store.db_uri, session_id=session_id) is None


@pytest.mark.parametrize("route", ["row", "all"])
async def test_a_delete_whose_codex_scrub_finds_a_store_busy_answers_its_cleanup_failure_and_a_retry_scrubs_again(
    store, tmp_path, monkeypatch, route,
):
    """Another engine agent's app-server keeps a store of Codex's thread index busy, so the scrub after Codex
    deleted the ended engine agent's thread comes out unclean, and the route answers the cleanup failure. The agent
    then has nothing left to delete, and the same delete scrubs again, answers 204 and removes the mark."""
    session_id = _ended_engine_agent(store)
    path = SESSION_RECORDS_PATH.format(session_id=session_id) if route == "row" else FACTORY_RECORDS_PATH
    coding = tmp_path / "coding"
    mark = persistent_home(coding) / records_delete.SCRUB_PENDING
    monkeypatch.setattr(records_delete, "desktop_coding_root", lambda: coding)
    monkeypatch.setattr(records_delete, "running_coding_service", lambda: None)
    scrubs = [False, True]

    def scrub_stores(*, cowork_root) -> bool:
        assert cowork_root == coding
        return scrubs.pop(0)

    monkeypatch.setattr(records_delete.codex_threads, "scrub_stores", scrub_stores)
    async with _client() as client:
        busy = await client.delete(path, headers=SIGNED_IN_WINDOW)
        assert (busy.status_code, busy.json()["detail"]) == (500, RECORDS_DELETE_CLEANUP_FAILED)
        assert busy.headers.get(ERROR_CODE_HEADER) == RECORDS_DELETE_CLEANUP_FAILED
        assert mark.exists() and _row(store, session_id).records_deleted is True
        retried = await client.delete(path, headers=SIGNED_IN_WINDOW)

    assert retried.status_code == 204
    assert scrubs == [] and not mark.exists()


@pytest.mark.parametrize("route", ["row", "all"])
async def test_a_delete_that_fails_before_its_commit_answers_an_ordinary_500_and_deletes_nothing(
    store, monkeypatch, route,
):
    """A failure inside the delete's transaction, here the deletions log's append, rolls the delete back. The
    route then answers a plain 500 without the cleanup detail or the error code header, since nothing was
    deleted, and the same delete later deletes."""
    session_id = _agent(store, ended=True)
    path = SESSION_RECORDS_PATH.format(session_id=session_id) if route == "row" else FACTORY_RECORDS_PATH

    def append_fails(**_) -> None:
        raise OSError(errno.EIO, "the disk failed")

    with monkeypatch.context() as patched:
        patched.setattr(records_delete, "_append_deletions_log", append_fails)
        async with _client(raise_app_exceptions=False) as client:
            failed = await client.delete(path, headers=SIGNED_IN_WINDOW)
    assert failed.status_code == 500
    assert RECORDS_DELETE_CLEANUP_FAILED not in failed.text
    assert ERROR_CODE_HEADER not in failed.headers
    assert read_session_record(db_uri=store.db_uri, session_id=session_id) is not None
    assert _row(store, session_id).records_deleted is False

    async with _client() as client:
        retried = await client.delete(path, headers=SIGNED_IN_WINDOW)
    assert retried.status_code == 204
    assert read_session_record(db_uri=store.db_uri, session_id=session_id) is None


@pytest.mark.parametrize("path", [SESSION_RECORDS_PATH, FACTORY_RECORDS_PATH])
def test_both_routes_document_the_error_code_header_of_their_cleanup_failure(store, path):
    cleanup_failed = create_app().openapi()["paths"][path]["delete"]["responses"]["500"]
    assert RECORDS_DELETE_CLEANUP_FAILED in cleanup_failed["description"]
    assert list(cleanup_failed["headers"]) == [ERROR_CODE_HEADER]
    assert cleanup_failed["headers"][ERROR_CODE_HEADER]["schema"] == {"type": "string"}


async def test_delete_all_answers_204_and_keeps_a_running_agent_recording(store):
    ended, running = _agent(store, ended=True), _agent(store, ended=False)
    async with _client() as client:
        response = await client.delete(FACTORY_RECORDS_PATH, headers=SIGNED_IN_WINDOW)
    assert response.status_code == 204
    assert read_session_record(db_uri=store.db_uri, session_id=ended) is None
    assert read_session_record(db_uri=store.db_uri, session_id=running) is not None
    assert (_row(store, ended).records_deleted, _row(store, running).records_deleted) == (True, False)


# --- The marker at a real start ---------------------------------------------------


class _StopStartup(Exception):
    pass


async def _startup_failed(app) -> bool:
    """Drive the app's lifespan startup as Uvicorn does; True when it failed."""
    config = uvicorn.Config(app, lifespan="on", log_config=None)
    config.load()
    lifespan = LifespanOn(config)
    await lifespan.startup()
    return lifespan.should_exit


@pytest.fixture
def marked_store(store, factory_home):
    """The store with one ended agent and a marker from a Delete all in another organization."""
    session_id = _agent(store, ended=True)
    marker = factory_home.database.with_name(PENDING_RECORDS_DELETE_MARKER)
    marker.write_text(json.dumps({"user_id": OWNER, "requested_at": datetime.now(UTC).isoformat()}))
    return store, session_id, marker


async def test_a_start_applies_the_marker_before_it_serves(marked_store, monkeypatch):
    store, session_id, marker = marked_store
    seen: dict[str, object] = {}

    def stop_after_the_marker() -> None:
        seen["record"] = read_session_record(db_uri=store.db_uri, session_id=session_id)
        seen["marker"] = marker.exists()
        raise _StopStartup()

    monkeypatch.setattr(server, "run_dev_setup", lambda: store.db_uri)
    monkeypatch.setattr(server, "_warm_agent_runtime", stop_after_the_marker)
    await _startup_failed(server.create_app())

    assert seen == {"record": None, "marker": False}
    assert _row(store, session_id).records_deleted is True


async def test_every_start_truncates_the_wal_before_it_serves(store, factory_home, monkeypatch):
    """With no marker, the start's own checkpoint still empties the WAL a reader left behind."""
    session_id = _agent(store, ended=True)
    monkeypatch.setattr(write_path, "CHECKPOINT_ATTEMPTS", 1)
    reader = _held_reader(factory_home)
    try:
        with pytest.raises(records_delete.RecordsDeleteCleanupFailed):
            records_delete.delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id=session_id)
    finally:
        reader.close()
    wal = factory_home.database.with_name("cowork.db-wal")
    assert wal.stat().st_size > 0
    checkpoint = records_delete.checkpoint_truncate
    after_checkpoints: list[int] = []

    def watched_checkpoint(*, db_uri: str) -> bool:
        truncated = checkpoint(db_uri=db_uri)
        after_checkpoints.append(wal.stat().st_size)
        return truncated

    def stop() -> None:
        raise _StopStartup()

    monkeypatch.setattr(records_delete, "checkpoint_truncate", watched_checkpoint)
    monkeypatch.setattr(server, "run_dev_setup", lambda: store.db_uri)
    monkeypatch.setattr(server, "_warm_agent_runtime", stop)
    await _startup_failed(server.create_app())

    # Later start steps write again, so the WAL is measured right after the start's checkpoint.
    assert after_checkpoints == [0]


@pytest.mark.parametrize("body", ['{"user_id": ""}', '{"user_id": "owner", "requested_at": "2026-12-06T12:00:00Z", '
                                  '"extra": 1}', "not json"])
async def test_a_start_whose_marker_is_unreadable_keeps_it_and_serves(marked_store, monkeypatch, caplog, body):
    store, session_id, marker = marked_store
    marker.write_text(body)
    reached: list[bool] = []

    def stop_if_reached() -> None:
        reached.append(True)
        raise _StopStartup()

    monkeypatch.setattr(server, "run_dev_setup", lambda: store.db_uri)
    monkeypatch.setattr(server, "_warm_agent_runtime", stop_if_reached)
    with caplog.at_level(logging.ERROR, logger=records_delete.__name__):
        await _startup_failed(server.create_app())

    assert reached == [True]
    assert marker.read_text() == body
    assert read_session_record(db_uri=store.db_uri, session_id=session_id) is not None
    assert [record.error_class for record in caplog.records
            if getattr(record, "event", None) == "factory_records_marker_failed"] == ["ValidationError"]


async def test_a_start_whose_marker_fails_keeps_it_and_serves(marked_store, monkeypatch, caplog):
    store, session_id, marker = marked_store
    reached: list[bool] = []

    def locked(**_) -> None:
        raise RuntimeError("database is locked")

    def stop_if_reached() -> None:
        reached.append(True)
        raise _StopStartup()

    monkeypatch.setattr(records_delete, "_delete_all", locked)
    monkeypatch.setattr(server, "run_dev_setup", lambda: store.db_uri)
    monkeypatch.setattr(server, "_warm_agent_runtime", stop_if_reached)
    with caplog.at_level(logging.ERROR, logger=records_delete.__name__):
        await _startup_failed(server.create_app())

    assert reached == [True]
    assert marker.exists()
    assert read_session_record(db_uri=store.db_uri, session_id=session_id) is not None
    assert [record.error_class for record in caplog.records
            if getattr(record, "event", None) == "factory_records_marker_failed"] == ["RuntimeError"]
