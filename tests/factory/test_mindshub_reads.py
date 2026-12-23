"""When a MindsHub-served agent's MindsHub total is read: each turn end, stop, hand-off and end,
a merged or abandoned PR, a closed work item, and the start sweep. Each read overwrites the last.

The triggers run through their producers: the event writer, the Stop protocol
(``request_stops`` and ``observe_stop``), ``end_session``, ``record_exit``, the
Claude hook socket, a restarted engine adapter's drain, ``step_done``,
``open_manual_gate``, ``record_go``, ``apply_pr_observations`` and the work item
writer. ``read_next_due`` runs with explicit times in place of the worker's
sleep; ``read_due_totals`` and the server's lifespan run the worker itself.
"""

import asyncio
import hashlib
import json
import logging
import sys
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
from alembic import command
from sqlmodel import Session, delete

from cowork import server
from cowork.capability_tokens import SessionScope
from cowork.coding.anthropic_access import ClaudeAccess
from cowork.common.settings import runtime_credential
from cowork.common.structured_logging import make_formatter
from cowork.coding.store import CodingStore
from cowork.factory import engine_events, environment, lineage
from cowork.factory import events as ev
from cowork.factory import mindshub_reads, records_delete, session_end, work_items
from cowork.factory.claude_proxy_usage import record_proxy_reach
from cowork.factory.connection_rules import migration_engine
from cowork.factory.contract import (
    GO_CHECK_PATH, HOSTED_TAB_EXIT_PATH, HOSTED_TAB_PATH, LAUNCH_SEQ_HEADER, HostedTabExit,
)
from cowork.factory.engine_events import EngineEventAdapter
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.go_records import GoPick, record_go
from cowork.factory.handoffs import GateRequest, StepDoneInput, open_manual_gate, step_done
from cowork.factory.hosted_tabs import record_exit
from cowork.factory.measurement_contracts import RequestInput, Tokens
from cowork.factory.measurement_rollups import get_run_rollup
from cowork.factory.measurement_writer import record_request
from cowork.factory.mindshub_reads import (
    IDLE_WAIT_S,
    MAX_ATTEMPTS,
    MINDSHUB_SOURCES,
    READ_DELAY,
    RETRY_DELAY,
    UNPRICED_ATTEMPTS,
    MindshubSource,
    NextRead,
    UsageTarget,
    mark_anton_mindshub_source,
    mark_unread_activity_due,
    read_next_due,
)
from cowork.factory.mindshub_usage import InferenceCredential, MindshubTotal, anton_local_counts, store_mindshub_total
from cowork.factory.models import FactoryClaudeUsagePeriod, FactoryMindshubRead, FactorySessionRecordRow, FactoryWorkItemRow
from cowork.factory.pr_records import apply_pr_observations
from cowork.factory.records import launch_pick, read_session_record
from cowork.factory.session_end import SessionNotFound
from cowork.factory.session_rows import read_session_state
from cowork.factory.stop_commands import NoSuchAgent, StopObservation, StopRequest, observe_stop, request_stops
from cowork.factory.work_item_contracts import CLOSED_WORK_ITEM_STATES, PullRequestRef
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_claude_hook_integration as hooks
from tests.factory import test_engine_mindshub_total as total_tests
from tests.factory import test_launch_go as launch_go
from tests.factory import test_session_end as end_tests
from tests.factory.test_engine_launch import _go, _prepare, _start, local_engine  # noqa: F401 - a fixture
from tests.factory.test_engine_mindshub_total import (
    KEY,
    MINDS_URL,
    _answer,
    _engine_session,
    _mark,
    _mark_due,
    _marks,
    _mindshub_columns,
)
from tests.factory.test_factory_hooks_transport import sidecar  # noqa: F401 - a fixture
from tests.factory.test_handoffs import asks
from tests.factory.test_hosted_tab_end import PID, _exit, _spawn
from tests.factory.test_measurement_usage import _at, _end, _item, _launch, _submit
from tests.factory.test_pr_records import BRANCH, REPO, _explicit, _pr
from tests.factory.test_start_box import api, body  # noqa: F401 - fixtures
from tests.support.coding.service_fakes import FakeSession, wait_for_turn_thread
from tests.test_router_probe_lifespan import boot  # noqa: F401 - a fixture

mindshub = total_tests.mindshub
minds_key = total_tests.minds_key
priced_store = total_tests.priced_store

OWNER = "owner"


def _state(*, store, turn: dict) -> str | None:
    return read_session_state(db_uri=store.db_uri, user_id=turn["user_id"], project_id=turn["project_id"],
                              session_id=turn["session_id"])


def _engine_stop(*, store, turn: dict, turn_index: int = 0, seconds: int = 20) -> None:
    """The engine's report of the turn the user's Stop canceled."""
    append_event(db_uri=store.db_uri, event=ev.TurnEnded(
        **turn, at=_at(seconds), data=ev.TurnEndedData(turn_index=turn_index, reason="interrupt"),
    ))


def _resume(*, store, turn: dict, turn_index: int, seconds: int) -> None:
    """The user's next message, which opens another turn of a stopped or idle agent."""
    append_event(db_uri=store.db_uri, event=ev.TurnStarted(
        **turn, at=_at(seconds), data=ev.TurnStartedData(turn_index=turn_index, opened_by="user"),
    ))


def _submit_in_turn(*, store, turn: dict, turn_index: int, request_id: str, seconds: int, **fields) -> None:
    """``_submit`` for one of the engine agent's later turns."""
    request = RequestInput(
        session_id=turn["session_id"], harness_session_id=turn["harness_session_id"], turn_index=turn_index,
        request_id=request_id, began_at=_at(seconds), model="gpt-6.1-sol", effort="high", source="engine",
        tokens=Tokens(input_uncached=10, output=1), route="mindshub", **fields,
    )
    record_request(db_uri=store.db_uri, request=request, now=request.began_at)


def _launch_seq(*, store, session_id: str) -> int:
    return max(row.seq for row in events_after(db_uri=store.db_uri, after=0)
               if row.session_id == session_id and row.kind == "session.launching")


def _scope(*, store, item, session_id: str, harness: str, flow_agent: str) -> SessionScope:
    """The capability scope of the agent's own launch, as its Factory MCP token carries it."""
    return SessionScope(db_uri=store.db_uri, user_id=OWNER, project_id=item.project_id, work_item_id=item.id,
                        harness=harness, flow_agent=flow_agent, launch_mode=None,
                        launch_seq=_launch_seq(store=store, session_id=session_id))


def _close(state: str) -> work_items.Apply:
    """The work item change that moves its state to ``state``."""
    def apply(session: Session, row: FactoryWorkItemRow) -> None:
        row.state = state

    return apply


def _serve_with_session_id(monkeypatch, harness: str, *,
                           served: Callable[[FactorySessionRecordRow], bool] = lambda record: True) -> None:
    """Register a MindsHub source for ``harness`` whose one Langfuse id is the session's own id."""
    monkeypatch.setitem(MINDSHUB_SOURCES, harness, MindshubSource(
        served=served, target=lambda session, mark: UsageTarget([mark.session_id], mindshub_reads.engine_inference_credential()),
    ))


@pytest.mark.parametrize("saved", [False, True], ids=["organization", "saved-key"])
def test_hosted_usage_waits_for_the_proxy_payer_and_reads_again_after_resume(
    priced_store, factory_work_item_project, mindshub, minds_key, monkeypatch, saved,
):
    item = _item(store=priced_store, project=factory_work_item_project)
    turn = _launch(store=priced_store, item=item, session_id="hosted", agent="start_work",
                   harness="claude_code", launch_mode="mindshub", first=True)
    key = "mdb_test_saved" if saved else "mdb_first_turn"
    origin = "https://hosted.example"
    access = ClaudeAccess()
    monkeypatch.setattr(mindshub_reads, "desktop_access", access)
    monkeypatch.setattr(mindshub_reads, "caller_inference_origin", lambda: origin)
    held = {"value": key if saved else "test-session-token"}
    monkeypatch.setattr(runtime_credential, "get_minds_credential", lambda: held["value"])
    turn_key = {"value": key}
    monkeypatch.setattr(runtime_credential, "get_pinned_inference_credential",
                        lambda org: turn_key["value"] if org == "org" else None)
    access.handoff(account_id=OWNER, active_org="org", key_changed=False)

    def proxy():
        return record_proxy_reach(db_uri=priced_store.db_uri, session_id="hosted", identity=access.identity,
                                  origin=origin, key_digest=access.billing_credential().saved_key_digest,
                                  launch_seq=_launch_seq(store=priced_store, session_id="hosted"))

    usage_id = proxy()
    assert usage_id == "hosted"
    if not saved:
        turn_key["value"] = "mdb_new_turn"
        assert proxy() == usage_id
        turn_key["value"] = key = "mdb_after_close"
    _end(store=priced_store, turn=turn)
    access.handoff(account_id=OWNER, active_org="different", key_changed=False)
    now = datetime.now(UTC) + timedelta(minutes=5)
    assert read_next_due(db_uri=priced_store.db_uri, now=now) == NextRead(IDLE_WAIT_S, wake_on_commit=False)
    assert not mindshub.seen

    # The waiting hosted session must not starve a ready engine read.
    _engine_session(store=priced_store, project=factory_work_item_project)
    assert read_next_due(db_uri=priced_store.db_uri, now=now) == NextRead(0.0)
    assert mindshub.paths() == [b"/v1/usage/sessions/h-engine", b"/v1/usage/sessions/thread-sub"]
    mindshub.seen.clear()
    now += timedelta(seconds=IDLE_WAIT_S)
    access.handoff(account_id=OWNER, active_org="org", key_changed=False)
    monkeypatch.setattr(mindshub_reads, "caller_inference_origin", lambda: "https://other.example")
    assert read_next_due(db_uri=priced_store.db_uri, now=now) == NextRead(IDLE_WAIT_S, wake_on_commit=False)
    monkeypatch.setattr(mindshub_reads, "caller_inference_origin", lambda: origin)
    if saved:
        held["value"] = "mdb_changed"
        assert read_next_due(db_uri=priced_store.db_uri, now=now) == NextRead(IDLE_WAIT_S, wake_on_commit=False)
        held["value"] = key
    assert not mindshub.seen

    mindshub.answer(usage_id, body=_answer(session_id=usage_id, estimated_cost_usd=0.25))
    assert read_next_due(db_uri=priced_store.db_uri, now=now) == NextRead(0.0)
    assert _mindshub_columns(store=priced_store, session_id="hosted") == (250_000, 0, False)

    _resume(store=priced_store, turn=turn, turn_index=1, seconds=30)
    _engine_stop(store=priced_store, turn=turn, turn_index=1, seconds=45)
    mindshub.answer(usage_id, body=_answer(session_id=usage_id, estimated_cost_usd=0.75,
                                         unpriced_requests=1, truncated=True))
    assert read_next_due(db_uri=priced_store.db_uri, now=now) == NextRead(0.0)
    assert _mindshub_columns(store=priced_store, session_id="hosted") == (750_000, 1, True)
    assert len(mindshub.seen) == 2
    for request in mindshub.seen:
        assert str(request.url) == f"{origin}/v1/usage/sessions/{usage_id}"
        assert request.headers["authorization"] == f"Bearer {key}"


@pytest.fixture
def hosted_payer(priced_store, monkeypatch):
    access = ClaudeAccess()
    origin = "https://hosted.example"
    held = {"key": "mdb_first_payer"}
    monkeypatch.setattr(runtime_credential, "get_minds_credential", lambda: held["key"])
    monkeypatch.setattr(mindshub_reads, "caller_inference_origin", lambda: origin)
    monkeypatch.setattr(mindshub_reads, "desktop_access", access)
    access.handoff(account_id=OWNER, active_org="org", key_changed=False)

    def switch(key):
        held["key"] = key
        access.handoff(account_id=OWNER, active_org="org", key_changed=True)

    def reach(session_id, seq):
        return record_proxy_reach(db_uri=priced_store.db_uri, session_id=session_id, launch_seq=seq,
                                  identity=access.identity, origin=origin,
                                  key_digest=access.billing_credential().saved_key_digest)

    return switch, reach


@pytest.mark.sqlite_only
@pytest.mark.parametrize("action", ["matching-proxy", "matching-worker", "renewed-proxy"])
def test_upgraded_receipt_proves_the_old_key_or_reserves_a_new_gateway_id(
    priced_store, factory_work_item_project, mindshub, monkeypatch, action,
):
    store = priced_store
    tab = "hosted"
    item = _item(store=store, project=factory_work_item_project)
    _launch(store=store, item=item, session_id=tab, agent="build", harness="claude_code",
            first=True, launch_mode="mindshub")
    seq = _launch_seq(store=store, session_id=tab)
    access = ClaudeAccess()
    origin = "https://hosted.example"
    turn_key = {"value": "mdb_original_turn"}
    monkeypatch.setattr(runtime_credential, "get_minds_credential", lambda: "desktop-session")
    monkeypatch.setattr(runtime_credential, "get_pinned_inference_credential", lambda org: turn_key["value"])
    monkeypatch.setattr(mindshub_reads, "desktop_access", access)
    monkeypatch.setattr(mindshub_reads, "caller_inference_origin", lambda: origin)
    access.handoff(account_id=OWNER, active_org="org", key_changed=False)
    old_digest = hashlib.sha256(turn_key["value"].encode()).hexdigest()
    now = datetime.now(UTC)
    _mark_due(store=store, session_id=tab, now=now)
    engine = migration_engine(db_uri=store.db_uri)
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, "c6835d42ea91")
            connection.exec_driver_sql("""
                UPDATE factory_mindshub_reads SET claude_proxy_launch_seq = ?, claude_proxy_account = ?,
                    claude_proxy_org = 'org', claude_proxy_origin = ?, claude_proxy_key_digest = ?
                WHERE session_id = ?
            """, (seq, OWNER, origin, old_digest, tab))
            command.upgrade(config, "heads")
    finally:
        engine.dispose()

    def reach():
        credential = access.billing_credential()
        return record_proxy_reach(db_uri=store.db_uri, session_id=tab, launch_seq=seq, identity=access.identity,
                                  origin=origin, key_digest=credential.saved_key_digest,
                                  credential_fingerprint=credential.fingerprint)

    if action == "renewed-proxy":
        turn_key["value"] = "mdb_renewed_turn"
        assert read_next_due(db_uri=store.db_uri, now=now + READ_DELAY) == NextRead(IDLE_WAIT_S, wake_on_commit=False)
        assert not mindshub.seen
        usage_id = reach()
        assert usage_id and usage_id != tab
    else:
        usage_id = tab
        if action == "matching-proxy":
            assert reach() == tab

    mindshub.answer(usage_id, body=_answer(session_id=usage_id, estimated_cost_usd=0.25))
    assert read_next_due(db_uri=store.db_uri, now=now + READ_DELAY) == NextRead(0.0)
    assert mindshub.paths() == [f"/v1/usage/sessions/{usage_id}".encode()]
    if action == "renewed-proxy":
        assert _mindshub_columns(store=store, session_id=tab) == (None, None, False)
        with read_transaction(db_uri=store.db_uri) as session:
            assert session.get(FactoryClaudeUsagePeriod, tab).legacy_digest
        turn_key["value"] = "mdb_original_turn"
        mindshub.answer(tab, body=_answer(session_id=tab, estimated_cost_usd=0.10))
        assert read_next_due(db_uri=store.db_uri, now=now + READ_DELAY) == NextRead(0.0)
        assert _mindshub_columns(store=store, session_id=tab) == (350_000, 0, False)
    else:
        assert _mindshub_columns(store=store, session_id=tab) == (250_000, 0, False)
    with read_transaction(db_uri=store.db_uri) as session:
        period = session.get(FactoryClaudeUsagePeriod, tab)
        assert (period.key_digest, period.legacy_digest) == (None, False)
    turn_key["value"] = "mdb_yet_another_turn"
    assert reach() == usage_id


@pytest.mark.sqlite_only
@pytest.mark.parametrize("visited_after_delete", [False, True])
def test_upgrade_preserves_a_preexisting_records_delete(
    priced_store, factory_work_item_project, mindshub, hosted_payer, visited_after_delete,
):
    store = priced_store
    _, reach = hosted_payer
    tab = "hosted"
    item = _item(store=store, project=factory_work_item_project)
    _launch(store=store, item=item, session_id=tab, agent="build", harness="claude_code",
            first=True, launch_mode="mindshub")
    seq = _launch_seq(store=store, session_id=tab)
    engine = migration_engine(db_uri=store.db_uri)
    try:
        with engine.begin() as db:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = db
            command.downgrade(config, "c6835d42ea91")
            db.exec_driver_sql("""
                UPDATE factory_session_rows SET projection = json_set(projection, '$.reseeded_launch_seq', ?)
                WHERE session_id = ?
            """, (seq, tab))
            db.exec_driver_sql("""
                INSERT OR IGNORE INTO factory_mindshub_reads (session_id, mark_seq, attempts)
                VALUES (?, 1, 0)
            """, (tab,))
            if visited_after_delete:
                db.exec_driver_sql("""
                    UPDATE factory_mindshub_reads SET claude_proxy_launch_seq = ?, claude_proxy_account = ?,
                        claude_proxy_org = 'org', claude_proxy_origin = 'https://hosted.example', claude_proxy_key_digest = ?
                    WHERE session_id = ?
                """, (seq, OWNER, hashlib.sha256(b"mdb_first_payer").hexdigest(), tab))
                db.exec_driver_sql("""
                    UPDATE factory_run_rollups SET usd_mindshub_total = 400000, mindshub_unpriced_requests = 1,
                           mindshub_truncated = 1 WHERE session_id = ?
                """, (tab,))
            command.upgrade(config, "heads")
        with pytest.raises(RuntimeError, match="separated Claude usage periods"), engine.begin() as db:
            config.attributes["connection"] = db
            command.downgrade(config, "c6835d42ea91")
    finally:
        engine.dispose()
    assert _mindshub_columns(store=store, session_id=tab) == (None, None, False)
    new_id = reach(tab, seq)
    assert new_id and new_id != tab
    now = datetime.now(UTC)
    _mark_due(store=store, session_id=tab, now=now)
    mindshub.answer(new_id, body=_answer(session_id=new_id, estimated_cost_usd=0.10))
    assert read_next_due(db_uri=store.db_uri, now=now + READ_DELAY) == NextRead(0.0)
    assert mindshub.paths() == [f"/v1/usage/sessions/{new_id}".encode()]
    assert _mindshub_columns(store=store, session_id=tab) == (
        (None, None, False) if visited_after_delete else (100_000, 0, False)
    )


def test_blocked_prefix_is_deferred_before_sleeping_for_a_future_mark(
    priced_store, factory_work_item_project, monkeypatch,
):
    for name in ("blocked-a", "blocked-b", "future"):
        _engine_session(store=priced_store, project=factory_work_item_project, session_id=name)
    now = datetime.now(UTC)
    for name in ("blocked-a", "blocked-b"):
        _mark_due(store=priced_store, session_id=name, now=now - READ_DELAY)
    _mark_due(store=priced_store, session_id="future", now=now)
    visited = []
    def target(session, mark):
        visited.append(mark.session_id)
        return None
    monkeypatch.setitem(MINDSHUB_SOURCES, "codex_engine", MindshubSource(served=lambda record: True, target=target))
    assert read_next_due(db_uri=priced_store.db_uri, now=now) == NextRead(READ_DELAY.total_seconds())
    assert sorted(visited) == ["blocked-a", "blocked-b"]
    visited.clear()
    assert read_next_due(db_uri=priced_store.db_uri, now=now) == NextRead(READ_DELAY.total_seconds())
    assert visited == []


@pytest.mark.parametrize("first_read", [True, False], ids=["first-payer-covered", "first-payer-waiting"])
def test_relaunch_under_another_payer_retains_each_period(
    priced_store, factory_work_item_project, mindshub, hosted_payer, first_read,
):
    from tests.factory.test_otlp_store import launch

    switch, reach = hosted_payer
    store = priced_store
    now = datetime.now(UTC)
    def start(second):
        cap = launch(store, factory_work_item_project, second, launch_mode="mindshub")
        return reach(cap.session_id, cap.scope.launch_seq)

    def stop_and_read():
        assert _mark_due(store=store, session_id="tab", now=now)
        assert read_next_due(db_uri=store.db_uri, now=now + READ_DELAY) == NextRead(0.0)

    first = start(0)
    assert first == "tab"
    mindshub.answer(first, body=_answer(session_id=first, estimated_cost_usd=0.25, truncated=True))
    if first_read:
        stop_and_read()
        assert _mindshub_columns(store=store) == (250_000, 0, True)
    switch("mdb_second_payer")
    second = start(20)
    assert second and second != first
    assert _mindshub_columns(store=store) == (None, None, False)
    mindshub.answer(second, body=_answer(session_id=second, estimated_cost_usd=0.10, unpriced_requests=1))
    stop_and_read()
    if not first_read:
        assert _mindshub_columns(store=store) == (None, None, False)
        switch("mdb_first_payer")
        assert read_next_due(db_uri=store.db_uri, now=now + READ_DELAY + RETRY_DELAY) == NextRead(0.0)
    assert _mindshub_columns(store=store) == (350_000, 1, True)


@pytest.mark.parametrize("in_flight", [True, False], ids=["during-read", "after-read"])
def test_deleted_usage_stays_out_of_later_reads(
    priced_store, factory_work_item_project, hosted_payer, mindshub, monkeypatch, in_flight,
):
    store = priced_store
    _, reach = hosted_payer
    item = _item(store=store, project=factory_work_item_project)
    _launch(store=store, item=item, session_id="hosted", agent="build", harness="claude_code",
            first=True, launch_mode="mindshub")
    seq = _launch_seq(store=store, session_id="hosted")
    old_id = reach("hosted", seq)
    assert old_id == "hosted"
    mindshub.answer(old_id, body=_answer(session_id=old_id, estimated_cost_usd=0.25,
                                        unpriced_requests=2, truncated=True))
    now = datetime.now(UTC) + timedelta(minutes=1)
    assert _mark_due(store=store, session_id="hosted", now=now)
    def delete():
        records_delete.delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    if in_flight:
        original_read = mindshub_reads.read_mindshub_total
        def delete_during_read(**kwargs):
            total = original_read(**kwargs)
            delete()
            return total
        with monkeypatch.context() as patch:
            patch.setattr(mindshub_reads, "read_mindshub_total", delete_during_read)
            read_next_due(db_uri=store.db_uri, now=now + READ_DELAY)
    else:
        read_next_due(db_uri=store.db_uri, now=now + READ_DELAY)
        assert _mindshub_columns(store=store, session_id="hosted") == (250_000, 2, True)
        delete()
    assert _mindshub_columns(store=store, session_id="hosted") == (None, None, False)
    new_id = reach("hosted", seq)
    assert new_id and new_id != old_id
    mindshub.answer(new_id, body=_answer(session_id=new_id, estimated_cost_usd=0.10))
    assert _mark_due(store=store, session_id="hosted", now=now)
    read_next_due(db_uri=store.db_uri, now=now + READ_DELAY)
    assert mindshub.paths()[-1] == f"/v1/usage/sessions/{new_id}".encode()
    assert _mindshub_columns(store=store, session_id="hosted") == (100_000, 0, False)


def _mark_seqs(*, store) -> dict[str, int]:
    return {mark.session_id: mark.mark_seq for mark in _marks(store=store)}


def _drop_marks(*, store) -> None:
    """Empty ``factory_mindshub_reads``, as a store that the preceding sidecar wrote holds it.

    The downgrade to the preceding sidecar drops the table, and the upgrade
    creates it empty, so every agent that sidecar recorded has no mark.
    """
    with write_transaction(db_uri=store.db_uri) as session:
        session.exec(delete(FactoryMindshubRead))


def _activity(*, store, session_id: str) -> datetime:
    with read_transaction(db_uri=store.db_uri) as session:
        return session.get(FactorySessionRecordRow, session_id).last_activity_at


def _read_logs(*, caplog) -> list[tuple[int, str, str | None]]:
    """The level, message and session id of each line ``cowork.factory.mindshub_reads`` logged."""
    return [(record.levelno, record.message, getattr(record, "session_id", None))
            for record in caplog.records if record.name == mindshub_reads.__name__]


def _link_prs(*, store, item, numbers: list[int], who: str) -> None:
    """Link ``numbers`` to the work item as the user's explicit PR links, all from ``who``."""
    refs = [PullRequestRef(repo=REPO, number=number, branch=BRANCH, session_id=who, linked_by="user",
                           merge_after=[], state="open", ci="none") for number in numbers]
    with write_transaction(db_uri=store.db_uri) as session:
        session.get(FactoryWorkItemRow, item.id).prs = [ref.model_dump(mode="json") for ref in refs]


async def _until(*, predicate: Callable[[], bool], timeout_s: float = 10.0) -> None:
    """Wait until ``predicate``, run on a worker thread, answers True."""
    async with asyncio.timeout(timeout_s):
        while not await asyncio.to_thread(predicate):
            await asyncio.sleep(0.02)


# Each trigger


def test_each_stop_of_an_engine_agent_reads_its_total_again(priced_store, factory_work_item_project, mindshub,
                                                            minds_key):
    """A Codex engine agent's Stop marks its read. The read at the due time stores the
    sum of its ids' estimates, and a second turn's Stop stores the larger new sum."""
    item = _item(store=priced_store, project=factory_work_item_project)
    turn = _launch(store=priced_store, item=item, session_id="engine", agent="start_work", harness="codex_engine",
                   first=True)
    _submit(store=priced_store, turn=turn, request_id="main-1", seconds=0, model="gpt-6.1-sol",
            tokens=Tokens(input_uncached=10, output=1), route="mindshub")
    _submit(store=priced_store, turn=turn, request_id="child-1", seconds=4, model="gpt-6.1-sol",
            tokens=Tokens(input_uncached=10, output=1), route="mindshub",
            maker="subagent", agent_id="thread-sub", agent_type="worker")
    assert _marks(store=priced_store) == []

    _engine_stop(store=priced_store, turn=turn)

    assert _state(store=priced_store, turn=turn) == "stopped"
    first = _mark(store=priced_store, session_id="engine")
    assert (first.mark_seq, first.attempts) == (1, 0) and first.due_at is not None
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.25))
    mindshub.answer("thread-sub", body=_answer(session_id="thread-sub", estimated_cost_usd=0.000125))
    # Before its due time the worker reads nothing and sleeps until then.
    assert read_next_due(db_uri=priced_store.db_uri, now=first.due_at - timedelta(seconds=10)) == NextRead(10.0)
    assert mindshub.seen == []
    assert read_next_due(db_uri=priced_store.db_uri, now=first.due_at) == NextRead(0.0)
    # 0.25 + 0.000125 = 0.250125 USD.
    assert _mindshub_columns(store=priced_store, session_id="engine") == (250_125, 0, False)
    assert _mark(store=priced_store, session_id="engine").due_at is None

    _resume(store=priced_store, turn=turn, turn_index=1, seconds=60)
    _submit_in_turn(store=priced_store, turn=turn, turn_index=1, request_id="main-2", seconds=61)
    _submit_in_turn(store=priced_store, turn=turn, turn_index=1, request_id="child-2", seconds=62,
                    maker="subagent", agent_id="thread-sub-2", agent_type="worker")
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.5))
    mindshub.answer("thread-sub-2", body=_answer(session_id="thread-sub-2", estimated_cost_usd=0.1))
    _engine_stop(store=priced_store, turn=turn, turn_index=1, seconds=80)

    assert _state(store=priced_store, turn=turn) == "stopped"
    second = _mark(store=priced_store, session_id="engine")
    assert second.mark_seq == 2 and second.due_at is not None
    assert read_next_due(db_uri=priced_store.db_uri, now=second.due_at) == NextRead(0.0)
    # 0.5 + 0.000125 + 0.1 = 0.600125 USD replaces the first read's 0.250125.
    assert _mindshub_columns(store=priced_store, session_id="engine") == (600_125, 0, False)
    assert mindshub.paths() == [
        b"/v1/usage/sessions/h-engine", b"/v1/usage/sessions/thread-sub",
        b"/v1/usage/sessions/h-engine", b"/v1/usage/sessions/thread-sub", b"/v1/usage/sessions/thread-sub-2",
    ]


def _stop_button(*, store, turn: dict, turn_index: int, receipt_first: bool) -> None:
    """The Stop button on a working engine agent, through the desktop's Stop protocol.

    ``request_stops`` records ``stop.requested`` and claims the stop, the desktop
    reports ``authorized``, and the engine reports the canceled turn. The
    ``awaiting_confirmation`` receipt carries a time before the engine's report
    and reaches the sidecar before or after it, as in
    ``tests.factory.test_session_records``.
    """
    batch = request_stops(db_uri=store.db_uri, owner=OWNER, request=StopRequest(session_id=turn["session_id"]))
    (command,) = batch.commands
    sent = datetime.now(UTC)

    def receipt(outcome: str, at: datetime) -> None:
        observe_stop(db_uri=store.db_uri, owner=OWNER, observation=StopObservation(
            session_id=turn["session_id"], attempt_id=command.attempt_id, outcome=outcome, at=at,
        ))

    receipt("authorized", sent)
    if receipt_first:
        receipt("awaiting_confirmation", sent + timedelta(milliseconds=1))
    append_event(db_uri=store.db_uri, event=ev.TurnEnded(
        **turn, at=sent + timedelta(milliseconds=5), data=ev.TurnEndedData(turn_index=turn_index, reason="interrupt"),
    ))
    if not receipt_first:
        receipt("awaiting_confirmation", sent + timedelta(milliseconds=1))


@pytest.mark.parametrize("receipt_first", [True, False], ids=["receipt-first", "interrupt-first"])
def test_the_stop_button_marks_one_read_per_stop_in_either_receipt_order(
    priced_store, factory_work_item_project, mindshub, minds_key, receipt_first,
):
    """Neither the request nor a receipt marks the agent; the engine's report of the
    canceled turn marks it once per Stop, and each read stores the new total."""
    item = _item(store=priced_store, project=factory_work_item_project)
    turn = _launch(store=priced_store, item=item, session_id="engine", agent="start_work", harness="codex_engine",
                   first=True)
    _submit(store=priced_store, turn=turn, request_id="main-1", seconds=0, model="gpt-6.1-sol",
            tokens=Tokens(input_uncached=10, output=1), route="mindshub")
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.25))

    for turn_index, usd, micros in ((0, 0.25, 250_000), (1, 0.4, 400_000)):
        if turn_index:
            # The user's next message, timed after the first stop's events.
            append_event(db_uri=priced_store.db_uri, event=ev.TurnStarted(
                **turn, at=datetime.now(UTC), data=ev.TurnStartedData(turn_index=turn_index, opened_by="user"),
            ))
            mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=usd))
        before = datetime.now(UTC)
        _stop_button(store=priced_store, turn=turn, turn_index=turn_index, receipt_first=receipt_first)
        after = datetime.now(UTC)

        assert _state(store=priced_store, turn=turn) == "stopped"
        stops = [row for row in events_after(db_uri=priced_store.db_uri, after=0)
                 if row.session_id == "engine" and row.kind == "stopped"]
        assert len(stops) == turn_index + 1
        mark = _mark(store=priced_store, session_id="engine")
        assert (mark.mark_seq, mark.attempts) == (turn_index + 1, 0)
        assert before + READ_DELAY <= mark.due_at <= after + READ_DELAY
        assert read_next_due(db_uri=priced_store.db_uri, now=mark.due_at) == NextRead(0.0)
        assert _mindshub_columns(store=priced_store, session_id="engine") == (micros, 0, False)
        assert _mark(store=priced_store, session_id="engine").due_at is None


@pytest.mark.parametrize(("exit_code", "endings", "ended_state", "marks"), [
    # The exit's write marks it twice: its session.ended, and the recovery hand-off ask that end opens.
    (0, [("session.ended", "launcher", "process_exit")], "done", 2),
    # Its failed marks it, its session.ended marks it again, and so does the recovery hand-off ask that end opens.
    (1, [("failed", "launcher", "process_exit"), ("session.ended", "launcher", "process_exit")], "failed", 3),
], ids=["exit-0", "exit-1"])
def test_a_claude_mindshub_tabs_process_exit_marks_and_reads_it(priced_store, factory_work_item_project, mindshub,
                                                                minds_key, monkeypatch, exit_code, endings,
                                                                ended_state, marks):
    """A Claude · MindsHub tab whose process exits on its own, with no End agent, is
    marked by the exit's write, and its total is stored once an id source exists."""
    _serve_with_session_id(monkeypatch, "claude_code", served=MINDSHUB_SOURCES["claude_code"].served)
    # A hosted tab's session id is the harness's own UUID.
    tab = str(uuid4())
    item = _item(store=priced_store, project=factory_work_item_project)
    turn = _launch(store=priced_store, item=item, session_id=tab, agent="start_work",
                   harness="claude_code", launch_mode="mindshub", first=True)
    _spawn(store=priced_store, session_id=tab)
    assert _marks(store=priced_store) == []

    _exit(store=priced_store, session_id=tab, exit_code=exit_code)

    observed = [(row.kind, row.source, row.data.get("reason"))
                for row in events_after(db_uri=priced_store.db_uri, after=0)
                if row.session_id == tab and row.kind in {"session.ended", "failed", "interrupted"}]
    assert observed == endings
    assert _state(store=priced_store, turn=turn) == ended_state
    mark = _mark(store=priced_store, session_id=tab)
    assert mark.mark_seq == marks and mark.due_at is not None
    mindshub.answer(tab, body=_answer(session_id=tab, estimated_cost_usd=0.75))

    assert read_next_due(db_uri=priced_store.db_uri, now=mark.due_at) == NextRead(0.0)

    assert mindshub.paths() == [f"/v1/usage/sessions/{tab}".encode()]
    assert _mindshub_columns(store=priced_store, session_id=tab) == (750_000, 0, False)


@pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="Unix desktop socket")
async def test_a_claude_mindshub_tabs_exit_command_ends_it_with_its_hook_reason_and_marks_it(sidecar, factory_home):
    """/exit at Claude's prompt: Claude posts SessionEnd with ``prompt_input_exit`` before
    its process exits. The hook alone ends nothing; the process exit ends the session with
    the hook's reason, and that write marks the agent once more than its last turn end did."""
    session_id = str(uuid4())
    pick = ev.HarnessPick(harness="claude_code", launch_mode="mindshub", mode="manual")
    launch_seq = append_event(db_uri=factory_home.db_uri, event=ev.SessionLaunching(
        user_id=OWNER, project_id="project", work_item_id="item", session_id=session_id,
        harness="claude_code", source="launcher", data=ev.SessionLaunchingData(
            name="Exit command", mode="manual", flow_agent="build", launch_mode="mindshub",
            launch=launch_pick(launched=pick), started_by="user",
        ),
    )).row.seq
    headers = {**launch_go.DESKTOP, LAUNCH_SEQ_HEADER: str(launch_seq)}
    async with sidecar() as running:
        await hooks.register(server=running, session_id=session_id)
        spawn = await running.api.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=headers, json={
            "harness_session_id": hooks.CONVERSATION, "pid": PID, "cwd": "/test/project", "worktree": None,
            "extra_dirs": [], "resume_effort": None, "permission_pick": None, "cowork_tools": "flags",
        })
        assert spawn.status_code == 204, spawn.text
        await hooks.post(server=running, hook=hooks.payload("SessionStart", source="startup"))
        await hooks.post(server=running, hook=hooks.payload("UserPromptSubmit", prompt="one turn"))
        await hooks.post(server=running, hook=hooks.payload("Stop", last_assistant_message="done"))
        assert _mark(store=factory_home, session_id=session_id).mark_seq == 1
        await hooks.post(server=running, hook=hooks.payload("SessionEnd", reason="prompt_input_exit"))
        assert _mark(store=factory_home, session_id=session_id).mark_seq == 1
        before = datetime.now(UTC)
        exited = await running.api.post(HOSTED_TAB_EXIT_PATH.format(session_id=session_id), headers=headers, json={
            "quitting": False, "exit_code": 0, "pid": PID,
        })
        after = datetime.now(UTC)
        assert exited.status_code == 204, exited.text

    endings = [(row.kind, row.source, row.data.get("reason"))
               for row in events_after(db_uri=factory_home.db_uri, after=0)
               if row.session_id == session_id and row.kind in {"session.ended", "failed", "interrupted"}]
    assert endings == [("session.ended", "hook", "prompt_input_exit")]
    assert read_session_state(db_uri=factory_home.db_uri, user_id=OWNER, project_id="project",
                              session_id=session_id) == "done"
    mark = _mark(store=factory_home, session_id=session_id)
    assert (mark.mark_seq, mark.attempts) == (2, 0)
    assert before + READ_DELAY <= mark.due_at <= after + READ_DELAY


@pytest.mark.parametrize("how", ["stop", "stop_now"])
def test_a_claude_mindshub_tabs_stop_of_a_working_turn_marks_and_reads_it(priced_store, factory_work_item_project,
                                                                          mindshub, minds_key, monkeypatch, how):
    """Stop, and Stop now after Claude offers it, on a Claude · MindsHub tab whose turn is
    working: the desktop's watcher sees the turn stop, the ``stopped`` it reports moves the
    tab to stopped, that write marks the agent, and its total is stored once an id source
    exists."""
    _serve_with_session_id(monkeypatch, "claude_code", served=MINDSHUB_SOURCES["claude_code"].served)
    tab = str(uuid4())
    item = _item(store=priced_store, project=factory_work_item_project)
    turn = _launch(store=priced_store, item=item, session_id=tab, agent="start_work",
                   harness="claude_code", launch_mode="mindshub", first=True)
    assert _marks(store=priced_store) == []
    (command,) = request_stops(db_uri=priced_store.db_uri, owner=OWNER, request=StopRequest(session_id=tab)).commands

    def receipt(outcome: str) -> None:
        # Each receipt carries the time the desktop saw it, after the sidecar's own writes.
        observe_stop(db_uri=priced_store.db_uri, owner=OWNER, observation=StopObservation(
            session_id=tab, attempt_id=command.attempt_id, outcome=outcome, at=datetime.now(UTC),
        ))

    receipt("authorized")
    receipt("dispatched")
    if how == "stop_now":
        receipt("force_offered")
        (forced,) = request_stops(db_uri=priced_store.db_uri, owner=OWNER,
                                  request=StopRequest(session_id=tab, force=True)).commands
        assert (forced.attempt_id, forced.force) == (command.attempt_id, True)
        receipt("force_authorized")
        receipt("forced")
    receipt("stopped")

    assert _state(store=priced_store, turn=turn) == "stopped"
    assert [row.data["how"] for row in events_after(db_uri=priced_store.db_uri, after=0)
            if row.session_id == tab and row.kind == "stopped"] == ["force" if how == "stop_now" else "now"]
    mark = _mark(store=priced_store, session_id=tab)
    assert mark.mark_seq == 1 and mark.due_at is not None
    mindshub.answer(tab, body=_answer(session_id=tab, estimated_cost_usd=0.75))

    assert read_next_due(db_uri=priced_store.db_uri, now=mark.due_at) == NextRead(0.0)

    assert mindshub.paths() == [f"/v1/usage/sessions/{tab}".encode()]
    assert _mindshub_columns(store=priced_store, session_id=tab) == (750_000, 0, False)


@pytest.mark.parametrize(("historical", "marks"), [(True, False), (False, True)])
def test_only_a_restored_end_that_settles_the_writer_marks_a_claude_mindshub_tab(
    priced_store, factory_work_item_project, monkeypatch, historical, marks,
):
    """The Library tray's restored end of a prompt still queued under a
    running turn is ``historical``: no model ran for it, so a read already
    due keeps its time and its attempts. A restored end that settles the
    writer marks the agent as any turn end does."""
    _serve_with_session_id(monkeypatch, "claude_code", served=MINDSHUB_SOURCES["claude_code"].served)
    tab = str(uuid4())
    item = _item(store=priced_store, project=factory_work_item_project)
    turn = _launch(store=priced_store, item=item, session_id=tab, agent="start_work",
                   harness="claude_code", launch_mode="mindshub", first=True)
    _end(store=priced_store, turn=turn)
    due = datetime.now(UTC) + timedelta(seconds=30)
    with write_transaction(db_uri=priced_store.db_uri) as session:
        mark = session.get(FactoryMindshubRead, tab)
        mark.due_at, mark.attempts = due, 2
        session.add(mark)
    before = _mark(store=priced_store, session_id=tab)

    append_event(db_uri=priced_store.db_uri, event=ev.TurnEnded(
        **{**turn, "source": "sidecar"}, at=_at(40),
        data=ev.TurnEndedData(turn_index=0, reason="unknown", restored=True, historical=historical),
    ))
    after = _mark(store=priced_store, session_id=tab)
    if marks:
        assert (after.mark_seq, after.attempts) == (before.mark_seq + 1, 0)
        assert after.due_at != due
    else:
        assert (after.mark_seq, after.attempts, after.due_at) == (before.mark_seq, 2, due)


def test_quitting_cowork_interrupts_a_claude_mindshub_tabs_open_turn_and_marks_it(priced_store,
                                                                                  factory_work_item_project):
    """Cowork quits while a Claude · MindsHub tab's turn is open: desktop main reports the
    exit with ``quitting``, the turn is interrupted, and that write marks the agent."""
    tab = str(uuid4())
    item = _item(store=priced_store, project=factory_work_item_project)
    turn = _launch(store=priced_store, item=item, session_id=tab, agent="start_work",
                   harness="claude_code", launch_mode="mindshub", first=True)
    _spawn(store=priced_store, session_id=tab)
    assert _marks(store=priced_store) == []

    before = datetime.now(UTC)
    record_exit(db_uri=priced_store.db_uri, session_id=tab,
                exited=HostedTabExit(quitting=True, exit_code=None, pid=PID))
    after = datetime.now(UTC)

    endings = [(row.kind, row.source) for row in events_after(db_uri=priced_store.db_uri, after=0)
               if row.session_id == tab and row.kind in {"session.ended", "failed", "interrupted"}]
    assert endings == [("interrupted", "launcher")]
    assert _state(store=priced_store, turn=turn) == "interrupted"
    (mark,) = _marks(store=priced_store)
    assert (mark.session_id, mark.mark_seq, mark.attempts) == (tab, 1, 0)
    assert before + READ_DELAY <= mark.due_at <= after + READ_DELAY


async def test_an_engine_turn_that_shutdown_interrupted_is_marked_when_a_restarted_adapter_drains_it(
    api, body, local_engine, factory_home, monkeypatch,
):
    """``prepare_shutdown`` interrupts a running engine turn as Cowork quits, and the
    sidecar exits before its adapter writes the interruption. The next sidecar's adapter
    drains it, and that write marks the agent."""
    service, engine = local_engine
    release = threading.Event()
    start_turn = FakeSession.start_turn

    def delayed_start(runtime, prompt, attachments):
        turn_id = start_turn(runtime, prompt, attachments)
        assert release.wait(timeout=10)
        return turn_id

    monkeypatch.setattr(FakeSession, "start_turn", delayed_start)
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    session_id = str(uuid4())
    async with api as client:
        receipt = await _start(client=client, body=body)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        launched = await client.post(GO_CHECK_PATH, headers=launch_go.DESKTOP,
                                     json=_go(receipt=receipt, session_id=session_id))
        try:
            assert launched.status_code == 200, launched.text
            assert await asyncio.to_thread(engine.started.wait, 5)
            # The sidecar quits before its own adapter writes the interruption, so the
            # next sidecar's adapter is the one that drains it.
            await asyncio.to_thread(service.engine_events.close)
            assert service.prepare_shutdown() == 1
        finally:
            release.set()
        await asyncio.to_thread(wait_for_turn_thread, session_id)
    assert _marks(store=factory_home) == []

    before = datetime.now(UTC)
    EngineEventAdapter(db_uri=factory_home.db_uri, store=CodingStore(service.store.root)).drain(session_id=session_id)
    after = datetime.now(UTC)

    ended = [row.data["reason"] for row in events_after(db_uri=factory_home.db_uri, after=0)
             if row.session_id == session_id and row.kind == "turn.ended"]
    assert ended == ["interrupted"]
    assert read_session_state(db_uri=factory_home.db_uri, user_id=launch_go.OWNER, project_id=body["project_id"],
                              session_id=session_id) == "interrupted"
    (mark,) = _marks(store=factory_home)
    assert (mark.session_id, mark.mark_seq, mark.attempts) == (session_id, 1, 0)
    assert before + READ_DELAY <= mark.due_at <= after + READ_DELAY


def test_an_anton_build_agent_that_hands_off_is_read_when_its_pr_merges(priced_store, factory_work_item_project,
                                                                         mindshub, minds_key):
    """An Anton Build agent using MindsHub ends its turn,
    hands off with ``step_done`` and is never ended. The work item's PR outcome turning
    merged marks it again, and so does the work item's close, which the merge brings over an
    agent at rest. One read stores its total. An open PR and a repeated merge mark nothing."""
    item = _item(store=priced_store, project=factory_work_item_project)
    turn = _launch(store=priced_store, item=item, session_id="anton-build", agent="build", harness="anton", first=True)
    with write_transaction(db_uri=priced_store.db_uri) as session:
        mark_anton_mindshub_source(session=session, session_id="anton-build")
    _end(store=priced_store, turn=turn)
    scope = _scope(store=priced_store, item=item, session_id="anton-build", harness="anton", flow_agent="build")
    step_done(session_id="anton-build", scope=scope, args=StepDoneInput(summary="The fix is ready", next="review"))

    (handoff,) = asks(scope)
    assert (handoff.kind, handoff.session_id, handoff.proposal["flow_agent"]) == ("next_agent", "anton-build", "review")
    assert [row.kind for row in events_after(db_uri=priced_store.db_uri, after=0)
            if row.session_id == "anton-build" and row.kind == "session.ended"] == []
    # Dispatch, turn end, and the hand-off ask each marked it.
    assert _mark_seqs(store=priced_store) == {"anton-build": 3}
    _explicit(scope={"db_uri": priced_store.db_uri, "work_item_id": item.id}, who="anton-build", number=7)
    poll = dict(db_uri=priced_store.db_uri, owner_user_id=OWNER, project_id=item.project_id, work_item_id=item.id)

    apply_pr_observations(**poll, observations=[_pr(number=7, state="open")])
    assert read_session_record(db_uri=priced_store.db_uri, session_id="anton-build").outcome == "open"
    assert _mark_seqs(store=priced_store) == {"anton-build": 3}

    merged = _pr(number=7, state="merged", minute=4, ci="passing")
    apply_pr_observations(**poll, observations=[merged])

    assert read_session_record(db_uri=priced_store.db_uri, session_id="anton-build").outcome == "merged"
    mark = _mark(store=priced_store, session_id="anton-build")
    assert mark.mark_seq == 5 and mark.due_at is not None
    apply_pr_observations(**poll, observations=[merged])
    assert _mark(store=priced_store, session_id="anton-build").mark_seq == 5
    mindshub.answer("anton-build", body=_answer(session_id="anton-build", estimated_cost_usd=1.5))

    assert read_next_due(db_uri=priced_store.db_uri, now=mark.due_at) == NextRead(0.0)

    assert _mindshub_columns(store=priced_store, session_id="anton-build") == (1_500_000, 0, False)


def test_an_open_pr_closed_unmerged_marks_the_member_with_the_abandoned_outcome(priced_store,
                                                                                factory_work_item_project):
    """The work item's only PR closes without a merge: the outcome turns abandoned, which marks
    the engine member. The open PR before it marks nothing."""
    item = _item(store=priced_store, project=factory_work_item_project)
    turn = _launch(store=priced_store, item=item, session_id="engine", agent="start_work", harness="codex_engine",
                   first=True)
    _end(store=priced_store, turn=turn)
    poll = dict(db_uri=priced_store.db_uri, owner_user_id=OWNER, project_id=item.project_id, work_item_id=item.id)
    _link_prs(store=priced_store, item=item, numbers=[7], who="engine")
    # The turn end marked it once.
    assert _mark_seqs(store=priced_store) == {"engine": 1}

    apply_pr_observations(**poll, observations=[_pr(number=7, state="open")])
    assert read_session_record(db_uri=priced_store.db_uri, session_id="engine").outcome == "open"
    assert _mark_seqs(store=priced_store) == {"engine": 1}

    apply_pr_observations(**poll, observations=[_pr(number=7, state="closed", minute=4)])

    assert read_session_record(db_uri=priced_store.db_uri, session_id="engine").outcome == "abandoned"
    assert _mark_seqs(store=priced_store) == {"engine": 2}


def test_a_new_pr_after_a_merge_marks_again_when_it_closes_unmerged(priced_store, factory_work_item_project):
    """A merge marks the member, and so does the close it brings. A new PR on the same item turns
    the outcome open, which marks nothing. When the new PR closes without a merge, the earlier merge
    is the outcome again, and that change marks the member once more."""
    item = _item(store=priced_store, project=factory_work_item_project)
    turn = _launch(store=priced_store, item=item, session_id="engine", agent="start_work", harness="codex_engine",
                   first=True)
    _end(store=priced_store, turn=turn)
    poll = dict(db_uri=priced_store.db_uri, owner_user_id=OWNER, project_id=item.project_id, work_item_id=item.id)
    _link_prs(store=priced_store, item=item, numbers=[7], who="engine")
    merged = _pr(number=7, state="merged", minute=4)

    apply_pr_observations(**poll, observations=[merged])
    assert read_session_record(db_uri=priced_store.db_uri, session_id="engine").outcome == "merged"
    assert _mark_seqs(store=priced_store) == {"engine": 3}

    _link_prs(store=priced_store, item=item, numbers=[7, 8], who="engine")
    apply_pr_observations(**poll, observations=[merged, _pr(number=8, state="open", minute=5, opened=5)])
    assert read_session_record(db_uri=priced_store.db_uri, session_id="engine").outcome == "open"
    assert _mark_seqs(store=priced_store) == {"engine": 3}

    apply_pr_observations(**poll, observations=[merged, _pr(number=8, state="closed", minute=6, opened=5)])

    assert read_session_record(db_uri=priced_store.db_uri, session_id="engine").outcome == "merged"
    assert _mark_seqs(store=priced_store) == {"engine": 4}


@pytest.mark.parametrize("closed", sorted(CLOSED_WORK_ITEM_STATES))
def test_closing_a_work_item_marks_every_served_member(priced_store, factory_work_item_project, monkeypatch, closed):
    """A work item moving to done, dropped or combined marks each member MindsHub served,
    including an Anton member once an Anton source is registered, and no other member.
    A change that leaves the item open marks nothing."""
    _serve_with_session_id(monkeypatch, "anton")
    item = _item(store=priced_store, project=factory_work_item_project)
    for session_id, agent, harness, launch_mode, first in (
        ("start", "start_work", "codex_engine", None, True),
        ("build-mindshub", "build", "claude_code", "mindshub", False),
        ("build-own-login", "build", "claude_code", "own_login", False),
        ("review", "review", "anton", None, False),
    ):
        turn = _launch(store=priced_store, item=item, session_id=session_id, agent=agent, harness=harness,
                       launch_mode=launch_mode, first=first)
        _end(store=priced_store, turn=turn)
    # Each served member's turn end marked it once.
    ended = {"build-mindshub": 1, "review": 1, "start": 1}
    assert _mark_seqs(store=priced_store) == ended
    work_items._change(db_uri=priced_store.db_uri, owner_user_id=OWNER, work_item_id=item.id,
                       apply=lambda session, row: setattr(row, "title", "Investigate the report again"))
    assert _mark_seqs(store=priced_store) == ended

    work_items._change(db_uri=priced_store.db_uri, owner_user_id=OWNER, work_item_id=item.id, apply=_close(closed))

    assert get_work_item(db_uri=priced_store.db_uri, owner_user_id=OWNER, work_item_id=item.id).state == closed
    assert _mark_seqs(store=priced_store) == {"build-mindshub": 2, "review": 2, "start": 2}


@pytest.mark.parametrize("ask", ["step_done", "manual_gate"])
def test_a_handoff_ask_marks_its_subject_due(priced_store, factory_work_item_project, ask):
    """The agent's step_done hand-off and the window's manual gate each mark the subject,
    which the hand-off leaves idle and never ended."""
    item = _item(store=priced_store, project=factory_work_item_project)
    turn = _launch(store=priced_store, item=item, session_id="builder", agent="build", harness="codex_engine",
                   first=True)
    _end(store=priced_store, turn=turn)
    scope = _scope(store=priced_store, item=item, session_id="builder", harness="codex_engine", flow_agent="build")
    # The turn end marked it once.
    assert _mark_seqs(store=priced_store) == {"builder": 1}

    if ask == "step_done":
        step_done(session_id="builder", scope=scope, args=StepDoneInput(summary="The fix is ready", next="review"))
    else:
        open_manual_gate(db_uri=priced_store.db_uri, owner=OWNER, work_item_id=item.id, request=GateRequest())

    (gate,) = asks(scope)
    assert (gate.kind, gate.session_id, gate.handoff["kind"], gate.proposal["flow_agent"]) == (
        "next_agent", "builder", "next", "review",
    )
    assert _state(store=priced_store, turn=turn) == "idle"
    (mark,) = _marks(store=priced_store)
    assert (mark.session_id, mark.mark_seq, mark.attempts) == ("builder", 2, 0) and mark.due_at is not None


@pytest.mark.parametrize("handoff", ["window_gate_next", "window_gate_sign_off", "go_before_turn_end"])
def test_a_handoff_answered_before_the_last_reply_ends_is_read_after_that_turn_end(priced_store,
                                                                                    factory_work_item_project,
                                                                                    handoff):
    """The hand-off lands while the agent's turn is still open, so the read waits for the
    turn's end: ``step_done`` fills the window's open gate (the refresh branch of
    ``cowork.factory.handoffs._submit``, which opens no ask and marks nothing), or the
    user's Go answers the agent's own hand-off ask. The turn end then marks the agent
    once more, due ``READ_DELAY`` after it."""
    item = _item(store=priced_store, project=factory_work_item_project)
    turn = _launch(store=priced_store, item=item, session_id="engine", agent="build", harness="codex_engine", first=True)
    scope = _scope(store=priced_store, item=item, session_id="engine", harness="codex_engine", flow_agent="build")

    if handoff == "go_before_turn_end":
        step_done(session_id="engine", scope=scope, args=StepDoneInput(summary="The fix is ready", next="review"))
        (opened,) = asks(scope)
        record_go(db_uri=priced_store.db_uri, ask_id=opened.ask_id, start_line="Review the fix", go_by="click",
                  pick=GoPick(flow_agent="review", harness="codex_engine", mode="manual"))
        (answered,) = asks(scope)
        assert (answered.state, answered.decision) == ("answered", "start")
    else:
        sign_off = handoff == "window_gate_sign_off"
        open_manual_gate(db_uri=priced_store.db_uri, owner=OWNER, work_item_id=item.id,
                         request=GateRequest(kind="sign_off") if sign_off else GateRequest())
        args = (StepDoneInput(agent_step="sign_off", summary="Checks pass") if sign_off
                else StepDoneInput(summary="The fix is ready", next="review"))
        (gate,) = asks(scope)
        assert step_done(session_id="engine", scope=scope, args=args) == {"gate_ask_id": gate.ask_id}
        (filled,) = asks(scope)
        assert (filled.source, filled.summary, filled.state) == ("window", args.summary, "open")
    # The hand-off ask's opening marked the agent once, and nothing since.
    handed_off = _mark(store=priced_store, session_id="engine")
    assert handed_off.mark_seq == 1

    before = datetime.now(UTC)
    _end(store=priced_store, turn=turn)
    after = datetime.now(UTC)

    mark = _mark(store=priced_store, session_id="engine")
    assert (mark.mark_seq, mark.attempts) == (2, 0)
    assert before + READ_DELAY <= mark.due_at <= after + READ_DELAY


def test_the_start_sweep_marks_unread_activity_and_the_read_waits_for_a_key(priced_store, factory_work_item_project,
                                                                            mindshub, minds_key, monkeypatch):
    """An agent whose activity no read covered, as one the preceding sidecar recorded, is
    marked by the start sweep. Its read waits while no MindsHub key is set, then stores
    the total. A sweep marks it again only after new activity."""
    minds_key["value"] = ""
    turn = _engine_session(store=priced_store, project=factory_work_item_project)
    _drop_marks(store=priced_store)
    at = datetime.now(UTC)

    assert mark_unread_activity_due(db_uri=priced_store.db_uri, now=at) == 1

    swept = _mark(store=priced_store, session_id="engine")
    assert (swept.due_at, swept.mark_seq, swept.attempts) == (at + READ_DELAY, 1, 0)
    # A session already due keeps its mark.
    assert mark_unread_activity_due(db_uri=priced_store.db_uri, now=at + timedelta(seconds=5)) == 0
    assert _mark(store=priced_store, session_id="engine").mark_seq == 1
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.25))

    assert read_next_due(db_uri=priced_store.db_uri, now=at + READ_DELAY) == NextRead(IDLE_WAIT_S, wake_on_commit=False)
    assert mindshub.seen == []
    waiting = _mark(store=priced_store, session_id="engine")
    assert (waiting.due_at, waiting.attempts) == (at + READ_DELAY, 0)

    minds_key["value"] = KEY
    assert read_next_due(db_uri=priced_store.db_uri, now=at + READ_DELAY) == NextRead(0.0)
    assert _mindshub_columns(store=priced_store, session_id="engine") == (250_000, 0, False)
    activity = _activity(store=priced_store, session_id="engine")
    read = _mark(store=priced_store, session_id="engine")
    assert (read.due_at, read.read_activity_at) == (None, activity)
    assert mark_unread_activity_due(db_uri=priced_store.db_uri, now=at + timedelta(minutes=5)) == 0

    # Another turn whose turn end no trigger marked, as on a sidecar that predates
    # the triggers, is activity the stored read didn't cover.
    with monkeypatch.context() as untriggered:
        untriggered.setattr(mindshub_reads, "mark_read_due", lambda **kwargs: False)
        _resume(store=priced_store, turn=turn, turn_index=1, seconds=100)
        append_event(db_uri=priced_store.db_uri, event=ev.TurnEnded(
            **turn, at=_at(120), data=ev.TurnEndedData(turn_index=1, reason="stop"),
        ))
    assert _activity(store=priced_store, session_id="engine") != activity
    assert _mark(store=priced_store, session_id="engine").mark_seq == 1
    assert mark_unread_activity_due(db_uri=priced_store.db_uri, now=at + timedelta(minutes=6)) == 1
    assert _mark(store=priced_store, session_id="engine").mark_seq == 2


# Agents MindsHub didn't serve

#: Each agent the shipped sources leave out: its harness and its launch mode.
UNSERVED = {
    "codex_tab": ("codex_tab", None),
    "claude_own_login": ("claude_code", "own_login"),
    "anton": ("anton", None),
}
#: Every trigger, in the order the table fires them. A process exit, with a zero or a
#: nonzero code, reaches only a hosted tab. A failure or an interruption that cuts an
#: open turn, and an end after a hand-off while a turn is open, are Anton's own reports
#: from its chat's stream.
TRIGGERS = ("turn_end", "stop", "end", "process_exit", "process_failed", "handoff", "pr_merge", "work_item_close",
            "start_sweep", "failed_mid_turn", "interrupted_mid_turn", "ended_after_handoff")
ANTON_TRIGGERS = {"failed_mid_turn", "interrupted_mid_turn", "ended_after_handoff"}
#: The harnesses Factory keeps no agent state for (``session_state.AgentHarness``), so
#: Stop and End agent refuse them, and only their own events report a stop or an end.
UNPROJECTED: set[str] = set()


def _triggers(kind: str) -> tuple[str, ...]:
    return tuple(trigger for trigger in TRIGGERS
                 if not (trigger in {"process_exit", "process_failed"} and kind == "anton")
                 and (trigger not in ANTON_TRIGGERS or kind == "anton"))


def _fire(*, store, project: str, kind: str, trigger: str, number: int, anton_uses_mindshub: bool = False
          ) -> tuple[str, set[str]]:
    """Launch an agent of ``kind`` on a new work item and fire ``trigger`` at it the way its producer does.

    Answers the agent's session id and the sessions the trigger marked. The
    agent's setup (an idle turn, a spawned process) runs before the marks are
    counted, so a turn end in the setup can't pass for the trigger's mark. Each
    trigger asserts that it reached the agent, so a trigger that fires nothing
    can't pass for one that marks nothing.
    """
    harness, launch_mode = UNSERVED[kind]
    # A hosted tab's session id is the harness's own UUID.
    session_id = str(uuid4())
    item = _item(store=store, project=project)
    role = "build" if trigger == "ended_after_handoff" else "start_work"
    turn = _launch(store=store, item=item, session_id=session_id, agent=role, harness=harness,
                   launch_mode=launch_mode, first=True)
    if anton_uses_mindshub:
        with write_transaction(db_uri=store.db_uri) as session:
            mark_anton_mindshub_source(session=session, session_id=session_id)
            if trigger == "start_sweep":
                # Simulate the prior worker exhausting its reads without covering the activity.
                session.get(FactoryMindshubRead, session_id).due_at = None
    if trigger in {"handoff", "work_item_close"} or (trigger == "stop" and harness not in UNPROJECTED):
        _end(store=store, turn=turn)
    elif trigger in {"process_exit", "process_failed"}:
        _spawn(store=store, session_id=session_id)
    elif trigger == "ended_after_handoff":
        scope = _scope(store=store, item=item, session_id=session_id, harness=harness, flow_agent=role)
        step_done(session_id=session_id, scope=scope, args=StepDoneInput(summary="The fix is ready", next="review"))
        assert [ask.kind for ask in asks(scope)] == ["next_agent"]
    before = _mark_seqs(store=store)
    if trigger == "turn_end":
        _end(store=store, turn=turn)
        assert read_session_record(db_uri=store.db_uri, session_id=session_id).last_activity_at == _at(20)
    elif trigger == "stop":
        if harness in UNPROJECTED:
            with pytest.raises(NoSuchAgent):
                request_stops(db_uri=store.db_uri, owner=OWNER, request=StopRequest(session_id=session_id))
            append_event(db_uri=store.db_uri, event=ev.TurnEnded(
                **turn, at=_at(20), data=ev.TurnEndedData(turn_index=0, reason="interrupt"),
            ))
            assert read_session_record(db_uri=store.db_uri, session_id=session_id).interventions == {"interrupt": 1}
        else:
            request_stops(db_uri=store.db_uri, owner=OWNER, request=StopRequest(session_id=session_id))
            assert _state(store=store, turn=turn) == "stopped"
    elif trigger == "end":
        if harness in UNPROJECTED:
            with pytest.raises(SessionNotFound):
                session_end.end_session(db_uri=store.db_uri, session_id=session_id)
            append_event(db_uri=store.db_uri, event=ev.SessionEnded(**turn, data=ev.ReasonData(reason="other")))
            assert read_session_record(db_uri=store.db_uri, session_id=session_id).ended_at is not None
        else:
            session_end.end_session(db_uri=store.db_uri, session_id=session_id)
            assert _state(store=store, turn=turn) == "done"
    elif trigger in {"process_exit", "process_failed"}:
        failed = trigger == "process_failed"
        _exit(store=store, session_id=session_id, exit_code=1 if failed else 0)
        assert read_session_record(db_uri=store.db_uri, session_id=session_id).ended_at is not None
        failures = [row for row in events_after(db_uri=store.db_uri, after=0)
                    if row.session_id == session_id and row.kind == "failed"]
        assert [row.data["exit_code"] for row in failures] == ([1] if failed else [])
        assert _state(store=store, turn=turn) == (
            None if harness in UNPROJECTED else "failed" if failed else "done"
        )
    elif trigger == "handoff":
        opened = open_manual_gate(db_uri=store.db_uri, owner=OWNER, work_item_id=item.id, request=GateRequest(kind="sign_off"))
        assert opened.session_id == session_id
    elif trigger == "pr_merge":
        _explicit(scope={"db_uri": store.db_uri, "work_item_id": item.id}, who=session_id, number=number)
        apply_pr_observations(db_uri=store.db_uri, owner_user_id=OWNER, project_id=item.project_id,
                              work_item_id=item.id, observations=[_pr(number=number, state="merged", minute=4)])
        assert read_session_record(db_uri=store.db_uri, session_id=session_id).outcome == "merged"
    elif trigger == "work_item_close":
        work_items._change(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=item.id, apply=_close("done"))
        assert get_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=item.id).state == "done"
    elif trigger == "start_sweep":
        mark_unread_activity_due(db_uri=store.db_uri)
    elif trigger == "failed_mid_turn":
        append_event(db_uri=store.db_uri, event=ev.Failed(**turn, at=_at(20), data=ev.FailedData(reason="crashed")))
        assert [row.kind for row in events_after(db_uri=store.db_uri, after=0)
                if row.session_id == session_id and row.kind == "turn.ended"] == []
    elif trigger == "interrupted_mid_turn":
        append_event(db_uri=store.db_uri, event=ev.Interrupted(**turn, at=_at(20), data=ev.InterruptedData()))
        assert [row.kind for row in events_after(db_uri=store.db_uri, after=0)
                if row.session_id == session_id and row.kind == "turn.ended"] == []
    else:
        assert trigger == "ended_after_handoff"
        append_event(db_uri=store.db_uri, event=ev.SessionEnded(**turn, at=_at(20), data=ev.ReasonData(reason="other")))
        assert read_session_record(db_uri=store.db_uri, session_id=session_id).ended_at is not None
        # The open hand-off ask means the end opens no ask of its own, so only the event marks.
        assert [ask.kind for ask in asks(scope)] == ["next_agent"]
    after = _mark_seqs(store=store)
    return session_id, {marked for marked, seq in after.items() if seq > before.get(marked, 0)}


def test_agents_mindshub_didnt_serve_are_never_marked_or_read(priced_store, factory_work_item_project, mindshub,
                                                              minds_key, monkeypatch):
    """With the shipped sources, a Codex your-sign-in tab, a Claude own-login tab and an
    Anton agent are marked by no trigger, never read, and keep no MindsHub total."""
    monkeypatch.setattr(session_end, "get_coding_service", lambda: end_tests.FakeCoding())
    fired: dict[tuple[str, str], str] = {}
    for kind in UNSERVED:
        for trigger in _triggers(kind):
            session_id, marked = _fire(store=priced_store, project=factory_work_item_project, kind=kind,
                                       trigger=trigger, number=len(fired) + 1)
            assert marked == set(), (kind, trigger)
            fired[kind, trigger] = session_id

    assert _marks(store=priced_store) == []
    assert mark_unread_activity_due(db_uri=priced_store.db_uri) == 0
    assert read_next_due(db_uri=priced_store.db_uri, now=datetime.now(UTC) + timedelta(days=1)) == NextRead(IDLE_WAIT_S)
    assert mindshub.seen == []
    for session_id in fired.values():
        assert _mindshub_columns(store=priced_store, session_id=session_id) == (None, None, False), session_id


def test_the_unserved_agents_triggers_would_mark_them_if_a_source_served_them(priced_store, factory_work_item_project,
                                                                              monkeypatch):
    """The other side of the table above: with a source that serves each of those
    harnesses, every trigger marks the agent, so only the shipped sources keep them
    unmarked. A Codex tab's own report of a stopped turn moves no state, and its turn
    end marks it. Anton's failure, interruption and end each mark the agent through
    their event kind, including an end after a hand-off, where no ask opens to mark it."""
    for harness, _ in UNSERVED.values():
        _serve_with_session_id(monkeypatch, harness)
    number = 0
    for kind in UNSERVED:
        for trigger in _triggers(kind):
            number += 1
            session_id, marked = _fire(store=priced_store, project=factory_work_item_project, kind=kind,
                                       trigger=trigger, number=number)
            assert session_id in marked, (kind, trigger)


def test_every_anton_trigger_reaches_the_shipped_mindshub_source(priced_store, factory_work_item_project):
    for number, trigger in enumerate(_triggers("anton"), start=1):
        session_id, marked = _fire(store=priced_store, project=factory_work_item_project, kind="anton",
                                   trigger=trigger, number=number, anton_uses_mindshub=True)
        assert session_id in marked, trigger


@pytest.mark.parametrize(("local_count", "remote_count", "coverage"), [
    (20, 20, "paid_tokens_match"), (19, 20, "count_difference"), (20, 19, "count_difference"),
    (20, 20, "covered"), (20, 20, "possibly_partially_covered"), (20, 20, "local_usage_unknown"),
    (20, 20, "estimate_unavailable"), (20, 20, "all_included"),
])
def test_anton_compares_chat_tagged_gateway_calls_on_a_complete_read(
    priced_store, factory_work_item_project, mindshub, minds_key, caplog, monkeypatch, local_count, remote_count, coverage,
):
    monkeypatch.setenv("LOG_FORMAT", "json")
    store = priced_store
    sid = "anton-chat"
    item = _item(store=store, project=factory_work_item_project)
    turn = _launch(store=store, item=item, session_id=sid, agent="build", harness="anton", first=True)
    with write_transaction(db_uri=store.db_uri) as session:
        mark_anton_mindshub_source(session=session, session_id=sid)
    lanes = Tokens(input_uncached=100, output=20, reasoning_output=5, cache_read=4, cache_write_5m=2, cache_write_1h=1)
    # Factory records all three. None belongs in the count of MindsHub calls made with this chat's header.
    for i, (model, route, header, provider) in enumerate([
        ("gpt-6.1-sol", "provider_key", None, "openai"), ("gpt-6.1-sol", "mindshub", None, None),
        ("jev", "mindshub", sid, None),
    ]):
        _submit(store=store, turn=turn, request_id=f"excluded-{i}", seconds=i, model=model, tokens=lanes,
                route=route, gateway_session_id=header, provider=provider)
    for i in range(local_count):
        known = coverage != "local_usage_unknown" or i != 0
        _submit(store=store, turn=turn, request_id=f"provider-reply-{i}", seconds=3 + i / 10, model="gpt-6.1-sol",
                tokens=lanes if known else Tokens(), usage_known=known, route="mindshub", gateway_session_id=sid)
    _end(store=store, turn=turn)
    # The latest local request still awaits the writer. Read the durable queue and the settled rows together.
    rows = [{"id": f"gateway-trace-{i}", "model": "gpt-6.1-sol", "input_tokens": 100, "output_tokens": 20,
             "cached_input_tokens": 4, "cache_write_tokens": 3, "estimated_cost_usd": 0.0001} for i in range(remote_count)]
    for row in (rows if coverage == "all_included" else rows[:1] if coverage == "covered" else []):
        row.update(input_tokens=0, output_tokens=0, cached_input_tokens=0, cache_write_tokens=0,
                   included=True, estimated_cost_usd=None)
    if coverage == "possibly_partially_covered":
        rows[0]["input_tokens"] = 55
    if coverage == "estimate_unavailable":
        rows[0]["estimated_cost_usd"] = None
    remote_usd = None if coverage == "all_included" else sum(row["estimated_cost_usd"] or 0.0 for row in rows)
    body = _answer(session_id=sid, estimated_cost_usd=remote_usd, requests=rows,
                   unpriced_requests=int(coverage == "estimate_unavailable"))
    body["included_requests"] = sum(bool(row.get("included")) for row in rows)
    mindshub.answer(sid, body=body)
    with caplog.at_level(logging.INFO, logger=mindshub_reads.__name__):
        read_next_due(db_uri=store.db_uri, now=_mark(store=store, session_id=sid).due_at)
    (line,) = [r for r in caplog.records if getattr(r, "event", None) == "factory_anton_usage_comparison"]
    report = json.loads(make_formatter().format(line))
    expected = "covered" if coverage == "all_included" else coverage
    assert (report["event"], report["session_id"], report["outcome"]) == ("factory_anton_usage_comparison", sid, expected)
    assert (report["local_requests"], report["gateway_requests"]) == (local_count, remote_count)
    assert (report["included_requests"], report["unpriced_requests"], report["unknown_local"]) == (
        body["included_requests"], body["unpriced_requests"], int(coverage == "local_usage_unknown"))
    assert report["log_level"] == ("WARNING" if local_count != remote_count else "INFO")
    if coverage == "paid_tokens_match":
        assert report["local_tokens"] == report["gateway_paid_tokens"] == [2_000, 400, 80, 60]
    assert mindshub.paths() == [b"/v1/usage/sessions/anton-chat"]
    assert mindshub.seen[0].headers["authorization"] == f"Bearer {KEY}"
    assert _mindshub_columns(store=store, session_id=sid) == (
        round(remote_usd * 1_000_000) if remote_usd is not None else None, int(coverage == "estimate_unavailable"), False,
    )
    with read_transaction(db_uri=store.db_uri) as session:
        assert get_run_rollup(session=session, session_id=sid).mindshub_included_requests == body["included_requests"]

    if local_count > remote_count:
        retry = _mark(store=store, session_id=sid)
        assert retry.due_at is not None and retry.attempts == 1
        body["requests"].append(dict(rows[-1], id="formerly-delayed"))
        body["estimated_cost_usd"] += rows[-1]["estimated_cost_usd"]
        mindshub.answer(sid, body=body)
        read_next_due(db_uri=store.db_uri, now=retry.due_at)
        assert _mark(store=store, session_id=sid).due_at is None
        assert _mindshub_columns(store=store, session_id=sid)[0] == round(body["estimated_cost_usd"] * 1_000_000)


@pytest.mark.sqlite_only
def test_preexisting_anton_turns_have_partial_local_history_and_keep_the_lifetime_paid_total(
    priced_store, factory_work_item_project, mindshub, minds_key, caplog,
):
    from tests.factory.test_measurement_recovery import previous_measurement_schema

    store, sid = priced_store, "anton-history"
    item = _item(store=store, project=factory_work_item_project)
    turn = _launch(store=store, item=item, session_id=sid, agent="build", harness="anton", first=True)
    _end(store=store, turn=turn)
    with previous_measurement_schema(store, revision="cf4a2937b851"):
        pass
    with write_transaction(db_uri=store.db_uri) as session:
        assert session.get(FactorySessionRecordRow, sid).anton_partial_history
        mark_anton_mindshub_source(session=session, session_id=sid)
    _submit(store=store, turn=turn, request_id="after-upgrade", seconds=10, model="gpt-6.1-sol",
            tokens=Tokens(output=1), route="mindshub", gateway_session_id=sid)
    rows = [{"id": str(i), "model": "gpt-6.1-sol", "estimated_cost_usd": 0.1} for i in range(6)]
    mindshub.answer(sid, body=_answer(session_id=sid, estimated_cost_usd=0.6, requests=rows))
    with caplog.at_level(logging.INFO, logger=mindshub_reads.__name__):
        read_next_due(db_uri=store.db_uri, now=_mark(store=store, session_id=sid).due_at)
    (event,) = [r for r in caplog.records if getattr(r, "event", None) == "factory_anton_usage_comparison"]
    assert (event.outcome, event.local_requests, event.gateway_requests) == ("partial_local_history", 1, 6)
    assert _mark(store=store, session_id=sid).due_at is None
    assert _mindshub_columns(store=store, session_id=sid) == (600_000, 0, False)


def test_comparison_preserves_integer_precision_above_the_sqlite_sum_limit(priced_store, factory_work_item_project):
    store, sid = priced_store, "large-counts"
    item = _item(store=store, project=factory_work_item_project)
    turn = _launch(store=store, item=item, session_id=sid, agent="build", harness="anton", first=True)
    for i in range(2):
        _submit(store=store, turn=turn, request_id=f"call-{i}", seconds=i, model="gpt-6.1-sol",
                tokens=Tokens(output=1), route="mindshub", gateway_session_id=sid)
    # A settled and a pending receipt each have valid counts. Their sum exceeds a signed SQLite integer.
    from sqlalchemy import text

    # SQLite's json_set and PostgreSQL's jsonb_set write the same count into the stored JSON.
    if store.database is None:
        settled = "jsonb_set(tokens, '{output}', to_jsonb(CAST(:n AS bigint)))"
        pending = "jsonb_set(payload, '{tokens,output}', to_jsonb(CAST(:n AS bigint)))"
    else:
        settled = "json_set(tokens, '$.output', :n)"
        pending = "json_set(payload, '$.tokens.output', :n)"
    with write_transaction(db_uri=store.db_uri) as session:
        session.execute(text(f"UPDATE factory_request_records SET tokens = {settled} "
                             "WHERE session_id = :sid"), {"n": 2**63 - 1, "sid": sid})
        session.execute(text(f"UPDATE factory_pending_requests SET payload = {pending} "
                             "WHERE session_id = :sid"), {"n": 2**63 - 1, "sid": sid})
    with read_transaction(db_uri=store.db_uri) as session:
        assert anton_local_counts(session=session, session_id=sid).output_tokens == 2 * (2**63 - 1)


def test_anton_unavailable_and_truncated_reads_preserve_the_settled_baseline(
    priced_store, factory_work_item_project, mindshub, minds_key, caplog, monkeypatch,
):
    monkeypatch.setenv("LOG_FORMAT", "json")
    store, sid = priced_store, "anton-retry"
    item = _item(store=store, project=factory_work_item_project)
    turn = _launch(store=store, item=item, session_id=sid, agent="build", harness="anton", first=True)
    with write_transaction(db_uri=store.db_uri) as session:
        mark_anton_mindshub_source(session=session, session_id=sid)
    mindshub.answer(sid, body=_answer(session_id=sid, estimated_cost_usd=1.0))
    with caplog.at_level(logging.INFO, logger=mindshub_reads.__name__):
        read_next_due(db_uri=store.db_uri, now=_mark(store=store, session_id=sid).due_at)
    (line,) = [r for r in caplog.records if getattr(r, "event", None) == "factory_anton_usage_comparison"]
    report = json.loads(make_formatter().format(line))
    assert (report["session_id"], report["outcome"]) == (sid, "turn_in_progress")
    assert "gateway_requests" not in report
    _end(store=store, turn=turn)
    mindshub.answer(sid, body=_answer(session_id=sid, estimated_cost_usd=1.0))
    now = _mark(store=store, session_id=sid).due_at
    read_next_due(db_uri=store.db_uri, now=now)
    for status, expected in [(503, "unavailable"), (404, "unavailable"), (200, "truncated")]:
        caplog.clear()
        _mark_due(store=store, session_id=sid, now=now)
        now += READ_DELAY
        mindshub.answer(sid, status=status, body=_answer(session_id=sid, estimated_cost_usd=0.1, truncated=True))
        with caplog.at_level(logging.INFO, logger=mindshub_reads.__name__):
            read_next_due(db_uri=store.db_uri, now=now)
        (line,) = [r for r in caplog.records if getattr(r, "event", None) == "factory_anton_usage_comparison"]
        report = json.loads(make_formatter().format(line))
        assert (report["session_id"], report["outcome"]) == (sid, expected)
        assert "gateway_requests" not in report
        assert _mindshub_columns(store=store, session_id=sid) == (1_000_000, 0, False)
        if status == 503:
            assert _mark(store=store, session_id=sid).due_at == now + RETRY_DELAY


def test_reseeded_anton_chat_reads_only_gateway_rows_from_retained_dispatches(
    priced_store, factory_work_item_project, mindshub, minds_key,
):
    store, sid = priced_store, "anton-reseed"
    item = _item(store=store, project=factory_work_item_project)
    _launch(store=store, item=item, session_id=sid, agent="build", harness="anton", first=True)
    with write_transaction(db_uri=store.db_uri) as session:
        mark_anton_mindshub_source(session=session, session_id=sid)
    records_delete.delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    with write_transaction(db_uri=store.db_uri) as session:
        record = session.get(FactorySessionRecordRow, sid)
        cutoff = record.anton_usage_after
        assert cutoff is not None and not record.anton_mindshub_used
        fresh_trace = uuid4().hex
        mark_anton_mindshub_source(session=session, session_id=sid, trace_id=fresh_trace)
    # The deleted streaming call's row is created AFTER deletion, and the gateway clock may differ from ours.
    old = {"id": uuid4().hex, "timestamp": (cutoff + timedelta(seconds=1)).isoformat(), "estimated_cost_usd": 4.5}
    new = {"id": fresh_trace, "estimated_cost_usd": 0.5}
    mindshub.answer(sid, body=_answer(session_id=sid, estimated_cost_usd=5, requests=[old, new]))
    now = _mark(store=store, session_id=sid).due_at
    read_next_due(db_uri=store.db_uri, now=now)
    assert _mindshub_columns(store=store, session_id=sid) == (500_000, 0, False)

    for rows in ([old], [old, new, new]):
        _mark_due(store=store, session_id=sid, now=now)
        now += READ_DELAY
        mindshub.answer(sid, body=_answer(session_id=sid, estimated_cost_usd=5, requests=rows))
        read_next_due(db_uri=store.db_uri, now=now)
        assert _mindshub_columns(store=store, session_id=sid) == (500_000, 0, False)
        assert _mark(store=store, session_id=sid).attempts == 1

    # Existing upstream tracing can make a later dispatch impossible to identify on this gateway.
    with write_transaction(db_uri=store.db_uri) as session:
        mark_anton_mindshub_source(session=session, session_id=sid)
    assert _mindshub_columns(store=store, session_id=sid) == (None, None, False)
    read_next_due(db_uri=store.db_uri, now=_mark(store=store, session_id=sid).due_at)
    assert _mindshub_columns(store=store, session_id=sid) == (None, None, False)

    # A fresh dispatch and its paid read are records even if its usage callback never arrives.
    # The second delete must advance the cutoff and empty that aggregate too.
    records_delete.delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    with read_transaction(db_uri=store.db_uri) as session:
        record = session.get(FactorySessionRecordRow, sid)
        assert record.anton_usage_after > cutoff and not record.anton_mindshub_used
        last_cutoff = record.anton_usage_after
    assert _mindshub_columns(store=store, session_id=sid) == (None, None, False)
    records_delete.delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    with read_transaction(db_uri=store.db_uri) as session:
        assert session.get(FactorySessionRecordRow, sid).anton_usage_after == last_cutoff


# One read per burst of triggers, and a mark during a read


def test_several_triggers_before_the_due_time_make_one_read(priced_store, factory_work_item_project, mindshub,
                                                            minds_key, monkeypatch):
    """A stop, a hand-off, End agent and the work item's close, all before the due
    time, push the one mark back, and the read asks MindsHub for each id once."""
    monkeypatch.setattr(session_end, "get_coding_service", lambda: end_tests.FakeCoding())
    item = _item(store=priced_store, project=factory_work_item_project)
    turn = _launch(store=priced_store, item=item, session_id="engine", agent="start_work", harness="codex_engine",
                   first=True)
    _submit(store=priced_store, turn=turn, request_id="main-1", seconds=0, model="gpt-6.1-sol",
            tokens=Tokens(input_uncached=10, output=1), route="mindshub")
    _submit(store=priced_store, turn=turn, request_id="child-1", seconds=4, model="gpt-6.1-sol",
            tokens=Tokens(input_uncached=10, output=1), route="mindshub",
            maker="subagent", agent_id="thread-sub", agent_type="worker")

    _engine_stop(store=priced_store, turn=turn)
    open_manual_gate(db_uri=priced_store.db_uri, owner=OWNER, work_item_id=item.id, request=GateRequest(kind="sign_off"))
    session_end.end_session(db_uri=priced_store.db_uri, session_id="engine")
    work_items._change(db_uri=priced_store.db_uri, owner_user_id=OWNER, work_item_id=item.id, apply=_close("done"))

    (mark,) = _marks(store=priced_store)
    # Five marks: End's write marks twice, for its session.ended and for the recovery hand-off ask it opens.
    assert (mark.session_id, mark.mark_seq) == ("engine", 5)
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.25))
    mindshub.answer("thread-sub", body=_answer(session_id="thread-sub", estimated_cost_usd=0.5))
    assert read_next_due(db_uri=priced_store.db_uri, now=mark.due_at) == NextRead(0.0)
    assert read_next_due(db_uri=priced_store.db_uri, now=mark.due_at + timedelta(hours=1)) == NextRead(IDLE_WAIT_S)

    assert mindshub.paths() == [b"/v1/usage/sessions/h-engine", b"/v1/usage/sessions/thread-sub"]
    assert _mindshub_columns(store=priced_store, session_id="engine") == (750_000, 0, False)


def test_a_mark_that_lands_during_a_read_leaves_the_session_due(priced_store, factory_work_item_project, mindshub,
                                                                minds_key, monkeypatch):
    """The read stores nothing, since its mark is no longer the live one, and the newer mark keeps the session
    due for its own read, which stores the newer total."""
    _engine_session(store=priced_store, project=factory_work_item_project)
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.25))
    at = datetime.now(UTC)
    _mark_due(store=priced_store, session_id="engine", now=at)
    during = at + READ_DELAY + timedelta(seconds=1)
    real_read = mindshub_reads.read_mindshub_total

    def read_then_mark(**kwargs):
        total = real_read(**kwargs)
        # The agent stops again while the read is on the wire.
        _mark_due(store=priced_store, session_id="engine", now=during)
        return total

    monkeypatch.setattr(mindshub_reads, "read_mindshub_total", read_then_mark)
    assert read_next_due(db_uri=priced_store.db_uri, now=at + READ_DELAY) == NextRead(0.0)

    assert _mindshub_columns(store=priced_store, session_id="engine") == (None, None, False)
    overtaken = _mark(store=priced_store, session_id="engine")
    # Three marks: the turn end in ``_engine_session``, the test's mark, and the one during the read.
    assert (overtaken.due_at, overtaken.mark_seq, overtaken.attempts, overtaken.read_activity_at) == (
        during + READ_DELAY, 3, 0, None,
    )

    monkeypatch.setattr(mindshub_reads, "read_mindshub_total", real_read)
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.3))
    assert read_next_due(db_uri=priced_store.db_uri, now=during + READ_DELAY) == NextRead(0.0)
    assert _mindshub_columns(store=priced_store, session_id="engine") == (300_000, 0, False)
    assert _mark(store=priced_store, session_id="engine").due_at is None


def test_a_session_record_deleted_during_the_read_stores_nothing(priced_store, factory_work_item_project, mindshub,
                                                                 minds_key, monkeypatch):
    """The record goes, and its mark with it, while the read is on the wire: the write finds
    no mark, stores nothing, and the worker moves on at once."""
    _engine_session(store=priced_store, project=factory_work_item_project)
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.25))
    due = _mark(store=priced_store, session_id="engine").due_at
    real_read = mindshub_reads.read_mindshub_total
    stored: list[str] = []

    def read_then_delete(**kwargs):
        total = real_read(**kwargs)
        with write_transaction(db_uri=priced_store.db_uri) as session:
            session.delete(session.get(FactorySessionRecordRow, "engine"))
        return total

    def store_spy(**kwargs):
        stored.append(kwargs["session_id"])
        return store_mindshub_total(**kwargs)

    monkeypatch.setattr(mindshub_reads, "read_mindshub_total", read_then_delete)
    monkeypatch.setattr(mindshub_reads, "store_mindshub_total", store_spy)

    assert read_next_due(db_uri=priced_store.db_uri, now=due) == NextRead(0.0)

    assert mindshub.paths() == [b"/v1/usage/sessions/h-engine", b"/v1/usage/sessions/thread-sub"]
    assert stored == []
    assert _marks(store=priced_store) == []
    assert priced_store.rows(
        sql="SELECT usd_mindshub_total FROM factory_run_rollups WHERE session_id=? AND usd_mindshub_total IS NOT NULL",
        parameters=("engine",),
    ) == []
    assert read_next_due(db_uri=priced_store.db_uri, now=due) == NextRead(IDLE_WAIT_S)


def _mark_fields(*, store) -> list[tuple]:
    """Each mark's session, number, due time, tries and covered activity."""
    return [(mark.session_id, mark.mark_seq, mark.due_at, mark.attempts, mark.read_activity_at)
            for mark in _marks(store=store)]


def test_a_running_engine_agents_reads_go_on_after_delete_all(priced_store, factory_work_item_project, mindshub,
                                                              minds_key, tmp_path, monkeypatch):
    """Delete all takes a running engine agent's due read with its session record, so no read runs for the
    deleted requests, and numbers the seeded record's mark past the deleted one with no read due. A second
    Delete all finds that mark beside the seed and leaves it as it is. The record is marked at the agent's next
    turn end, and that read stores the agent's new total on the seeded run rollup."""
    monkeypatch.setattr(records_delete, "desktop_coding_root", lambda: tmp_path / "coding")
    monkeypatch.setattr(records_delete, "running_coding_service", lambda: None)
    turn = _engine_session(store=priced_store, project=factory_work_item_project)
    due = _mark(store=priced_store, session_id="engine").due_at
    assert due is not None

    records_delete.delete_all_records(db_uri=priced_store.db_uri, user_id=OWNER)

    assert _mark_fields(store=priced_store) == [("engine", 2, None, 0, None)]
    assert read_session_record(db_uri=priced_store.db_uri, session_id="engine") is not None
    assert read_next_due(db_uri=priced_store.db_uri, now=due) == NextRead(IDLE_WAIT_S)

    records_delete.delete_all_records(db_uri=priced_store.db_uri, user_id=OWNER)

    assert _mark_fields(store=priced_store) == [("engine", 2, None, 0, None)]
    _resume(store=priced_store, turn=turn, turn_index=1, seconds=60)
    _submit_in_turn(store=priced_store, turn=turn, turn_index=1, request_id="main-after", seconds=61)
    append_event(db_uri=priced_store.db_uri, event=ev.TurnEnded(
        **turn, at=_at(80), data=ev.TurnEndedData(turn_index=1, reason="stop"),
    ))
    mark = _mark(store=priced_store, session_id="engine")
    assert mark is not None and mark.due_at is not None
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.5))

    assert read_next_due(db_uri=priced_store.db_uri, now=mark.due_at) == NextRead(0.0)

    assert mindshub.paths() == [b"/v1/usage/sessions/h-engine"]
    assert _mindshub_columns(store=priced_store, session_id="engine") == (500_000, 0, False)
    assert _mark(store=priced_store, session_id="engine").due_at is None


def test_a_read_on_the_wire_across_delete_all_stores_nothing_on_the_seeded_rollup(
    priced_store, factory_work_item_project, mindshub, minds_key, tmp_path, monkeypatch,
):
    """The running engine agent's read is on the wire when Delete all seeds its empty record and run rollup,
    and the agent's next turn ends before the read's write. The read summed the deleted requests, so it
    stores nothing on the seeded rollup and leaves the turn end's mark due. That mark's own read stores the
    agent's new total."""
    monkeypatch.setattr(records_delete, "desktop_coding_root", lambda: tmp_path / "coding")
    monkeypatch.setattr(records_delete, "running_coding_service", lambda: None)
    turn = _engine_session(store=priced_store, project=factory_work_item_project)
    due = _mark(store=priced_store, session_id="engine")
    assert (due.mark_seq, due.due_at is not None) == (1, True)
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.25))
    real_read = mindshub_reads.read_mindshub_total

    def read_across_delete_all(**kwargs):
        total = real_read(**kwargs)
        records_delete.delete_all_records(db_uri=priced_store.db_uri, user_id=OWNER)
        _resume(store=priced_store, turn=turn, turn_index=1, seconds=60)
        _submit_in_turn(store=priced_store, turn=turn, turn_index=1, request_id="main-after", seconds=61)
        append_event(db_uri=priced_store.db_uri, event=ev.TurnEnded(
            **turn, at=_at(80), data=ev.TurnEndedData(turn_index=1, reason="stop"),
        ))
        return total

    monkeypatch.setattr(mindshub_reads, "read_mindshub_total", read_across_delete_all)
    assert read_next_due(db_uri=priced_store.db_uri, now=due.due_at) == NextRead(0.0)

    assert _mindshub_columns(store=priced_store, session_id="engine") == (None, None, False)
    # The delete numbered the seeded record's mark 2, and the turn end marked it 3.
    after = _mark(store=priced_store, session_id="engine")
    assert (after.mark_seq, after.attempts, after.read_activity_at) == (3, 0, None) and after.due_at is not None

    monkeypatch.setattr(mindshub_reads, "read_mindshub_total", real_read)
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.5))
    assert read_next_due(db_uri=priced_store.db_uri, now=after.due_at) == NextRead(0.0)
    assert _mindshub_columns(store=priced_store, session_id="engine") == (500_000, 0, False)
    assert _mark(store=priced_store, session_id="engine").due_at is None


# Failed and unpriced reads


def test_a_failed_read_keeps_the_total_and_backs_off_until_its_attempts_run_out(
    priced_store, factory_work_item_project, mindshub, minds_key, caplog,
):
    """An HTTP 500 keeps the earlier total and retries after ``RETRY_DELAY``, doubling each
    time. After ``MAX_ATTEMPTS`` failures nothing is due until the next mark, and the next
    start's sweep marks the activity no read covered."""
    turn = _engine_session(store=priced_store, project=factory_work_item_project)
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.25))
    mindshub.answer("thread-sub", body=_answer(session_id="thread-sub", estimated_cost_usd=0.000125,
                                               unpriced_requests=1))
    at = datetime.now(UTC)
    _mark_due(store=priced_store, session_id="engine", now=at)
    read_next_due(db_uri=priced_store.db_uri, now=at + READ_DELAY)
    assert _mindshub_columns(store=priced_store, session_id="engine") == (250_125, 1, False)

    _resume(store=priced_store, turn=turn, turn_index=1, seconds=60)
    _engine_stop(store=priced_store, turn=turn, turn_index=1, seconds=80)
    mindshub.answer("thread-sub", status=500, body=b'{"detail": "internal"}')
    now = _mark(store=priced_store, session_id="engine").due_at
    waits: list[timedelta | None] = []
    with caplog.at_level(logging.WARNING, logger=mindshub_reads.__name__):
        for attempt in range(1, MAX_ATTEMPTS + 1):
            assert read_next_due(db_uri=priced_store.db_uri, now=now) == NextRead(0.0)
            mark = _mark(store=priced_store, session_id="engine")
            assert mark.attempts == attempt
            assert _mindshub_columns(store=priced_store, session_id="engine") == (250_125, 1, False)
            waits.append(None if mark.due_at is None else mark.due_at - now)
            now = mark.due_at or now

    assert waits == [RETRY_DELAY, RETRY_DELAY * 2, RETRY_DELAY * 4, RETRY_DELAY * 8, RETRY_DELAY * 16, None]
    assert _read_logs(caplog=caplog) == [
        (logging.WARNING, "factory_mindshub_usage_unavailable", "engine"),
    ] * MAX_ATTEMPTS
    assert read_next_due(db_uri=priced_store.db_uri, now=now + timedelta(days=1)) == NextRead(IDLE_WAIT_S)
    assert mark_unread_activity_due(db_uri=priced_store.db_uri, now=now + timedelta(days=1)) == 1
    assert _mark(store=priced_store, session_id="engine").attempts == 0


def test_a_failed_read_that_runs_out_after_a_pr_mark_is_marked_again_by_the_next_sweep(
    priced_store, factory_work_item_project, mindshub, minds_key,
):
    """A completed read covers the agent's activity. A merged PR and the close it brings mark
    it again with no new activity, and every try of that read fails. Giving up leaves the activity
    uncovered, so the next start's sweep marks the agent though its activity never moved."""
    turn = _engine_session(store=priced_store, project=factory_work_item_project)
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.25))
    mindshub.answer("thread-sub", body=_answer(session_id="thread-sub", estimated_cost_usd=0.5))
    assert read_next_due(db_uri=priced_store.db_uri, now=_mark(store=priced_store, session_id="engine").due_at) == (
        NextRead(0.0)
    )
    activity = _activity(store=priced_store, session_id="engine")
    assert _mark(store=priced_store, session_id="engine").read_activity_at == activity
    assert mark_unread_activity_due(db_uri=priced_store.db_uri) == 0

    item_scope = {"db_uri": priced_store.db_uri, "work_item_id": turn["work_item_id"]}
    _explicit(scope=item_scope, who="engine", number=7)
    apply_pr_observations(db_uri=priced_store.db_uri, owner_user_id=OWNER, project_id=turn["project_id"],
                          work_item_id=turn["work_item_id"], observations=[_pr(number=7, state="merged", minute=4)])
    marked = _mark(store=priced_store, session_id="engine")
    assert (marked.mark_seq, marked.attempts, marked.read_activity_at) == (3, 0, activity)
    mindshub.answer("thread-sub", status=500, body=b'{"detail": "internal"}')
    now = marked.due_at
    for _ in range(MAX_ATTEMPTS):
        assert read_next_due(db_uri=priced_store.db_uri, now=now) == NextRead(0.0)
        now = _mark(store=priced_store, session_id="engine").due_at or now

    given_up = _mark(store=priced_store, session_id="engine")
    assert (given_up.due_at, given_up.attempts, given_up.read_activity_at) == (None, MAX_ATTEMPTS, None)
    assert _activity(store=priced_store, session_id="engine") == activity
    assert _mindshub_columns(store=priced_store, session_id="engine") == (750_000, 0, False)

    assert mark_unread_activity_due(db_uri=priced_store.db_uri) == 1
    swept = _mark(store=priced_store, session_id="engine")
    assert (swept.mark_seq, swept.attempts) == (4, 0) and swept.due_at is not None


def test_an_unexpected_error_in_the_read_is_logged_at_error_and_counts_as_a_failed_try(
    priced_store, factory_work_item_project, mindshub, minds_key, monkeypatch, caplog,
):
    """An exception other than ``MindshubUsageUnavailable`` from the read is logged with its
    traceback and counts as one failed try, so the session backs off and stores nothing."""
    _engine_session(store=priced_store, project=factory_work_item_project)
    due = _mark(store=priced_store, session_id="engine").due_at

    def broken(**kwargs):
        raise RuntimeError("the usage client broke")

    monkeypatch.setattr(mindshub_reads, "read_mindshub_total", broken)
    with caplog.at_level(logging.WARNING, logger=mindshub_reads.__name__):
        assert read_next_due(db_uri=priced_store.db_uri, now=due) == NextRead(0.0)

    assert _read_logs(caplog=caplog) == [(logging.ERROR, "factory_mindshub_read_failed", "engine")]
    (logged,) = [record for record in caplog.records if record.name == mindshub_reads.__name__]
    assert logged.exc_info is not None and isinstance(logged.exc_info[1], RuntimeError)
    retry = _mark(store=priced_store, session_id="engine")
    assert (retry.attempts, retry.due_at, retry.read_activity_at) == (1, due + RETRY_DELAY, None)
    assert _mindshub_columns(store=priced_store, session_id="engine") == (None, None, False)


def test_a_failed_ids_lookup_backs_off_its_own_session_and_the_next_session_is_read(
    priced_store, factory_work_item_project, mindshub, minds_key, monkeypatch, caplog,
):
    """Session A's ids lookup raises: A counts one failed try and backs off, and session B,
    due after A, is read on the worker's next call."""
    _engine_session(store=priced_store, project=factory_work_item_project, session_id="engine-a")
    _engine_session(store=priced_store, project=factory_work_item_project, session_id="engine-b")
    first, second = _mark(store=priced_store, session_id="engine-a"), _mark(store=priced_store, session_id="engine-b")
    assert first.due_at < second.due_at
    mindshub.answer("h-engine-b", body=_answer(session_id="h-engine-b", estimated_cost_usd=0.25))
    real_lookup = mindshub_reads.engine_langfuse_ids

    def lookup(*, session, session_id):
        if session_id == "engine-a":
            raise RuntimeError("request rows unreadable")
        return real_lookup(session=session, session_id=session_id)

    monkeypatch.setattr(mindshub_reads, "engine_langfuse_ids", lookup)
    now = second.due_at
    with caplog.at_level(logging.WARNING, logger=mindshub_reads.__name__):
        assert read_next_due(db_uri=priced_store.db_uri, now=now) == NextRead(0.0)

    assert _read_logs(caplog=caplog) == [(logging.ERROR, "factory_mindshub_ids_failed", "engine-a")]
    backed_off = _mark(store=priced_store, session_id="engine-a")
    assert (backed_off.attempts, backed_off.due_at) == (1, now + RETRY_DELAY)
    assert mindshub.seen == []

    assert read_next_due(db_uri=priced_store.db_uri, now=now) == NextRead(0.0)

    assert mindshub.paths() == [b"/v1/usage/sessions/h-engine-b", b"/v1/usage/sessions/thread-sub"]
    assert _mindshub_columns(store=priced_store, session_id="engine-b") == (250_000, 0, False)
    assert _mark(store=priced_store, session_id="engine-b").due_at is None
    untouched = _mark(store=priced_store, session_id="engine-a")
    assert (untouched.attempts, untouched.due_at) == (1, now + RETRY_DELAY)


def test_without_a_key_the_queue_waits_before_any_ids_lookup_and_sleeps_through_commits(
    priced_store, factory_work_item_project, mindshub, minds_key, monkeypatch, caplog,
):
    """With no MindsHub key the due read spends no try and looks up no id, and the worker
    sleeps ``IDLE_WAIT_S`` whatever commits; once a key is set the same mark reads."""
    minds_key["value"] = ""
    _engine_session(store=priced_store, project=factory_work_item_project)
    due = _mark(store=priced_store, session_id="engine").due_at
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.25))
    real_lookup = mindshub_reads.engine_langfuse_ids
    lookups: list[str] = []

    def lookup(*, session, session_id):
        lookups.append(session_id)
        return real_lookup(session=session, session_id=session_id)

    monkeypatch.setattr(mindshub_reads, "engine_langfuse_ids", lookup)
    with caplog.at_level(logging.WARNING, logger=mindshub_reads.__name__):
        for _ in range(3):
            assert read_next_due(db_uri=priced_store.db_uri, now=due) == NextRead(IDLE_WAIT_S, wake_on_commit=False)

    assert (lookups, mindshub.seen, _read_logs(caplog=caplog)) == ([], [], [])
    waiting = _mark(store=priced_store, session_id="engine")
    assert (waiting.due_at, waiting.attempts) == (due, 0)

    minds_key["value"] = KEY
    assert read_next_due(db_uri=priced_store.db_uri, now=due) == NextRead(0.0)
    assert lookups == ["engine"]
    assert _mindshub_columns(store=priced_store, session_id="engine") == (250_000, 0, False)


def test_an_identical_read_writes_nothing(priced_store, factory_work_item_project, mindshub, minds_key, monkeypatch):
    """A read that finds the stored figures again answers "unchanged": it completes the
    mark, but writes no figure."""
    turn = _engine_session(store=priced_store, project=factory_work_item_project)
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.25))
    outcomes: list[str] = []

    def store_spy(**kwargs):
        outcome = store_mindshub_total(**kwargs)
        outcomes.append(outcome)
        return outcome

    monkeypatch.setattr(mindshub_reads, "store_mindshub_total", store_spy)
    assert read_next_due(db_uri=priced_store.db_uri, now=_mark(store=priced_store, session_id="engine").due_at) == (
        NextRead(0.0)
    )
    assert outcomes == ["stored"]

    _resume(store=priced_store, turn=turn, turn_index=1, seconds=60)
    _engine_stop(store=priced_store, turn=turn, turn_index=1, seconds=80)
    again = _mark(store=priced_store, session_id="engine")
    assert read_next_due(db_uri=priced_store.db_uri, now=again.due_at) == NextRead(0.0)

    assert outcomes == ["stored", "unchanged"]
    assert _mindshub_columns(store=priced_store, session_id="engine") == (250_000, 0, False)
    completed = _mark(store=priced_store, session_id="engine")
    assert (completed.due_at, completed.attempts, completed.read_activity_at) == (
        None, 0, _activity(store=priced_store, session_id="engine"),
    )


def test_a_lower_priced_read_is_kept_only_while_it_counts_more_unpriced_requests(
    priced_store, factory_work_item_project, mindshub, minds_key,
):
    """A read whose priced sum is lower than the stored one while it counts more unpriced
    requests is kept and tried again. A lower priced sum with no more unpriced requests is
    a correction, and it is stored."""
    turn = _engine_session(store=priced_store, project=factory_work_item_project)
    # The subagent's id answers 404, so h-engine's answer is the whole read.
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.5))
    assert read_next_due(db_uri=priced_store.db_uri, now=_mark(store=priced_store, session_id="engine").due_at) == (
        NextRead(0.0)
    )
    assert _mindshub_columns(store=priced_store, session_id="engine") == (500_000, 0, False)

    _resume(store=priced_store, turn=turn, turn_index=1, seconds=60)
    _engine_stop(store=priced_store, turn=turn, turn_index=1, seconds=80)
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.3, unpriced_requests=2))
    due = _mark(store=priced_store, session_id="engine").due_at
    assert read_next_due(db_uri=priced_store.db_uri, now=due) == NextRead(0.0)

    assert _mindshub_columns(store=priced_store, session_id="engine") == (500_000, 0, False)
    kept = _mark(store=priced_store, session_id="engine")
    assert (kept.attempts, kept.due_at) == (1, due + RETRY_DELAY)

    _resume(store=priced_store, turn=turn, turn_index=2, seconds=100)
    _engine_stop(store=priced_store, turn=turn, turn_index=2, seconds=120)
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.3))
    assert read_next_due(db_uri=priced_store.db_uri, now=_mark(store=priced_store, session_id="engine").due_at) == (
        NextRead(0.0)
    )

    assert _mindshub_columns(store=priced_store, session_id="engine") == (300_000, 0, False)
    stored = _mark(store=priced_store, session_id="engine")
    assert (stored.due_at, stored.attempts) == (None, 0)


def test_an_unpriced_read_keeps_a_priced_total_and_retries(priced_store, factory_work_item_project, mindshub,
                                                           minds_key):
    """While MindsHub can't price, a read with no priced request keeps the priced total
    (``store_mindshub_total`` answers "kept") and tries again, and the retry stores the
    figure once MindsHub prices again."""
    _engine_session(store=priced_store, project=factory_work_item_project)
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.25))
    mindshub.answer("thread-sub", body=_answer(session_id="thread-sub", estimated_cost_usd=0.000125))
    at = datetime.now(UTC)
    _mark_due(store=priced_store, session_id="engine", now=at)
    read_next_due(db_uri=priced_store.db_uri, now=at + READ_DELAY)
    assert _mindshub_columns(store=priced_store, session_id="engine") == (250_125, 0, False)
    with write_transaction(db_uri=priced_store.db_uri) as session:
        assert store_mindshub_total(session=session, session_id="engine", total=MindshubTotal(
            usd_micros=None, unpriced_requests=4, truncated=False,
        )) == "kept"
    assert _mindshub_columns(store=priced_store, session_id="engine") == (250_125, 0, False)

    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=None, unpriced_requests=3))
    mindshub.answer("thread-sub", body=_answer(session_id="thread-sub", estimated_cost_usd=None, unpriced_requests=1))
    later = at + timedelta(minutes=5)
    _mark_due(store=priced_store, session_id="engine", now=later)
    assert read_next_due(db_uri=priced_store.db_uri, now=later + READ_DELAY) == NextRead(0.0)

    assert _mindshub_columns(store=priced_store, session_id="engine") == (250_125, 0, False)
    retry = _mark(store=priced_store, session_id="engine")
    assert (retry.attempts, retry.due_at) == (1, later + READ_DELAY + RETRY_DELAY)

    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.5))
    mindshub.answer("thread-sub", body=_answer(session_id="thread-sub", estimated_cost_usd=0.000125))
    assert read_next_due(db_uri=priced_store.db_uri, now=retry.due_at) == NextRead(0.0)
    assert _mindshub_columns(store=priced_store, session_id="engine") == (500_125, 0, False)
    cleared = _mark(store=priced_store, session_id="engine")
    assert (cleared.due_at, cleared.attempts) == (None, 0)


def test_kept_reads_that_run_out_leave_the_activity_for_the_next_start(
    priced_store, factory_work_item_project, mindshub, minds_key,
):
    """MindsHub's usage report is late: every try of a stop's read comes back unpriced, so
    each keeps the stored priced total. After ``UNPRICED_ATTEMPTS`` kept reads nothing is
    due, but the activity stays uncovered, so the next start's sweep marks the agent and
    its read stores the late price."""
    turn = _engine_session(store=priced_store, project=factory_work_item_project)
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.25))
    assert read_next_due(db_uri=priced_store.db_uri, now=_mark(store=priced_store, session_id="engine").due_at) == (
        NextRead(0.0)
    )
    assert _mindshub_columns(store=priced_store, session_id="engine") == (250_000, 0, False)

    _resume(store=priced_store, turn=turn, turn_index=1, seconds=60)
    _engine_stop(store=priced_store, turn=turn, turn_index=1, seconds=80)
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=None, unpriced_requests=2))
    now = _mark(store=priced_store, session_id="engine").due_at
    for attempt in range(1, UNPRICED_ATTEMPTS + 1):
        assert read_next_due(db_uri=priced_store.db_uri, now=now) == NextRead(0.0)
        assert _mark(store=priced_store, session_id="engine").attempts == attempt
        now = _mark(store=priced_store, session_id="engine").due_at or now

    given_up = _mark(store=priced_store, session_id="engine")
    assert (given_up.due_at, given_up.read_activity_at) == (None, None)
    assert _mindshub_columns(store=priced_store, session_id="engine") == (250_000, 0, False)
    assert read_next_due(db_uri=priced_store.db_uri, now=now + timedelta(days=1)) == NextRead(IDLE_WAIT_S)

    later = now + timedelta(days=1)
    assert mark_unread_activity_due(db_uri=priced_store.db_uri, now=later) == 1
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.4))
    assert read_next_due(db_uri=priced_store.db_uri, now=later + READ_DELAY) == NextRead(0.0)
    assert _mindshub_columns(store=priced_store, session_id="engine") == (400_000, 0, False)
    covered = _mark(store=priced_store, session_id="engine")
    assert (covered.due_at, covered.read_activity_at) == (None, _activity(store=priced_store, session_id="engine"))


def test_an_unpriced_first_read_is_stored_retried_and_then_left_for_the_next_start(
    priced_store, factory_work_item_project, mindshub, minds_key,
):
    """With no priced total to keep, a read with no priced request is stored. Its unpriced
    requests make it try again up to ``UNPRICED_ATTEMPTS`` times. The last try leaves the
    activity uncovered, since MindsHub can price it later, so the next start's sweep marks
    the agent again."""
    _engine_session(store=priced_store, project=factory_work_item_project)
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=None, unpriced_requests=3))
    mindshub.answer("thread-sub", body=_answer(session_id="thread-sub", estimated_cost_usd=None, unpriced_requests=1))
    at = datetime.now(UTC)
    _mark_due(store=priced_store, session_id="engine", now=at)
    now = at + READ_DELAY
    waits: list[timedelta | None] = []

    for attempt in range(1, UNPRICED_ATTEMPTS + 1):
        assert read_next_due(db_uri=priced_store.db_uri, now=now) == NextRead(0.0)
        mark = _mark(store=priced_store, session_id="engine")
        assert mark.attempts == attempt
        assert _mindshub_columns(store=priced_store, session_id="engine") == (None, 4, False)
        waits.append(None if mark.due_at is None else mark.due_at - now)
        now = mark.due_at or now

    assert waits == [RETRY_DELAY, RETRY_DELAY * 2, None]
    assert mindshub.paths() == [b"/v1/usage/sessions/h-engine", b"/v1/usage/sessions/thread-sub"] * UNPRICED_ATTEMPTS
    assert _mark(store=priced_store, session_id="engine").read_activity_at is None
    assert read_next_due(db_uri=priced_store.db_uri, now=now + timedelta(days=1)) == NextRead(IDLE_WAIT_S)
    assert mark_unread_activity_due(db_uri=priced_store.db_uri, now=now + timedelta(days=1)) == 1


@pytest.mark.parametrize("stored", [False, True], ids=["nothing-stored", "total-stored"])
def test_a_read_where_every_id_answers_404_covers_the_activity_only_once_a_total_is_stored(
    priced_store, factory_work_item_project, mindshub, minds_key, stored,
):
    """Every id answers 404, as when the read's key belongs to another organization than the
    agent's. With nothing stored the read completes but leaves the activity uncovered, so
    the next start reads the agent again. With a total stored the read covers it, and the
    total stays."""
    _engine_session(store=priced_store, project=factory_work_item_project)
    if stored:
        with write_transaction(db_uri=priced_store.db_uri) as session:
            store_mindshub_total(session=session, session_id="engine", total=MindshubTotal(
                usd_micros=250_000, unpriced_requests=0, truncated=False,
            ))
    due = _mark(store=priced_store, session_id="engine").due_at

    assert read_next_due(db_uri=priced_store.db_uri, now=due) == NextRead(0.0)

    assert mindshub.paths() == [b"/v1/usage/sessions/h-engine", b"/v1/usage/sessions/thread-sub"]
    read = _mark(store=priced_store, session_id="engine")
    activity = _activity(store=priced_store, session_id="engine")
    assert (read.due_at, read.attempts, read.read_activity_at) == (None, 0, activity if stored else None)
    assert _mindshub_columns(store=priced_store, session_id="engine") == (
        (250_000, 0, False) if stored else (None, None, False)
    )
    assert mark_unread_activity_due(db_uri=priced_store.db_uri, now=due + timedelta(days=1)) == (0 if stored else 1)


def test_an_answer_too_large_to_store_fails_its_own_read_and_the_next_session_is_read(
    priced_store, factory_work_item_project, mindshub, minds_key, caplog,
):
    """Session A's answer sums past the run rollup's integer: the read fails before any
    write and counts one try, so A backs off and session B, due after A, is read next."""
    _engine_session(store=priced_store, project=factory_work_item_project, session_id="engine-a")
    _engine_session(store=priced_store, project=factory_work_item_project, session_id="engine-b")
    first, second = _mark(store=priced_store, session_id="engine-a"), _mark(store=priced_store, session_id="engine-b")
    assert first.due_at < second.due_at
    mindshub.answer("h-engine-a", body=_answer(session_id="h-engine-a", estimated_cost_usd=1e13))
    mindshub.answer("h-engine-b", body=_answer(session_id="h-engine-b", estimated_cost_usd=0.25))
    now = second.due_at

    with caplog.at_level(logging.WARNING, logger=mindshub_reads.__name__):
        assert read_next_due(db_uri=priced_store.db_uri, now=now) == NextRead(0.0)

    assert _read_logs(caplog=caplog) == [(logging.ERROR, "factory_mindshub_read_failed", "engine-a")]
    backed_off = _mark(store=priced_store, session_id="engine-a")
    assert (backed_off.attempts, backed_off.due_at) == (1, now + RETRY_DELAY)
    assert _mindshub_columns(store=priced_store, session_id="engine-a") == (None, None, False)

    assert read_next_due(db_uri=priced_store.db_uri, now=now) == NextRead(0.0)

    assert _mindshub_columns(store=priced_store, session_id="engine-b") == (250_000, 0, False)
    assert _mark(store=priced_store, session_id="engine-b").due_at is None


def test_an_unreadable_launch_counts_as_not_served_and_never_fails_the_stop(priced_store, factory_work_item_project,
                                                                            caplog):
    """A Claude Code record whose ``launch`` this version can't parse, as a later version may
    write it, counts as not MindsHub-served: its turn end and its Stop commit and mark
    nothing, and each logs one warning."""
    tab = str(uuid4())
    item = _item(store=priced_store, project=factory_work_item_project)
    turn = _launch(store=priced_store, item=item, session_id=tab, agent="start_work",
                   harness="claude_code", launch_mode="mindshub", first=True)
    with write_transaction(db_uri=priced_store.db_uri) as session:
        session.get(FactorySessionRecordRow, tab).launch = {"launched": {"harness": "a-later-harness"}}

    with caplog.at_level(logging.WARNING, logger=mindshub_reads.__name__):
        _end(store=priced_store, turn=turn)
        request_stops(db_uri=priced_store.db_uri, owner=OWNER, request=StopRequest(session_id=tab))

    assert _state(store=priced_store, turn=turn) == "stopped"
    assert [row.kind for row in events_after(db_uri=priced_store.db_uri, after=0)
            if row.session_id == tab and row.kind in {"turn.ended", "stopped"}] == ["turn.ended", "stopped"]
    assert _marks(store=priced_store) == []
    assert _read_logs(caplog=caplog) == [(logging.WARNING, "factory_mindshub_launch_unreadable", tab)] * 2


# The worker


async def test_the_worker_sweeps_at_start_reads_what_it_marked_and_ends_when_canceled(
    priced_store, factory_work_item_project, mindshub, minds_key, monkeypatch,
):
    """``read_due_totals`` marks the unread agent in its start sweep, reads it, stores its
    total, and ends when canceled."""
    monkeypatch.setattr(mindshub_reads, "READ_DELAY", timedelta(0))
    _engine_session(store=priced_store, project=factory_work_item_project)
    _drop_marks(store=priced_store)
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.25))
    mindshub.answer("thread-sub", body=_answer(session_id="thread-sub", estimated_cost_usd=0.5))

    worker = asyncio.create_task(mindshub_reads.read_due_totals(db_uri=priced_store.db_uri))
    try:
        await _until(predicate=lambda: _mindshub_columns(store=priced_store, session_id="engine") == (
            750_000, 0, False,
        ))
    finally:
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker

    assert worker.cancelled()
    read = _mark(store=priced_store, session_id="engine")
    assert (read.mark_seq, read.due_at, read.attempts, read.read_activity_at) == (
        1, None, 0, _activity(store=priced_store, session_id="engine"),
    )
    assert mindshub.paths() == [b"/v1/usage/sessions/h-engine", b"/v1/usage/sessions/thread-sub"]


async def test_a_failed_start_sweep_is_logged_and_tried_again_after_the_error_wait(
    priced_store, factory_work_item_project, mindshub, minds_key, monkeypatch, caplog,
):
    """The start sweep raises once, as when it waits too long for the write lock: the
    worker logs it, waits ``ERROR_WAIT_S`` and sweeps again, and that sweep's mark is read."""
    monkeypatch.setattr(mindshub_reads, "READ_DELAY", timedelta(0))
    monkeypatch.setattr(mindshub_reads, "ERROR_WAIT_S", 0.0)
    real_sweep = mindshub_reads.mark_unread_activity_due
    sweeps: list[str] = []

    def sweep(**kwargs):
        sweeps.append("sweep")
        if len(sweeps) == 1:
            raise RuntimeError("database is locked")
        return real_sweep(**kwargs)

    monkeypatch.setattr(mindshub_reads, "mark_unread_activity_due", sweep)
    _engine_session(store=priced_store, project=factory_work_item_project)
    _drop_marks(store=priced_store)
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.25))

    with caplog.at_level(logging.WARNING, logger=mindshub_reads.__name__):
        worker = asyncio.create_task(mindshub_reads.read_due_totals(db_uri=priced_store.db_uri))
        try:
            await _until(predicate=lambda: _mindshub_columns(store=priced_store, session_id="engine") == (
                250_000, 0, False,
            ))
        finally:
            worker.cancel()
            with pytest.raises(asyncio.CancelledError):
                await worker

    assert sweeps == ["sweep", "sweep"]
    assert _read_logs(caplog=caplog) == [(logging.ERROR, "Factory MindsHub worker failed; retrying in five seconds", None)]
    (logged,) = [record for record in caplog.records if record.name == mindshub_reads.__name__]
    assert isinstance(logged.exc_info[1], RuntimeError)
    assert _mark(store=priced_store, session_id="engine").due_at is None


async def test_without_a_key_the_worker_sleeps_and_reads_once_a_key_arrives(
    priced_store, factory_work_item_project, mindshub, minds_key, monkeypatch,
):
    """With no MindsHub key the worker's loop sleeps ``IDLE_WAIT_S`` between checks and
    spends no try. Once the key is set, its next check reads the mark."""
    monkeypatch.setattr(mindshub_reads, "READ_DELAY", timedelta(0))
    monkeypatch.setattr(mindshub_reads, "IDLE_WAIT_S", 0.01)
    minds_key["value"] = ""
    real_next = mindshub_reads.read_next_due
    answers: list[NextRead] = []

    def next_due(**kwargs):
        answer = real_next(**kwargs)
        answers.append(answer)
        return answer

    monkeypatch.setattr(mindshub_reads, "read_next_due", next_due)
    _engine_session(store=priced_store, project=factory_work_item_project)
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.25))

    worker = asyncio.create_task(mindshub_reads.read_due_totals(db_uri=priced_store.db_uri))
    try:
        await _until(predicate=lambda: len(answers) >= 3)
        assert set(answers) == {NextRead(0.01, wake_on_commit=False)}
        assert (mindshub.seen, _mark(store=priced_store, session_id="engine").attempts) == ([], 0)
        minds_key["value"] = KEY
        await _until(predicate=lambda: _mindshub_columns(store=priced_store, session_id="engine") == (
            250_000, 0, False,
        ))
    finally:
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker


@pytest.mark.sqlite_only
async def test_the_lifespan_starts_the_worker_after_recovery_and_cancels_it_at_shutdown(
    boot, factory_home, factory_work_item_project, mindshub, monkeypatch,
):
    """The server's lifespan starts ``read_due_totals`` after the restart recovery
    (``recover_asks_on_start``, which runs ``recover_on_start``). Under the lifespan the
    worker's start sweep marks an agent no read covered, its read stores the total, and
    at shutdown the worker's task is canceled."""
    app, _order, _probe = boot()
    store = factory_home.db_uri
    lineage.run_factory_migrations(db_uri=store)
    monkeypatch.setattr(server, "run_dev_setup", lambda: store)
    monkeypatch.setattr(engine_events, "get_ask_broker", lambda *, db_uri: SimpleNamespace(recover=lambda: None))
    monkeypatch.setattr(environment, "factory_owner_user_id", lambda: None)
    monkeypatch.setattr(mindshub_reads, "READ_DELAY", timedelta(0))
    monkeypatch.setattr(mindshub_reads, "engine_inference_credential",
                        lambda: InferenceCredential(minds_url=MINDS_URL, api_key=KEY))
    order: list[str] = []
    real_sweep = mindshub_reads.mark_unread_activity_due
    real_worker = mindshub_reads.read_due_totals

    def recover(*, db_uri):
        # Code's recovery has its own tests.
        order.append("recover")

    def worker(**kwargs):
        # The lifespan calls this as it creates the worker's task.
        order.append("worker")
        return real_worker(**kwargs)

    def sweep(**kwargs):
        order.append("sweep")
        return real_sweep(**kwargs)

    monkeypatch.setattr(engine_events, "recover_on_start", recover)
    monkeypatch.setattr(mindshub_reads, "read_due_totals", worker)
    monkeypatch.setattr(mindshub_reads, "mark_unread_activity_due", sweep)
    _engine_session(store=factory_home, project=factory_work_item_project)
    # Only the start sweep can mark the agent now.
    _drop_marks(store=factory_home)
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.25))

    async with server.lifespan(app):
        await _until(predicate=lambda: _mindshub_columns(store=factory_home, session_id="engine") == (
            250_000, 0, False,
        ))
        (task,) = (running for running in asyncio.all_tasks() if running.get_coro().__name__ == "read_due_totals")

    assert task.cancelled()
    assert order == ["recover", "worker", "sweep"]
    assert _mark(store=factory_home, session_id="engine").due_at is None
