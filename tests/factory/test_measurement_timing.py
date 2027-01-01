"""Event-time accounting and durable settlement through the normal Factory writer."""

import asyncio
from contextlib import suppress
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import TypeAdapter

from cowork.factory.ask_broker import record_opening_in_transaction
from cowork.factory.ask_records import Ask, Grant
from cowork.factory.event_stream import append_event
from cowork.factory.events import FactoryEvent
from cowork.factory.measurement_contracts import RequestInput
from cowork.factory.measurement_timing import observe_claude_tool
from cowork.factory.measurement_writer import flush_due_requests
from cowork.factory.records import record_request
from cowork.factory.write_path import dispose_engines, write_transaction

START = datetime(2026, 11, 2, 12, tzinfo=UTC)
EVENT = TypeAdapter(FactoryEvent)


def when(seconds: float) -> datetime:
    return START + timedelta(seconds=seconds)


@pytest.fixture
def store(measurement_store):
    return measurement_store


def emit(store, event_kind, seconds, *, source="hook", harness="claude_code", **data):
    event = EVENT.validate_python({
        "user_id": "owner", "project_id": "project", "session_id": "tab", "harness": harness,
        "source": source, "kind": event_kind, "at": when(seconds), "data": data,
    })
    append_event(db_uri=store.db_uri, event=event)


def call(store, name, began, *, received=None, turn=0, **fields):
    request = RequestInput(
        session_id="tab", conversation_index=1, turn_index=turn, request_id=name, model="opus",
        began_at=when(began), route="claude_own_sign_in", cost_usd="0.005", source="otel", **fields,
    )
    record_request(db_uri=store.db_uri, request=request, now=when(began if received is None else received))


def credited(store):
    return store.rows(sql="SELECT request_id, working_seconds FROM factory_request_records ORDER BY request_id")


def test_parallel_agents_settle_separately_and_claim_foreground_seconds_only_once(store):
    emit(store, "turn.started", 0, turn_index=0, opened_by="user")
    call(store, "a", 0)
    call(store, "b", 5, maker="subagent", agent_id="sub", agent_type="Explore")
    assert credited(store) == []
    call(store, "c", 10)
    assert credited(store) == [("a", 5)]
    emit(store, "turn.ended", 20, turn_index=0, reason="stop")

    # New connections must load the outstanding calls and their original deadline.
    dispose_engines()
    assert flush_due_requests(db_uri=store.db_uri, now=when(49)) == 0
    assert flush_due_requests(db_uri=store.db_uri, now=when(50)) == 2
    assert credited(store) == [("a", 5), ("b", 5), ("c", 10)]
    call(store, "d", 15, received=65)
    assert credited(store) == [("a", 5), ("b", 5), ("c", 10), ("d", 0)]
    assert store.rows(sql="SELECT SUM(usd_list), SUM(working_seconds) FROM factory_request_records") == [(20_000, 20)]


def test_open_asks_and_inactive_gaps_partition_the_wall_clock(store):
    emit(store, "turn.started", 0, turn_index=0, opened_by="user")
    call(store, "first", 0)
    emit(store, "ask.opened", 10, ask_id="permission", kind="permission", summary="Continue?", answerable_in=["inbox"])
    emit(store, "ask.answered", 610, ask_id="permission", answered_in="inbox", decision="allow")
    emit(store, "tool.used", 1810, tool_name="Read", success=True)
    emit(store, "turn.ended", 1820, turn_index=0, reason="stop")
    flush_due_requests(db_uri=store.db_uri, now=when(1850))
    assert store.rows(sql="SELECT working_seconds, waiting_on_person_seconds, idle_gap_seconds FROM factory_turn_records") == [
        (20, 600, 1200),
    ]
    assert credited(store) == [("first", 20)]


def test_a_turns_seconds_hold_the_microseconds_of_its_timestamps(store):
    """Each span adds its seconds as a float, and 0.1 s then 0.2 s of waiting
    would read 0.30000000000000004 s."""
    emit(store, "turn.started", 0, turn_index=0, opened_by="user")
    call(store, "first", 0)
    for ask_id, opened, answered in (("one", 10, 10.1), ("two", 20, 20.2)):
        emit(store, "ask.opened", opened, ask_id=ask_id, kind="permission", summary="Continue?", answerable_in=["inbox"])
        emit(store, "ask.answered", answered, ask_id=ask_id, answered_in="inbox", decision="allow")
    emit(store, "turn.ended", 30, turn_index=0, reason="stop")
    flush_due_requests(db_uri=store.db_uri, now=when(60))
    assert store.rows(sql="SELECT working_seconds, waiting_on_person_seconds FROM factory_turn_records") == [(29.7, 0.3)]


def test_only_turn_intersecting_reported_gap_is_incomplete(store):
    for index, start in enumerate([0, 20, 40]):
        emit(store, "turn.started", start, turn_index=index, opened_by="user")
        if index == 1:
            emit(store, "adapter.degraded", 25, reason="restart", gap=[when(22), when(25)])
        emit(store, "turn.ended", start + 10, turn_index=index, reason="stop")
    assert store.rows(sql="SELECT turn_index, complete FROM factory_turn_records ORDER BY turn_index") == [
        (0, 1), (1, 0), (2, 1),
    ]


@pytest.mark.parametrize(("harness", "first_stop", "records"), [
    ("codex_tab", None, [(1, 0), (2, 1)]),
    ("codex_tab", 20, [(1, 1), (2, 1)]),
    ("claude_code", None, [(2, 1)]),
])
def test_a_codex_tabs_next_prompt_ends_the_turn_whose_stop_never_came(store, harness, first_stop, records):
    """A Codex tab runs one turn at a time, so its next prompt closes an earlier turn whose Stop was lost as
    incomplete, at the prompt. A turn whose Stop came keeps its own complete record. A Claude Code turn can stay
    open under a later one, as a queued prompt's does, so the later prompt closes nothing."""
    emit(store, "turn.started", 0, harness=harness, turn_index=1, opened_by="user")
    if first_stop is not None:
        emit(store, "turn.ended", first_stop, harness=harness, turn_index=1, reason="stop")
    emit(store, "turn.started", 30, harness=harness, turn_index=2, opened_by="user")
    emit(store, "turn.ended", 40, harness=harness, turn_index=2, reason="stop")
    assert store.rows(sql="SELECT turn_index, complete FROM factory_turn_records ORDER BY turn_index") == records
    if harness == "codex_tab":
        ((ended,),) = store.rows(sql="SELECT ended_at FROM factory_turn_records WHERE turn_index = 1")
        # SQLite returns the UTC time as text with no zone, and PostgreSQL returns an aware datetime.
        moment = ended.astimezone(UTC) if isinstance(ended, datetime) else datetime.fromisoformat(ended).replace(tzinfo=UTC)
        assert moment == when(first_stop or 30)


def test_late_call_gets_only_previously_unassigned_time_even_when_the_worker_runs_late(store):
    emit(store, "turn.started", 0, turn_index=0, opened_by="user")
    call(store, "first", 20)
    emit(store, "turn.ended", 60, turn_index=0, reason="stop")
    # The worker misses its deadline. Submission settles the first call before
    # admitting a late one that overlaps it, using the original end at second 60.
    call(store, "late", 10, received=105)
    assert credited(store) == [("first", 40), ("late", 10)]
    call(store, "earliest", 0, received=110)
    assert credited(store) == [("earliest", 10), ("first", 40), ("late", 10)]


def test_a_tool_arriving_during_the_next_turn_counts_in_its_original_turn(store):
    emit(store, "turn.started", 0, turn_index=0, opened_by="user")
    emit(store, "turn.ended", 10, turn_index=0, reason="stop")
    emit(store, "turn.started", 20, turn_index=1, opened_by="user")
    emit(store, "tool.used", 5, tool_name="Read", success=True)
    emit(store, "turn.ended", 30, turn_index=1, reason="stop")
    # ->> reads a key on both databases, and PostgreSQL answers it as text, so it is cast back to a count.
    assert store.rows(sql="""
        SELECT turn_index, COALESCE(CAST(tool_calls->>'Read' AS INTEGER), 0)
        FROM factory_turn_rollups ORDER BY turn_index
    """) == [(0, 1), (1, 0)]


def test_session_end_settles_last_call_when_the_turn_hooks_never_arrive(store):
    call(store, "only", 5)
    emit(store, "session.ended", 15, reason="end_agent")
    assert flush_due_requests(db_uri=store.db_uri, now=when(44)) == 0
    assert flush_due_requests(db_uri=store.db_uri, now=when(45)) == 1
    assert credited(store) == [("only", 0)]
    assert store.rows(sql="SELECT COUNT(*) FROM factory_turn_records") == [(0,)]


def test_took_freezes_after_the_final_clock_settles_and_relaunch_reopens_it(store, factory_work_item_project):
    from tests.factory.test_session_records import _launch

    def took():
        return store.rows(sql="SELECT took_hours FROM factory_run_rollups WHERE session_id = 'tab'")[0][0]

    emit(store, "turn.started", 0, turn_index=0, opened_by="user")
    call(store, "first", 0)
    emit(store, "ask.opened", 10, ask_id="permission", kind="permission", summary="Continue?", answerable_in=["inbox"])
    emit(store, "ask.answered", 20, ask_id="permission", answered_in="inbox", decision="allow")
    assert took() is None
    emit(store, "tool.used", 30, tool_name="Read", success=True)
    emit(store, "session.ended", 1030, source="launcher", reason="end_agent")
    assert took() == pytest.approx(20 / 3600)
    # A buffered Claude observation splits the 1,000-second idle gap into two working intervals.
    with write_transaction(db_uri=store.db_uri) as db:
        observe_claude_tool(db, "tab", 0, at=when(530), now=when(1031))
    assert store.rows(sql="SELECT working_seconds FROM factory_run_rollups WHERE session_id = 'tab'") == [(1020,)]
    emit(store, "session.ended", 1032, reason="second end report")
    assert took() == pytest.approx(20 / 3600)
    _launch(store=store, project=factory_work_item_project, session_id="tab", work_item_id=None, at=when(1045))
    assert took() is None
    emit(store, "turn.started", 1050, turn_index=1, opened_by="user")
    call(store, "second", 1050, turn=1)
    emit(store, "session.ended", 1055, source="launcher", reason="end_agent")
    assert took() == pytest.approx(1025 / 3600)


@pytest.mark.parametrize("resolve_first", [False, True])
def test_delayed_blocking_ask_counts_its_actual_interval_once(store, resolve_first):
    emit(store, "turn.started", 0, turn_index=0, opened_by="user")
    call(store, "first", 0)
    emit(store, "tool.used", 20, tool_name="Read", success=True)
    answer = dict(ask_id="permission", answered_in="inbox", decision="allow")
    if resolve_first:
        emit(store, "ask.answered", 30, **answer)
    emit(store, "ask.opened", 10, ask_id="permission", kind="permission", summary="Continue?", answerable_in=["inbox"])
    if not resolve_first:
        emit(store, "ask.answered", 30, **answer)
    emit(store, "turn.ended", 40, turn_index=0, reason="stop")
    flush_due_requests(db_uri=store.db_uri, now=when(70))
    assert store.rows(sql="SELECT working_seconds, waiting_on_person_seconds FROM factory_turn_records") == [(20, 20)]
    assert credited(store) == [("first", 20)]


def test_nonblocking_open_ask_leaves_turn_time_in_work(store):
    emit(store, "turn.started", 0, turn_index=0, opened_by="user")
    emit(store, "ask.opened", 10, ask_id="proposal", kind="rule_proposal", summary="Use rule?", answerable_in=["inbox"])
    emit(store, "turn.ended", 40, turn_index=0, reason="stop")
    assert store.rows(sql="SELECT working_seconds, waiting_on_person_seconds FROM factory_turn_records") == [(40, 0)]


@pytest.mark.parametrize(("turn_began", "start_comes_late"), [(0, False), (20, False), (0, True)],
                         ids=["opens-in-the-turn", "opens-before-the-turn", "opens-before-a-late-turn-start"])
@pytest.mark.parametrize(("source", "holds"), [("sidecar", False), ("mcp", True)],
                         ids=["sub-issues-card", "tool-call-card"])
def test_only_a_card_that_holds_its_agent_counts_as_waiting_on_the_person(
    store, source, holds, turn_began, start_comes_late,
):
    """Build works on beside the sub-issues' card that Cowork opens, while a tool call waits on its own card."""
    def start_turn():
        emit(store, "turn.started", turn_began, turn_index=0, opened_by="user")

    if turn_began < 10 and not start_comes_late:
        start_turn()
    card = Ask(ask_id="card", kind="reaches_people", session_id="tab", harness="claude_code", opened_at=when(10),
               summary="Create the Linear sub-issues", answerable_in=["inbox", "tab"],
               grant=Grant(type="mcp_tool", tool_name="mcp__cowork__linear_issue_create"))
    with write_transaction(db_uri=store.db_uri) as session:
        _, opened = record_opening_in_transaction(db=session, ask=card, user_id="owner", project_id="project",
                                                  source=source)
    assert opened
    if turn_began > 10 or start_comes_late:
        start_turn()
    emit(store, "turn.ended", 40, turn_index=0, reason="stop")
    waited = 40 - max(10, turn_began) if holds else 0
    assert store.rows(sql="SELECT working_seconds, waiting_on_person_seconds FROM factory_turn_records") == [
        (40 - turn_began - waited, waited),
    ]


def test_a_part_that_waits_on_the_sub_issues_card_counts_from_its_wait(store):
    """Build works on beside the card Cowork opened ahead, then a part's call waits on it, as its ``ask.returned``
    says, until the turn ends."""
    emit(store, "turn.started", 0, turn_index=0, opened_by="user")
    card = Ask(ask_id="card", kind="reaches_people", session_id="tab", harness="claude_code", opened_at=when(10),
               summary="Create the Linear sub-issues", answerable_in=["inbox", "tab"],
               grant=Grant(type="mcp_tool", tool_name="mcp__cowork__linear_issue_create"))
    with write_transaction(db_uri=store.db_uri) as session:
        record_opening_in_transaction(db=session, ask=card, user_id="owner", project_id="project", source="sidecar")
    emit(store, "ask.returned", 20, source="sidecar", ask_id="card", tool_name="mcp__cowork__linear_issue_create")
    emit(store, "turn.ended", 40, turn_index=0, reason="stop")
    assert store.rows(sql="SELECT working_seconds, waiting_on_person_seconds FROM factory_turn_records") == [(20, 20)]


def test_delayed_turn_end_discards_the_later_unassigned_interval(store):
    emit(store, "turn.started", 0, turn_index=0, opened_by="user")
    call(store, "first", 0)
    emit(store, "tool.used", 20, tool_name="Read", success=True)
    emit(store, "turn.ended", 10, turn_index=0, reason="stop")
    flush_due_requests(db_uri=store.db_uri, now=when(40))
    assert store.rows(sql="SELECT working_seconds, complete FROM factory_turn_records") == [(10, 1)]
    assert credited(store) == [("first", 10)]


@pytest.mark.asyncio
async def test_restart_worker_settles_persisted_deadline_without_another_event(store, monkeypatch):
    from cowork.factory.measurement_writer import settle_pending_requests

    monkeypatch.setitem(globals(), "START", datetime.now(UTC) - timedelta(minutes=1))

    emit(store, "turn.started", 0, turn_index=0, opened_by="user")
    call(store, "final", 0)
    emit(store, "turn.ended", 5, turn_index=0, reason="stop")
    dispose_engines()
    worker = asyncio.create_task(settle_pending_requests(db_uri=store.db_uri))
    try:
        async with asyncio.timeout(10):
            while not await asyncio.to_thread(credited, store):
                await asyncio.sleep(0.05)
        assert credited(store) == [("final", 5)]
    finally:
        worker.cancel()
        with suppress(asyncio.CancelledError):
            await worker
