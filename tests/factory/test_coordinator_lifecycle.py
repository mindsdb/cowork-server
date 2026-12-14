"""The same coordinator lifecycle ask survives duplicate signals, cancel and the window's Stop receipts."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import event

from cowork.factory import events as ev
from cowork.factory.contract import (
    FACTORY_COORDINATOR_LIFECYCLE_PATH, FACTORY_COORDINATOR_PATH, STOP_OBSERVATION_PATH, STOP_READY_PATH, WRAP_UP_TEXT,
)
from cowork.factory.coordinator_lifecycle import INTERVAL, CoordinatorChanged, _due, check_thresholds, propose_replacement
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event
from cowork.factory.records_delete import delete_all_records
from cowork.factory.snapshot import read_factory_state
from cowork.factory.write_path import read_transaction
from tests.factory.test_coordinator import _start
from tests.factory.test_hosted_tab_relaunch import Agent, hook_scope, spawned, worked, stop_now
from tests.factory.test_launch_go import BEARER, DESKTOP, OWNER, START_HEADERS, _client, check, store  # noqa: F401
from tests.factory.test_session_resume import write_note


@pytest.fixture(autouse=True)
def signed_in(monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)


async def coordinator(client, store, at, *, wait_for_prompt=True):
    opened = await client.post(FACTORY_COORDINATOR_PATH, headers=START_HEADERS, json=_start(store.project_id))
    assert opened.status_code == 201, opened.text
    session_id = str(uuid4())
    answer = await check(client, session_id=session_id, ask_id=opened.json()["proposal_ask_id"])
    assert answer.status_code == 200, answer.text
    agent = Agent(session_id, answer.json()["launch_seq"], str(uuid4()))
    await spawned(client=client, agent=agent)
    if not wait_for_prompt:
        return agent
    append_event(db_uri=store.db_uri, event=ev.SessionStarted(
        **hook_scope(store=store, agent=agent), at=at, data=ev.SessionStartedData(cwd="/work/wt"),
    ))
    worked(store=store, agent=agent, turns=1)
    return agent


async def card(client, store):
    answer = await client.get(FACTORY_COORDINATOR_PATH, params={"project_id": store.project_id}, headers=BEARER)
    assert answer.status_code == 200, answer.text
    return answer.json()["lifecycle"]


async def answer(client, store, card, action, headers=START_HEADERS):
    return await client.post(FACTORY_COORDINATOR_LIFECYCLE_PATH, headers=headers, json={
        "ask_id": card["ask_id"], "session_id": card["session_id"], "project_id": store.project_id, "action": action,
    })


async def test_first_start_clock_cancel_and_compaction(store):
    async with _client() as client:
        now = datetime.now(UTC)
        first = now - INTERVAL
        agent = await coordinator(client, store, first)
        # A later SessionStart on the same stable session never resets the threshold.
        scope = hook_scope(store=store, agent=agent)
        append_event(db_uri=store.db_uri, event=ev.SessionStarted(**scope, at=now, data=ev.SessionStartedData(cwd="/work/wt")))
        check_thresholds(db_uri=store.db_uri, now=now - timedelta(seconds=1))
        assert await card(client, store) is None
        check_thresholds(db_uri=store.db_uri, now=now)
        first_card = await card(client, store)
        assert (first_card["kind"], first_card["stage"]) == ("coordinator_replace", "offer")
        assert (await answer(client, store, first_card, "cancel", headers=BEARER)).status_code == 403
        assert (await answer(client, store, first_card, "cancel")).status_code == 200
        assert (await answer(client, store, first_card, "cancel")).status_code == 200
        check_thresholds(db_uri=store.db_uri, now=now + INTERVAL - timedelta(seconds=1))
        assert await card(client, store) is None
        check_thresholds(db_uri=store.db_uri, now=now + INTERVAL)
        later = await card(client, store)
        assert later["ask_id"] != first_card["ask_id"]
        assert (await answer(client, store, later, "cancel")).status_code == 200
        for index in range(2):
            append_event(db_uri=store.db_uri, event=ev.Compacted(**scope, source_event_id=f"test-compact-{index}",
                                                                 data=ev.CompactedData(trigger="manual")))
        after_compact = await card(client, store)
        assert after_compact["ask_id"] != later["ask_id"]
        asks = read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER).open_asks
        assert [(ask.ask_id, ask.proposal.replaces) for ask in asks] == [(after_compact["ask_id"], agent.session_id)]
        assert read_factory_state(db_uri=store.db_uri, owner_user_id="somebody-else").open_asks == []


async def test_replace_on_idle_requests_fresh_note_once(store):
    async with _client() as client:
        agent = await coordinator(client, store, datetime.now(UTC))
        write_note(store=store, agent=agent, text="Earlier note", coordinator=True)
        append_event(db_uri=store.db_uri, event=ev.Compacted(**hook_scope(store=store, agent=agent),
                                                             data=ev.CompactedData(trigger="auto")))
        opened = await card(client, store)
        selected = await answer(client, store, opened, "replace")
        assert selected.status_code == 200, selected.text
        assert [(c["session_id"], c["how"]) for c in selected.json()["commands"]] == [(agent.session_id, "wrap_up")]
        replay = await answer(client, store, opened, "replace")
        assert replay.status_code == 200, replay.text
        assert replay.json()["commands"] == []
        assert (await card(client, store))["stage"] == "writing"
        [writing] = read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER).open_asks
        assert writing.coordinator_writing
        assert (await answer(client, store, opened, "cancel")).status_code == 409
        command, = selected.json()["commands"]
        for outcome in ("authorized", "dispatched"):
            receipt = await client.post(STOP_OBSERVATION_PATH, headers=DESKTOP, json={
                "session_id": agent.session_id, "attempt_id": command["attempt_id"], "outcome": outcome,
                "at": datetime.now(UTC).isoformat(),
            })
            assert receipt.status_code == 204, receipt.text
        scope = hook_scope(store=store, agent=agent)
        append_event(db_uri=store.db_uri, event=ev.TurnStarted(
            **scope, data=ev.TurnStartedData(turn_index=2, opened_by="wrap_up", prompt=WRAP_UP_TEXT),
        ))
        write_note(store=store, agent=agent, text="New handoff", coordinator=True)
        append_event(db_uri=store.db_uri, event=ev.TurnEnded(**scope, data=ev.TurnEndedData(turn_index=2, reason="stop")))
        ready = await card(client, store)
        assert (ready["ask_id"], ready["stage"], ready["note"]["markdown"]) == (opened["ask_id"], "review", "New handoff")
        [review] = read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER).open_asks
        assert not review.coordinator_writing
        append_event(db_uri=store.db_uri, event=ev.TurnStarted(
            **scope, data=ev.TurnStartedData(turn_index=3, opened_by="user"),
        ))
        assert await card(client, store) is None
        assert (await answer(client, store, opened, "replace")).status_code == 409


async def test_change_of_conversation_abandons_accepted_replacement(store):
    async with _client() as client:
        agent = await coordinator(client, store, datetime.now(UTC))
        scope = hook_scope(store=store, agent=agent)
        ask_id = propose_replacement(db_uri=store.db_uri, owner=OWNER, project_id=store.project_id, session_id=agent.session_id)
        assert (await answer(client, store, await card(client, store), "replace")).status_code == 200
        append_event(db_uri=store.db_uri, event=ev.ConversationStarted(
            **(scope | {"harness_session_id": str(uuid4())}),
            data=ev.ConversationStartedData(opened_by="clear", previous_harness_session_id=agent.conversation),
        ))
        assert await card(client, store) is None
        assert propose_replacement(db_uri=store.db_uri, owner=OWNER, project_id=store.project_id, session_id=agent.session_id) != ask_id


async def test_live_coordinator_keeps_its_first_start_clock_after_delete_all_records(store):
    async with _client() as client:
        first = datetime.now(UTC) - timedelta(hours=1)
        agent = await coordinator(client, store, first)
        delete_all_records(db_uri=store.db_uri, user_id=OWNER)
        # A later SessionStart on the retained launch must keep the original deadline.
        append_event(db_uri=store.db_uri, event=ev.SessionStarted(
            **hook_scope(store=store, agent=agent), data=ev.SessionStartedData(cwd="/work/wt"),
        ))
        check_thresholds(db_uri=store.db_uri, now=first + INTERVAL - timedelta(seconds=1))
        assert await card(client, store) is None
        check_thresholds(db_uri=store.db_uri, now=first + INTERVAL)
        assert (await card(client, store))["kind"] == "coordinator_replace"


async def test_reminder_tick_uses_the_active_coordinator_index_before_a_reminder_is_due(store):
    now = datetime.now(UTC)
    async with _client() as client:
        await coordinator(client, store, now)
    with read_transaction(db_uri=store.db_uri) as session:
        connection = session.connection()
        statements = []

        def capture(conn, cursor, statement, parameters, context, executemany):
            statements.append((statement, parameters))

        event.listen(connection, "before_cursor_execute", capture)
        try:
            assert list(_due(session, now)) == []
        finally:
            event.remove(connection, "before_cursor_execute", capture)
        # The idle path reads no event timestamps or per-agent rows after this indexed query.
        [(statement, parameters)] = statements
        plan = connection.exec_driver_sql("EXPLAIN QUERY PLAN " + statement, parameters).all()
        assert any("USING INDEX ix_factory_coordinator_reminders" in step for *_, step in plan), plan


def test_migration_recovers_first_native_start_or_retained_launch_after_records_deletion(factory_home, empty_factory_database):
    from alembic import command
    from cowork.factory.connection_rules import migration_engine
    from cowork.factory.lineage import factory_alembic_config

    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            config = factory_alembic_config()
            config.attributes["connection"] = connection
            command.upgrade(config, "e97b69664e07")
            connection.exec_driver_sql("""
                INSERT INTO factory_session_rows (session_id, user_id, project_id, projection)
                VALUES ('running','owner','project','{"flow_agent":"coordinator","harness":"claude_code"}'),
                       ('purged','owner','project','{"flow_agent":"coordinator","reseeded_launch_seq":4,"conversation_count":1}'),
                       ('starting','owner','project','{"flow_agent":"coordinator","reseeded_launch_seq":5,"conversation_count":0}')
            """)
            for seq, session_id, kind, source in (
                (1, "running", "session.started", "engine"),
                (2, "running", "session.started", "hook"), (3, "running", "session.started", "hook"),
                (4, "purged", "session.launching", "launcher"), (5, "starting", "session.launching", "launcher"),
            ):
                connection.exec_driver_sql("""
                    INSERT INTO factory_events (seq, event_id, schema_version, kind, at, received_at, user_id, project_id,
                                                session_id, harness, source, data)
                    VALUES (?, ?, 1, ?, ?, CURRENT_TIMESTAMP, 'owner', 'project', ?, 'claude_code', ?, '{}')
                """, (seq, str(uuid4()), kind, f"2026-12-10 12:00:0{seq}", session_id, source))
            command.upgrade(config, "4d72b9ea6f31")
            assert connection.exec_driver_sql("""
                SELECT session_id, coordinator_first_started_at FROM factory_session_rows ORDER BY session_id
            """).all() == [("purged", "2026-12-10 12:00:04"), ("running", "2026-12-10 12:00:02"), ("starting", None)]
    finally:
        engine.dispose()


async def test_stop_with_note_shows_restart_until_same_session_works(store):
    async with _client() as client:
        first = datetime.now(UTC) - INTERVAL + timedelta(minutes=10)
        agent = await coordinator(client, store, first)
        write_note(store=store, agent=agent, text="Resume here", coordinator=True)
        await stop_now(client=client, agent=agent)
        opened = await card(client, store)
        assert (opened["kind"], opened["note"]["markdown"], opened["note"]["writer_name"]) == (
            "coordinator_restart", "Resume here", "coord-alpha",
        )
        assert opened["stopped_at"]
        append_event(db_uri=store.db_uri, event=ev.TurnStarted(
            **hook_scope(store=store, agent=agent), data=ev.TurnStartedData(turn_index=2, opened_by="user"),
        ))
        assert await card(client, store) is None
        check_thresholds(db_uri=store.db_uri, now=first + INTERVAL)
        assert (await card(client, store))["kind"] == "coordinator_replace"


async def test_replace_from_a_stale_start_waits_for_the_first_prompt(store):
    async with _client() as client:
        agent = await coordinator(client, store, datetime.now(UTC), wait_for_prompt=False)
        second = await client.post(FACTORY_COORDINATOR_PATH, headers=START_HEADERS, json=_start(store.project_id))
        assert second.status_code == 409
        selected = await answer(client, store, await card(client, store), "replace")
        assert selected.status_code == 200, selected.text
        assert selected.json()["commands"] == [] and selected.json()["pending"]
        assert (await client.post(STOP_READY_PATH, headers=DESKTOP)).json()["pending"]
        append_event(db_uri=store.db_uri, event=ev.SessionStarted(
            **hook_scope(store=store, agent=agent), data=ev.SessionStartedData(cwd="/work/wt"),
        ))
        worked(store=store, agent=agent, turns=1)
        ready = await client.post(STOP_READY_PATH, headers=DESKTOP)
        assert [(cmd["session_id"], cmd["how"]) for cmd in ready.json()["commands"]] == [(agent.session_id, "wrap_up")]


async def test_replay_of_stale_start_after_cancel_does_not_raise_another_ask(store):
    async with _client() as client:
        await coordinator(client, store, datetime.now(UTC))
        stale = _start(store.project_id)
        assert (await client.post(FACTORY_COORDINATOR_PATH, headers=START_HEADERS, json=stale)).status_code == 409
        assert (await answer(client, store, await card(client, store), "cancel")).status_code == 200
        assert (await client.post(FACTORY_COORDINATOR_PATH, headers=START_HEADERS, json=stale)).status_code == 409
        assert await card(client, store) is None


async def test_stop_now_retires_an_unfinished_replace_without_launching_its_old_note(store):
    async with _client() as client:
        agent = await coordinator(client, store, datetime.now(UTC))
        write_note(store=store, agent=agent, text="Note from yesterday", coordinator=True)
        append_event(db_uri=store.db_uri, event=ev.Compacted(**hook_scope(store=store, agent=agent),
                                                             data=ev.CompactedData(trigger="auto")))
        offered = await card(client, store)
        replace = await answer(client, store, offered, "replace")
        assert replace.status_code == 200 and replace.json()["commands"]
        await stop_now(client=client, agent=agent)
        restart = await card(client, store)
        assert (restart["kind"], restart["session_id"]) == ("coordinator_restart", agent.session_id)
        assert restart["ask_id"] != offered["ask_id"]
        assert restart["note"]["markdown"] == "Note from yesterday"
        assert (await answer(client, store, offered, "replace")).status_code == 409


async def test_reconcile_a_stopped_coordinator_from_an_older_store(store, monkeypatch):
    from cowork.factory import coordinator_lifecycle

    async with _client() as client:
        agent = await coordinator(client, store, datetime.now(UTC))
        write_note(store=store, agent=agent, text="Existing note", coordinator=True)
        # The previous sidecar wrote the native stop and note events before lifecycle cards existed.
        with monkeypatch.context() as prior:
            prior.setattr(coordinator_lifecycle, "observe_event", lambda **_: None)
            await stop_now(client=client, agent=agent)
        assert await card(client, store) is None
        check_thresholds(db_uri=store.db_uri)
        first = await card(client, store)
        check_thresholds(db_uri=store.db_uri)
        assert (first["kind"], first["note"]["markdown"]) == ("coordinator_restart", "Existing note")
        assert (await card(client, store))["ask_id"] == first["ask_id"]


async def test_stale_start_on_stopped_coordinator_without_note_cannot_offer_a_wrap_up(store):
    async with _client() as client:
        agent = await coordinator(client, store, datetime.now(UTC))
        await stop_now(client=client, agent=agent)
        assert await card(client, store) is None
        stale = await client.post(FACTORY_COORDINATOR_PATH, headers=START_HEADERS, json=_start(store.project_id))
        assert stale.status_code == 409
        with pytest.raises(CoordinatorChanged):
            propose_replacement(db_uri=store.db_uri, owner=OWNER, project_id=store.project_id, session_id=agent.session_id)
        assert await card(client, store) is None
