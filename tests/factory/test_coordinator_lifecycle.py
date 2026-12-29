"""The same coordinator lifecycle ask survives duplicate signals, cancel and the window's Stop receipts."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock
from uuid import uuid4

import pytest
from sqlalchemy import event

from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.factory import events as ev
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import ask_from_row
from cowork.factory.claude_hook_adapter import store_hook_with_permissions
from cowork.factory.claude_permission_asks import ClaudePermissions, HookWait
from cowork.factory.contract import (
    FACTORY_COORDINATOR_LIFECYCLE_PATH, FACTORY_COORDINATOR_PATH, STOP_NOW_PATH, STOP_OBSERVATION_PATH, STOP_READY_PATH, WRAP_UP_TEXT,
)
from cowork.factory.coordinator_lifecycle import (
    CoordinatorChanged, _due_restarts, _open_card, current_launch, propose_replacement, reconcile_stopped_coordinators,
)
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event
from cowork.factory.hook_inputs import HOOK_INPUT
from cowork.factory.hooks import ReceivedHook
from cowork.factory.models import AskRow, FactorySessionRow
from cowork.factory.records_delete import delete_all_records
from cowork.factory.snapshot import read_factory_state
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_coordinator import _start
from tests.factory.test_hosted_tab_relaunch import (
    Agent, exited, hook_scope, relaunch, spawned, started, state_of, stop_now, worked,
)
from tests.factory.test_launch_go import (  # noqa: F401
    BEARER, DESKTOP, HARNESS_VERSION, OWNER, START_HEADERS, _client, check, settle_processes, store,
)
from tests.factory.test_session_resume import write_note


@pytest.fixture(autouse=True)
def signed_in(monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)


async def coordinator(client, store, at, *, wait_for_prompt=True, harness_version=HARNESS_VERSION):
    opened = await client.post(FACTORY_COORDINATOR_PATH, headers=START_HEADERS, json=_start(store.project_id))
    assert opened.status_code == 201, opened.text
    session_id = str(uuid4())
    answer = await check(client, session_id=session_id, ask_id=opened.json()["proposal_ask_id"],
                         harness_version=harness_version)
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


@pytest.mark.parametrize("hours", [4, 5, 8])
async def test_elapsed_time_alone_never_opens_a_replace_card(store, hours):
    async with _client() as client:
        first = datetime.now(UTC)
        await coordinator(client, store, first)
        reconcile_stopped_coordinators(db_uri=store.db_uri, now=first + timedelta(hours=hours))
        assert await card(client, store) is None
        assert _lifecycle_cards(store) == []


async def test_an_aged_coordinator_still_offers_replace_after_compaction(store, monkeypatch):
    async with _client() as client:
        first = datetime.now(UTC)
        agent = await coordinator(client, store, first)
        write_note(store=store, agent=agent, text="Continue the project", coordinator=True)
        scope = hook_scope(store=store, agent=agent)
        # Advance both the hook's receipt time and the watcher's and cancel action's wall clock.
        clock = Mock(wraps=datetime)
        monkeypatch.setattr("cowork.factory.event_stream.datetime", clock)
        monkeypatch.setattr("cowork.factory.coordinator_lifecycle.datetime", clock)

        async def compact(source_event_id):
            append_event(db_uri=store.db_uri, event=ev.Compacted(
                **scope, source_event_id=source_event_id, data=ev.CompactedData(trigger="manual"),
            ))
            panel = await card(client, store)
            assert (panel["kind"], panel["stage"], panel["session_id"]) == (
                "coordinator_replace", "offer", agent.session_id,
            )
            inbox, = read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER).open_asks
            assert (inbox.ask_id, inbox.session_id, inbox.kind) == (panel["ask_id"], agent.session_id, panel["kind"])
            assert (inbox.summary, inbox.proposal.replace_reason) == ("Replace the coordinator?", "compacted")
            assert inbox.proposal.replaces == agent.session_id
            return panel

        clock.now.return_value = first + timedelta(hours=5)
        first_card = await compact("first-compaction")
        assert (await answer(client, store, first_card, "cancel", headers=BEARER)).status_code == 403
        assert (await answer(client, store, first_card, "cancel")).status_code == 200
        assert (await answer(client, store, first_card, "cancel")).status_code == 200

        clock.now.return_value = first + timedelta(hours=8)
        reconcile_stopped_coordinators(db_uri=store.db_uri)
        assert await card(client, store) is None
        assert _lifecycle_cards(store) == []
        next_card = await compact("next-compaction")
        assert next_card["ask_id"] != first_card["ask_id"]
        duplicate = await compact("another-compaction-with-card-open")
        assert duplicate["ask_id"] == next_card["ask_id"]
        assert read_factory_state(db_uri=store.db_uri, owner_user_id="somebody-else").open_asks == []


def _lifecycle_cards(store) -> list[tuple[str, str | None]]:
    """Each open lifecycle card's kind and the reason its proposal gives for the offer, as the state route answers."""
    return [(ask.kind, ask.model_dump(mode="json")["proposal"]["replace_reason"] if ask.proposal else None)
            for ask in read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER).open_asks
            if ask.kind in ("coordinator_replace", "coordinator_restart")]


@pytest.mark.parametrize("reason", ["compacted", "second_start", "proposed"])
async def test_a_replace_card_says_why_it_was_offered_and_keeps_its_first_reason(store, reason):
    async with _client() as client:
        now = datetime.now(UTC)
        agent = await coordinator(client, store, now)
        if reason == "compacted":
            append_event(db_uri=store.db_uri, event=ev.Compacted(**hook_scope(store=store, agent=agent),
                                                                 data=ev.CompactedData(trigger="auto")))
        elif reason == "second_start":
            second = await client.post(FACTORY_COORDINATOR_PATH, headers=START_HEADERS, json=_start(store.project_id))
            assert second.status_code == 409, second.text
        else:
            propose_replacement(db_uri=store.db_uri, owner=OWNER, project_id=store.project_id, session_id=agent.session_id)
        assert _lifecycle_cards(store) == [("coordinator_replace", reason)]
        # Every later signal finds the open card and leaves its reason as it was.
        reconcile_stopped_coordinators(db_uri=store.db_uri, now=now)
        append_event(db_uri=store.db_uri, event=ev.Compacted(**hook_scope(store=store, agent=agent),
                                                             data=ev.CompactedData(trigger="manual")))
        propose_replacement(db_uri=store.db_uri, owner=OWNER, project_id=store.project_id, session_id=agent.session_id)
        assert _lifecycle_cards(store) == [("coordinator_replace", reason)]


async def test_a_restart_card_gives_no_replace_reason(store):
    async with _client() as client:
        agent = await coordinator(client, store, datetime.now(UTC))
        write_note(store=store, agent=agent, text="Resume here", coordinator=True)
        await stop_now(client=client, agent=agent)
        assert _lifecycle_cards(store) == [("coordinator_restart", None)]


async def test_a_proposal_that_replaces_nothing_keeps_its_shape(store):
    """Only a Replace card says why it was offered, so the coordinator's start card stores and answers no
    ``replace_reason`` key."""
    async with _client() as client:
        opened = await client.post(FACTORY_COORDINATOR_PATH, headers=START_HEADERS, json=_start(store.project_id))
        assert opened.status_code == 201, opened.text
        with read_transaction(db_uri=store.db_uri) as db:
            start = db.get(AskRow, opened.json()["proposal_ask_id"])
        assert "replace_reason" not in start.proposal
        assert "replace_reason" not in ask_from_row(row=start).model_dump(mode="json")["proposal"]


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
        assert (ready["ask_id"], ready["stage"], ready["note"]["markdown"]) == (opened["ask_id"], "starting", "New handoff")
        [review] = read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER).open_asks
        assert not review.coordinator_writing
        append_event(db_uri=store.db_uri, event=ev.TurnStarted(
            **scope, data=ev.TurnStartedData(turn_index=3, opened_by="user"),
        ))
        assert await card(client, store) is None
        assert (await answer(client, store, opened, "replace")).status_code == 409


async def _restore(client, store, agent):
    """Quit Cowork and open it again: the coordinator comes back idle on its conversation, with no turn since.
    Returns the agent on its new launch."""
    await exited(client=client, agent=agent, quitting=True)
    restored = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
    assert restored.status_code == 200, restored.text
    agent = replace(agent, launch_seq=restored.json()["launch_seq"])
    await spawned(client=client, agent=agent, seq=agent.launch_seq)
    started(store=store, agent=agent)
    assert state_of(store=store, session_id=agent.session_id) == "idle"
    return agent


async def test_replace_on_a_restored_coordinator_names_its_conversation_and_no_turn_and_its_note_finishes_it(store):
    async with _client() as client:
        agent = await coordinator(client, store, datetime.now(UTC))
        append_event(db_uri=store.db_uri, event=ev.Compacted(**hook_scope(store=store, agent=agent),
                                                             data=ev.CompactedData(trigger="auto")))
        opened = await card(client, store)
        await _restore(client, store, agent)
        assert (await card(client, store))["ask_id"] == opened["ask_id"]
        selected = await answer(client, store, opened, "replace")
        assert selected.status_code == 200, selected.text
        command, = selected.json()["commands"]
        # No turn ran since the restore, so the text's command names the conversation alone. Desktop main types it
        # into the idle tab on that (cowork's src/main/factory/agent-stop.ts).
        assert (command["how"], command["turn_index"], command["harness_session_id"]) == ("wrap_up", None, agent.conversation)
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
        assert (ready["ask_id"], ready["stage"], ready["note"]["markdown"]) == (opened["ask_id"], "starting", "New handoff")


async def test_a_quit_during_a_replace_asks_the_restored_coordinator_for_its_note_again(store):
    """A quit cuts the wrap-up off, but the user's Replace stands: the restored coordinator gets the request once
    it can take one, its note starts the successor, and a second quit and restore does the same, once."""
    async with _client() as client:
        agent = await coordinator(client, store, datetime.now(UTC))
        append_event(db_uri=store.db_uri, event=ev.Compacted(**hook_scope(store=store, agent=agent),
                                                             data=ev.CompactedData(trigger="auto")))
        opened = await card(client, store)
        selected = await answer(client, store, opened, "replace")
        assert selected.status_code == 200 and selected.json()["commands"]
        assert state_of(store=store, session_id=agent.session_id) == "stopping"
        for _ in range(2):
            agent = await _restore(client, store, agent)
            writing = await card(client, store)
            assert (writing["ask_id"], writing["stage"]) == (opened["ask_id"], "writing")
            ready = await client.post(STOP_READY_PATH, headers=DESKTOP)
            command, = ready.json()["commands"]
            assert (command["how"], command["harness_session_id"]) == ("wrap_up", agent.conversation)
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
        write_note(store=store, agent=agent, text="After the quit", coordinator=True)
        append_event(db_uri=store.db_uri, event=ev.TurnEnded(**scope, data=ev.TurnEndedData(turn_index=2, reason="stop")))
        done = await card(client, store)
        assert (done["ask_id"], done["stage"], done["note"]["markdown"]) == (opened["ask_id"], "starting", "After the quit")
        # Only one wrap-up ever ran: the restores claimed the same request again rather than adding one.
        assert (await client.post(STOP_READY_PATH, headers=DESKTOP)).json()["commands"] == []


async def test_a_quit_while_the_coordinator_writes_its_note_asks_the_restored_one_again(store):
    """The wrap-up turn ran when Cowork quit: the restored coordinator gets the request again, and its note starts
    the successor."""
    async with _client() as client:
        agent = await coordinator(client, store, datetime.now(UTC))
        append_event(db_uri=store.db_uri, event=ev.Compacted(**hook_scope(store=store, agent=agent),
                                                             data=ev.CompactedData(trigger="auto")))
        opened = await card(client, store)
        selected = await answer(client, store, opened, "replace")
        for restored in (False, True):
            command, = selected.json()["commands"] if not restored else (await client.post(STOP_READY_PATH, headers=DESKTOP)).json()["commands"]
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
            if not restored:
                agent = await _restore(client, store, agent)
                assert (await card(client, store))["stage"] == "writing"
        write_note(store=store, agent=agent, text="After the quit", coordinator=True)
        append_event(db_uri=store.db_uri, event=ev.TurnEnded(**scope, data=ev.TurnEndedData(turn_index=2, reason="stop")))
        done = await card(client, store)
        assert (done["ask_id"], done["stage"], done["note"]["markdown"]) == (opened["ask_id"], "starting", "After the quit")


async def test_a_stop_now_during_a_restored_replace_cancels_it(store):
    async with _client() as client:
        agent = await coordinator(client, store, datetime.now(UTC))
        append_event(db_uri=store.db_uri, event=ev.Compacted(**hook_scope(store=store, agent=agent),
                                                             data=ev.CompactedData(trigger="auto")))
        opened = await card(client, store)
        assert (await answer(client, store, opened, "replace")).status_code == 200
        await _restore(client, store, agent)
        stopped = await client.post(STOP_NOW_PATH, headers=DESKTOP, json={"session_id": agent.session_id})
        assert stopped.status_code == 200, stopped.text
        assert await card(client, store) is None
        assert _closed(store, opened["ask_id"])[0] == "withdrawn"


class _CoordinatorHooks:
    """The coordinator's tab on Claude Code 2.1.337, whose hooks reach the hook adapter and its permission asks."""

    def __init__(self, store, agent) -> None:
        self.store = store
        self.agent = agent
        self.permissions = ClaudePermissions(store.db_uri)
        self.capability = CapabilityRecord(purpose="hooks", session_id=agent.session_id, scope=SessionScope(
            db_uri=store.db_uri, user_id=OWNER, project_id=store.project_id, work_item_id=None, harness="claude_code",
            flow_agent="coordinator", launch_mode="own_login", launch_seq=agent.launch_seq,
        ))

    def send(self, kind: str, **fields) -> HookWait | None:
        _, wait = store_hook_with_permissions(ReceivedHook(
            capability=self.capability, received_at=datetime.now(UTC), payload=HOOK_INPUT.validate_python(
                {"session_id": self.agent.conversation, "hook_event_name": kind, "cwd": "/work/wt", **fields},
            ),
        ), permissions=self.permissions)
        return wait

    def allowed(self, *, prompt_id: str, command: str) -> None:
        """A Bash prompt the Inbox allows: the held hook gets the allow, and the tool runs."""
        wait = self.send("PermissionRequest", prompt_id=prompt_id, tool_name="Bash", tool_input={"command": command})
        assert wait is not None
        ask, = [ask for ask in read_factory_state(db_uri=self.store.db_uri, owner_user_id=OWNER).open_asks
                if ask.kind == "permission"]
        assert (ask.work_item_id, ask.session_id, ask.grant.command, ask.answerable_in) == (
            None, self.agent.session_id, command, ["inbox", "tab"],
        )
        get_ask_broker(db_uri=self.store.db_uri).answer(ask_id=ask.ask_id, body={"decision": "allow_once"})
        decided = wait.response.result(timeout=1)
        assert decided is not None and decided.body()["hookSpecificOutput"]["decision"] == {"behavior": "allow"}
        self.send("PostToolUse", prompt_id=prompt_id, tool_name="Bash", tool_use_id=f"tool-{prompt_id}",
                  tool_input={"command": command}, tool_response={"stdout": ""})


async def test_the_coordinators_permission_before_and_during_an_accepted_replace_is_answered_in_the_inbox(store):
    async with _client() as client:
        agent = await coordinator(client, store, datetime.now(UTC), harness_version="2.1.337")
        hooks = _CoordinatorHooks(store, agent)
        hooks.send("UserPromptSubmit", prompt="Check the build", prompt_id="p2")
        append_event(db_uri=store.db_uri, event=ev.Compacted(**hook_scope(store=store, agent=agent),
                                                             data=ev.CompactedData(trigger="auto")))
        offered = await card(client, store)
        assert (offered["kind"], offered["stage"]) == ("coordinator_replace", "offer")
        hooks.allowed(prompt_id="p2", command="make test")
        hooks.send("Stop", prompt_id="p2", last_assistant_message="Built")
        selected = await answer(client, store, offered, "replace")
        assert selected.status_code == 200, selected.text
        command, = selected.json()["commands"]
        for outcome in ("authorized", "dispatched"):
            receipt = await client.post(STOP_OBSERVATION_PATH, headers=DESKTOP, json={
                "session_id": agent.session_id, "attempt_id": command["attempt_id"], "outcome": outcome,
                "at": datetime.now(UTC).isoformat(),
            })
            assert receipt.status_code == 204, receipt.text
        hooks.send("UserPromptSubmit", prompt=WRAP_UP_TEXT, prompt_id="p3")
        assert (await card(client, store))["stage"] == "writing"
        # The wrap-up asks to run a command before it writes its note.
        hooks.allowed(prompt_id="p3", command="git status")
        assert (await card(client, store))["stage"] == "writing"
        write_note(store=store, agent=agent, text="Hand off the build", coordinator=True)
        hooks.send("Stop", prompt_id="p3", last_assistant_message="Wrote the note")
        ready = await card(client, store)
        assert (ready["ask_id"], ready["stage"], ready["note"]["markdown"]) == (
            offered["ask_id"], "starting", "Hand off the build",
        )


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


async def test_deleting_records_does_not_offer_to_replace_a_live_coordinator(store):
    async with _client() as client:
        first = datetime.now(UTC)
        agent = await coordinator(client, store, first)
        delete_all_records(db_uri=store.db_uri, user_id=OWNER)
        append_event(db_uri=store.db_uri, event=ev.SessionStarted(
            **hook_scope(store=store, agent=agent), data=ev.SessionStartedData(cwd="/work/wt"),
        ))
        reconcile_stopped_coordinators(db_uri=store.db_uri, now=first + timedelta(hours=8))
        assert await card(client, store) is None


@pytest.mark.sqlite_only
async def test_restart_check_uses_the_stopped_coordinator_index(store):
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
            assert list(_due_restarts(session)) == []
        finally:
            event.remove(connection, "before_cursor_execute", capture)
        # The idle path reads no event timestamps or per-agent rows after this indexed query.
        [(statement, parameters)] = statements
        plan = connection.exec_driver_sql("EXPLAIN QUERY PLAN " + statement, parameters).all()
        assert any("USING INDEX ix_factory_stopped_coordinators" in step for *_, step in plan), plan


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
        first = datetime.now(UTC)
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
        reconcile_stopped_coordinators(db_uri=store.db_uri, now=first + timedelta(hours=4))
        assert await card(client, store) is None


async def test_the_restart_card_waits_for_the_process_and_the_real_end_leaves_a_resume(store):
    """Desktop main ends the process as a relaunch does, so its exit receipt says quitting, and then settles it."""
    async with _client() as client:
        agent = await coordinator(client, store, datetime.now(UTC))
        write_note(store=store, agent=agent, text="Resume here", coordinator=True)
        stopped = await client.post(STOP_NOW_PATH, headers=DESKTOP, json={"session_id": agent.session_id})
        assert (state_of(store=store, session_id=agent.session_id), await card(client, store)) == ("stopping", None)
        reconcile_stopped_coordinators(db_uri=store.db_uri)
        assert await card(client, store) is None
        await exited(client=client, agent=agent, quitting=True, exit_code=None)
        assert (state_of(store=store, session_id=agent.session_id), await card(client, store)) == ("stopping", None)
        await settle_processes(client=client, batch=stopped.json())
        assert state_of(store=store, session_id=agent.session_id) == "stopped"
        assert (await card(client, store))["kind"] == "coordinator_restart"
        resumed = await relaunch(client=client, session_id=agent.session_id, intent="resume", seq=agent.launch_seq)
        assert resumed.status_code == 200, resumed.text
        assert state_of(store=store, session_id=agent.session_id) == "starting"


def _closed(store, ask_id: str) -> tuple[str, str | None, str | None, datetime | None]:
    with read_transaction(db_uri=store.db_uri) as db:
        row = db.get(AskRow, ask_id)
    return row.state, row.decision, row.answered_in, row.closed_at


async def test_leave_it_stopped_closes_the_restart_card_until_the_next_stop(store):
    async with _client() as client:
        agent = await coordinator(client, store, datetime.now(UTC))
        write_note(store=store, agent=agent, text="Resume here", coordinator=True)
        await stop_now(client=client, agent=agent)
        offered = await card(client, store)
        assert offered["kind"] == "coordinator_restart"
        assert (await answer(client, store, offered, "cancel", headers=BEARER)).status_code == 403
        left = await answer(client, store, offered, "cancel")
        assert left.status_code == 200, left.text
        assert (left.json()["commands"], left.json()["pending"]) == ([], False)
        closed = _closed(store, offered["ask_id"])
        assert closed[:3] == ("answered", "cancel", "inbox")
        # A second click finds the card closed as it asked, and changes nothing.
        assert (await answer(client, store, offered, "cancel")).status_code == 200
        assert _closed(store, offered["ask_id"]) == closed
        # The periodic check, a later event of the same stop and a stale Start find the same stop, so none offers
        # Restart again.
        reconcile_stopped_coordinators(db_uri=store.db_uri)
        write_note(store=store, agent=agent, text="A later note", coordinator=True)
        stale = await client.post(FACTORY_COORDINATOR_PATH, headers=START_HEADERS, json=_start(store.project_id))
        assert stale.status_code == 409, stale.text
        assert await card(client, store) is None
        assert _lifecycle_cards(store) == []
        # The person types in its terminal, and a later Stop offers Restart again.
        scope = hook_scope(store=store, agent=agent)
        append_event(db_uri=store.db_uri, event=ev.TurnStarted(
            **scope, data=ev.TurnStartedData(turn_index=2, opened_by="user"),
        ))
        append_event(db_uri=store.db_uri, event=ev.TurnEnded(**scope, data=ev.TurnEndedData(turn_index=2, reason="stop")))
        await stop_now(client=client, agent=agent)
        again = await card(client, store)
        assert (again["kind"], again["note"]["markdown"]) == ("coordinator_restart", "A later note")
        assert again["ask_id"] != offered["ask_id"]


@pytest.mark.parametrize("left", [False, True], ids=["card-open", "left-stopped"])
async def test_a_resumes_trust_prompt_keeps_the_restart_offer_of_the_stop_it_came_from(store, left):
    async with _client() as client:
        agent = await coordinator(client, store, datetime.now(UTC))
        write_note(store=store, agent=agent, text="Resume here", coordinator=True)
        await stop_now(client=client, agent=agent)
        offered = await card(client, store)
        if left:
            assert (await answer(client, store, offered, "cancel")).status_code == 200
        await exited(client=client, agent=agent, quitting=True)
        relaunched = await relaunch(client=client, session_id=agent.session_id, intent="resume", seq=agent.launch_seq,
                                    prompt_follows=True)
        assert relaunched.status_code == 200, relaunched.text
        back = replace(agent, launch_seq=relaunched.json()["launch_seq"])
        await spawned(client=client, agent=back, pid=4343)
        append_event(db_uri=store.db_uri, event=ev.SessionTrustPending(
            **{**hook_scope(store=store, agent=back), "source": "agent_view"},
        ))
        assert (await _coordinator_read(client, store))[0] == "waiting_on_trust"
        started(store=store, agent=back)
        assert (await _coordinator_read(client, store))[0] == "stopped"
        kept = await card(client, store)
        assert (kept and kept["ask_id"]) == (None if left else offered["ask_id"])


async def _coordinator_read(client, store) -> tuple[str, bool]:
    """The coordinator's state and ``left_stopped``, as the panel's read answers them."""
    answer = await client.get(FACTORY_COORDINATOR_PATH, params={"project_id": store.project_id}, headers=BEARER)
    assert answer.status_code == 200, answer.text
    running = answer.json()["coordinator"]
    return running["state"], running["left_stopped"]


async def test_the_read_says_a_coordinator_was_left_stopped_until_its_next_stop(store):
    async with _client() as client:
        agent = await coordinator(client, store, datetime.now(UTC), wait_for_prompt=False)
        assert await _coordinator_read(client, store) == ("starting", False)
        append_event(db_uri=store.db_uri, event=ev.SessionStarted(
            **hook_scope(store=store, agent=agent), at=datetime.now(UTC), data=ev.SessionStartedData(cwd="/work/wt"),
        ))
        worked(store=store, agent=agent, turns=1)
        assert await _coordinator_read(client, store) == ("idle", False)
        write_note(store=store, agent=agent, text="Resume here", coordinator=True)
        await stop_now(client=client, agent=agent)
        # A stop whose Restart card is still open was not left stopped.
        offered = await card(client, store)
        assert offered["kind"] == "coordinator_restart"
        assert await _coordinator_read(client, store) == ("stopped", False)
        typed_at = datetime.now(UTC)
        assert (await answer(client, store, offered, "cancel")).status_code == 200
        assert await _coordinator_read(client, store) == ("stopped", True)
        # The person typed in its terminal just before the click, and the turn's hook arrives after it, so the
        # coordinator runs again with a state_since before the Leave it stopped.
        scope = hook_scope(store=store, agent=agent)
        append_event(db_uri=store.db_uri, event=ev.TurnStarted(
            **scope, at=typed_at, data=ev.TurnStartedData(turn_index=2, opened_by="user"),
        ))
        assert await _coordinator_read(client, store) == ("working", False)
        append_event(db_uri=store.db_uri, event=ev.TurnEnded(**scope, data=ev.TurnEndedData(turn_index=2, reason="stop")))
        assert await _coordinator_read(client, store) == ("idle", False)
        # A later stop starts after the earlier Leave it stopped, so it reads as not left stopped, its Restart card
        # open or closed.
        await stop_now(client=client, agent=agent)
        again = await card(client, store)
        assert await _coordinator_read(client, store) == ("stopped", False)
        with write_transaction(db_uri=store.db_uri) as db:
            db.get(AskRow, again["ask_id"]).state = "withdrawn"
        assert await _coordinator_read(client, store) == ("stopped", False)


async def test_the_read_of_a_coordinator_with_no_row_is_not_left_stopped(store):
    """The panel answers from the launch alone when the store lacks the coordinator's row."""
    async with _client() as client:
        agent = await coordinator(client, store, datetime.now(UTC), wait_for_prompt=False)
        with write_transaction(db_uri=store.db_uri) as db:
            db.delete(db.get(FactorySessionRow, agent.session_id))
        assert await _coordinator_read(client, store) == ("starting", False)


async def test_the_start_box_resumes_a_coordinator_left_stopped(store):
    async with _client() as client:
        agent = await coordinator(client, store, datetime.now(UTC))
        write_note(store=store, agent=agent, text="Resume here", coordinator=True)
        await stop_now(client=client, agent=agent)
        assert (await answer(client, store, await card(client, store), "cancel")).status_code == 200
        # The Start box resumes a Stopped coordinator on its own conversation, with no card.
        resumed = await relaunch(client=client, session_id=agent.session_id, intent="resume", seq=agent.launch_seq)
        assert resumed.status_code == 200, resumed.text
    assert state_of(store=store, session_id=agent.session_id) == "starting"


async def test_compaction_offers_replace_after_a_coordinator_left_stopped_runs_again(store):
    async with _client() as client:
        agent = await coordinator(client, store, datetime.now(UTC))
        write_note(store=store, agent=agent, text="Resume here", coordinator=True)
        await stop_now(client=client, agent=agent)
        assert (await answer(client, store, await card(client, store), "cancel")).status_code == 200
        scope = hook_scope(store=store, agent=agent)
        append_event(db_uri=store.db_uri, event=ev.TurnStarted(
            **scope, data=ev.TurnStartedData(turn_index=2, opened_by="user"),
        ))
        append_event(db_uri=store.db_uri, event=ev.Compacted(**scope, data=ev.CompactedData(trigger="auto")))
        assert _lifecycle_cards(store) == [("coordinator_replace", "compacted")]


async def test_leave_it_stopped_answers_only_a_stopped_coordinators_card(store):
    """A Restart card answers one stop. Once its coordinator runs again, Leave it stopped on it is refused, as
    Restart is, and the card stays as it was."""
    async with _client() as client:
        agent = await coordinator(client, store, datetime.now(UTC))
        with write_transaction(db_uri=store.db_uri) as db:
            launch = current_launch(session=db, owner=OWNER, project_id=store.project_id)
            ask_id = _open_card(db, launch, "coordinator_restart", datetime.now(UTC), None).ask_id
        running = {"ask_id": ask_id, "session_id": agent.session_id}
        refused = await answer(client, store, running, "cancel")
        assert (refused.status_code, refused.json()) == (409, {"detail": "coordinator_changed"})
        assert _closed(store, ask_id)[:2] == ("open", None)
        # Replace never answers a Restart card.
        assert (await answer(client, store, running, "replace")).status_code == 409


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
        reconcile_stopped_coordinators(db_uri=store.db_uri)
        first = await card(client, store)
        reconcile_stopped_coordinators(db_uri=store.db_uri)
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
