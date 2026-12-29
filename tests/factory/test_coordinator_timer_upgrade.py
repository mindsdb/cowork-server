"""An upgrade retires old coordinator timer offers before the first Inbox or history read."""

from dataclasses import replace
from datetime import UTC, datetime

import pytest
from alembic import command

from cowork.factory import events as ev
from cowork.factory.connection_rules import migration_engine
from cowork.factory.contract import STOP_OBSERVATION_PATH, WRAP_UP_TEXT
from cowork.factory.coordinator_lifecycle import propose_replacement
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event
from cowork.factory.lineage import factory_alembic_config, run_factory_migrations
from cowork.factory.schemas import AnswerHistoryQuery
from cowork.factory.snapshot import read_answer_history, read_factory_state
from tests.factory.test_coordinator_lifecycle import answer, card, coordinator
from tests.factory.test_hosted_tab_relaunch import hook_scope
from tests.factory.test_launch_go import DESKTOP, OWNER, _client, store  # noqa: F401
from tests.factory.test_session_resume import write_note


def _old_store(store, ask_id):
    """Put a real lifecycle opening and its row in the format stored before the timer was retired."""
    engine = migration_engine(db_uri=store.db_uri)
    try:
        with engine.begin() as db:
            config = factory_alembic_config()
            config.attributes["connection"] = db
            # Pin the timer revision's parent so the next upgrade replays retirement even after newer revisions land.
            command.downgrade(config, "c31b48d256a9@b452265957dc")
            db.exec_driver_sql("""
                UPDATE factory_events SET data = json_set(data, '$.proposal.replace_reason', 'four_hours')
                WHERE seq = (SELECT opened_seq FROM asks WHERE ask_id = ?)
            """, (ask_id,))
            db.exec_driver_sql("""
                UPDATE asks SET proposal = json_set(proposal, '$.replace_reason', 'four_hours') WHERE ask_id = ?
            """, (ask_id,))
    finally:
        engine.dispose()


@pytest.mark.parametrize("stage", ["offer", "writing", "starting", "answered"])
async def test_upgrade_retires_only_unanswered_timer_offers(store, factory_home, monkeypatch, stage):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    async with _client() as client:
        agent = await coordinator(client, store, datetime.now(UTC))
        scope = dict(db_uri=store.db_uri, owner=OWNER, project_id=store.project_id, session_id=agent.session_id)
        ask_id = propose_replacement(**scope)
        opened = await card(client, store)
        if stage in ("writing", "starting"):
            accepted = await answer(client, store, opened, "replace")
            assert accepted.status_code == 200
            if stage == "starting":
                stop, = accepted.json()["commands"]
                for outcome in ("authorized", "dispatched"):
                    receipt = await client.post(STOP_OBSERVATION_PATH, headers=DESKTOP, json={
                        "session_id": agent.session_id, "attempt_id": stop["attempt_id"], "outcome": outcome,
                        "at": datetime.now(UTC).isoformat(),
                    })
                    assert receipt.status_code == 204, receipt.text
                hook = hook_scope(store=store, agent=agent)
                append_event(db_uri=store.db_uri, event=ev.TurnStarted(
                    **hook, data=ev.TurnStartedData(turn_index=2, opened_by="wrap_up", prompt=WRAP_UP_TEXT),
                ))
                write_note(store=store, agent=agent, text="Handoff", coordinator=True)
                append_event(db_uri=store.db_uri, event=ev.TurnEnded(**hook, data=ev.TurnEndedData(turn_index=2, reason="stop")))
        elif stage == "answered":
            assert (await answer(client, store, opened, "cancel")).status_code == 200
        _old_store(store, ask_id)

        run_factory_migrations(db_uri=store.db_uri)
        run_factory_migrations(db_uri=store.db_uri)
        snapshot = read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER)
        history = read_answer_history(db_uri=store.db_uri, owner_user_id=OWNER,
                                      query=AnswerHistoryQuery(session_id=agent.session_id))
        withdrawals = factory_home.rows(sql="""
            SELECT json_extract(data, '$.opened_seq') = (SELECT opened_seq FROM asks WHERE ask_id = ?)
            FROM factory_events WHERE kind = 'ask.withdrawn' AND json_extract(data, '$.ask_id') = ?
        """, parameters=(ask_id, ask_id))
        assert withdrawals == ([(1,)] if stage == "offer" else [])
        assert factory_home.rows(sql="""
            SELECT json_extract(data, '$.proposal.replace_reason')
            FROM factory_events WHERE seq = (SELECT opened_seq FROM asks WHERE ask_id = ?)
        """, parameters=(ask_id,)) == [("four_hours",)]
        if stage in ("writing", "starting"):
            pending, = (ask for ask in snapshot.open_asks if ask.ask_id == ask_id)
            assert pending.coordinator_writing == (stage == "writing")
            assert pending.proposal.replace_reason is None
            retained = await card(client, store)
            assert (retained["ask_id"], retained["stage"]) == (ask_id, stage)
            if stage == "starting":
                assert retained["note"]["markdown"] == "Handoff"
            assert ask_id not in {ask.ask_id for ask in history.asks}
        else:
            assert await card(client, store) is None
            assert ask_id not in {ask.ask_id for ask in snapshot.open_asks}
            closed, = (ask for ask in history.asks if ask.ask_id == ask_id)
            assert (closed.state, closed.decision) == (("withdrawn", None) if stage == "offer" else ("answered", "cancel"))
            assert closed.closed_at is not None and closed.proposal.replace_reason is None
            append_event(db_uri=store.db_uri, event=ev.Compacted(
                **hook_scope(store=store, agent=agent), data=ev.CompactedData(trigger="auto"),
            ))
            assert (await card(client, store))["ask_id"] != ask_id


async def test_upgrade_leaves_another_projects_compaction_offer_open(store, add_factory_project, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    other = replace(store, project_id=add_factory_project(name="beta"))
    async with _client() as client:
        timer_agent = await coordinator(client, store, datetime.now(UTC))
        timer_id = propose_replacement(db_uri=store.db_uri, owner=OWNER, project_id=store.project_id,
                                       session_id=timer_agent.session_id)
        compacted = await coordinator(client, other, datetime.now(UTC))
        append_event(db_uri=other.db_uri, event=ev.Compacted(
            **hook_scope(store=other, agent=compacted), data=ev.CompactedData(trigger="auto"),
        ))
        existing = await card(client, other)

        _old_store(store, timer_id)
        run_factory_migrations(db_uri=store.db_uri)

        assert await card(client, store) is None
        assert await card(client, other) == existing
        snapshot = read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER)
        pending, = (ask for ask in snapshot.open_asks if ask.kind == "coordinator_replace")
        assert (pending.ask_id, pending.session_id, pending.proposal.replace_reason) == (
            existing["ask_id"], compacted.session_id, "compacted",
        )
