"""Only a confirmed replacement spawn transfers a project's coordinator and its mail."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from cowork.factory import events
from cowork.factory.contract import (
    FACTORY_COORDINATOR_LIFECYCLE_PATH, FACTORY_COORDINATOR_PATH, HOSTED_TAB_PATH, LAUNCH_FAILED_PATH, REPLACED_SESSION_HEADER, SESSION_RESUME_CONFIRM_PATH,
    SESSION_RESUME_CONTINUATION_PATH, STOP_OBSERVATION_PATH, STOP_READY_PATH, WRAP_UP_TEXT,
)
from cowork.factory.coordinator_successors import replacement_is_pending, successor_id
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.write_path import read_transaction
from tests.factory.test_coordinator import _start
from tests.factory.test_hosted_tab_relaunch import Agent, exited, hook_scope, seq_headers, spawn_body, spawned, started, worked
from tests.factory.test_launch_go import BEARER, DESKTOP, OWNER, START_HEADERS, _client, check, store  # noqa: F401
from tests.factory.test_session_resume import preview, write_note


@pytest.mark.parametrize("first_result", ["spawned", "spawn_failed", "exit_before_registration", "lost_before_registration"])
async def test_only_a_confirmed_spawn_takes_the_coordinators_name_and_address(store, monkeypatch, first_result):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    async with _client() as client:
        async def panel():
            response = await client.get(FACTORY_COORDINATOR_PATH, headers=BEARER, params={"project_id": store.project_id})
            assert response.status_code == 200, response.text
            return response.json()

        opening = await client.post(FACTORY_COORDINATOR_PATH, headers=START_HEADERS, json=_start(store.project_id))
        old_id = str(uuid4())
        launch = await check(client, session_id=old_id, ask_id=opening.json()["proposal_ask_id"])
        old = Agent(session_id=old_id, launch_seq=launch.json()["launch_seq"], conversation=str(uuid4()))
        await spawned(client=client, agent=old)
        started(store=store, agent=old)
        worked(store=store, agent=old, turns=1)
        scope = hook_scope(store=store, agent=old)
        append_event(db_uri=store.db_uri, event=events.Compacted(**scope, data=events.CompactedData(trigger="manual")))
        card = (await panel())["lifecycle"]
        answer = await client.post(FACTORY_COORDINATOR_LIFECYCLE_PATH, headers=START_HEADERS, json={
            "ask_id": card["ask_id"], "session_id": old_id, "project_id": store.project_id, "action": "replace",
        })
        assert answer.status_code == 200, answer.text
        commands = answer.json()["commands"] or (await client.post(STOP_READY_PATH, headers=DESKTOP)).json()["commands"]
        command, = commands
        for outcome in ("authorized", "dispatched"):
            receipt = await client.post(STOP_OBSERVATION_PATH, headers=DESKTOP, json={
                "session_id": old_id, "attempt_id": command["attempt_id"], "outcome": outcome, "at": datetime.now(UTC).isoformat(),
            })
            assert receipt.status_code == 204, receipt.text
        append_event(db_uri=store.db_uri, event=events.TurnStarted(**scope, data=events.TurnStartedData(
            turn_index=2, opened_by="wrap_up", prompt=WRAP_UP_TEXT,
        )))
        write_note(store=store, agent=old, coordinator=True, text="Handle the pending review")
        append_event(db_uri=store.db_uri, event=events.TurnEnded(**scope, data=events.TurnEndedData(turn_index=2, reason="stop")))
        assert (await panel())["lifecycle"]["stage"] == "review"
        shown = await preview(client=client, session_id=old_id)
        assert shown.status_code == 200, shown.text
        confirmed = await client.post(SESSION_RESUME_CONFIRM_PATH.format(session_id=old_id), headers=START_HEADERS, json={
            "revision": shown.json()["revision"], "replacement_ask_id": card["ask_id"],
            "edits": [{"session_id": old_id, "markdown": "Reviewed note"}],
        })
        assert confirmed.status_code == 200, confirmed.text
        body = {"revision": confirmed.json()["revision"], "replacement_ask_id": card["ask_id"],
                "target_session_id": old_id, "start_line": "Reviewed note. Start with the failing test."}
        route = SESSION_RESUME_CONTINUATION_PATH.format(session_id=old_id)
        assert (await client.post(route, headers=START_HEADERS, json={**body, "replacement_ask_id": "obsolete"})).status_code == 409

        for result in ([first_result, "spawned"] if first_result != "spawned" else ["spawned"]):
            opened = await client.post(route, headers=START_HEADERS, json=body)
            assert opened.status_code == 200, opened.text
            new_id = str(uuid4())
            checked = await check(client, session_id=new_id, ask_id=opened.json()["ask_id"])
            assert checked.status_code == 200, checked.text
            assert checked.json()["start_line"] == body["start_line"]
            new = Agent(session_id=new_id, launch_seq=checked.json()["launch_seq"], conversation=str(uuid4()))
            assert (await panel())["coordinator"]["session_id"] == old_id
            assert (await client.post(route, headers=START_HEADERS, json=body)).status_code == 409
            if result == "spawn_failed":
                failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=new_id), headers=DESKTOP, json={"reason": "spawn_failed"})
                assert failed.status_code == 204, failed.text
            elif result == "exit_before_registration":
                await exited(client=client, agent=new, quitting=False, exit_code=1)
            elif result == "lost_before_registration":
                from cowork.factory import coordinator_successors

                # Let the full desktop preparation budget elapse with no spawn, exit or failure receipt. The
                # explicit retry recovers this exact opening. Registration of its old process can never switch.
                with monkeypatch.context() as clock:
                    clock.setattr(coordinator_successors, "REPLACEMENT_RESERVATION_TIMEOUT", timedelta(0))
                    retry = await client.post(route, headers=START_HEADERS, json=body)
                assert retry.status_code == 200, retry.text
                late = await client.put(HOSTED_TAB_PATH.format(session_id=new_id), headers=seq_headers(seq=new.launch_seq),
                                        json=spawn_body(agent=new))
                assert late.status_code == 404, late.text
                assert (await panel())["coordinator"]["session_id"] == old_id
            else:
                for _ in range(2):
                    receipt = await client.put(HOSTED_TAB_PATH.format(session_id=new_id), headers=seq_headers(seq=new.launch_seq),
                                               json=spawn_body(agent=new))
                    assert receipt.status_code == 204, receipt.text
                    assert receipt.headers[REPLACED_SESSION_HEADER] == old_id
        assert (await panel())["coordinator"]["session_id"] == new_id
        assert (await panel()).get("lifecycle") is None
        with read_transaction(db_uri=store.db_uri) as session:
            assert successor_id(session=session, owner=OWNER, project_id=store.project_id, session_id=old_id) == new_id
            assert not replacement_is_pending(session=session, owner=OWNER, project_id=store.project_id,
                                              predecessor=old_id, ask_id=card["ask_id"])
        journal = events_after(db_uri=store.db_uri, after=0)
        change = next(event for event in journal if event.session_id == new_id and event.kind == "session.launching")
        assert (change.data["continues"], change.data["replaces"], change.data["attempt"]) == (old_id, old_id, 1)
        assert sum(e.kind == "session.ended" and e.session_id == old_id for e in journal) == 1


async def test_a_restart_with_a_question_binds_the_same_sessions_receipt_to_the_question(store, monkeypatch):
    from cowork.factory.contract import SESSION_RESUME_RECEIPT_PATH
    from tests.factory.test_hosted_tab_relaunch import stop_now

    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    async with _client() as client:
        initial = await client.post(FACTORY_COORDINATOR_PATH, headers=START_HEADERS, json=_start(store.project_id))
        agent_id = str(uuid4())
        launch = await check(client, session_id=agent_id, ask_id=initial.json()["proposal_ask_id"])
        agent = Agent(session_id=agent_id, launch_seq=launch.json()["launch_seq"], conversation=str(uuid4()))
        await spawned(client=client, agent=agent)
        started(store=store, agent=agent)
        worked(store=store, agent=agent, turns=1)
        write_note(store=store, agent=agent, coordinator=True, text="Waiting for review")
        await stop_now(client=client, agent=agent)
        shown = await preview(client=client, session_id=agent_id)
        confirm_path = SESSION_RESUME_CONFIRM_PATH.format(session_id=agent_id)
        question = "Which review is pending?"
        body = {"revision": shown.json()["revision"], "coordinator_prompt": question}
        assert (await client.post(confirm_path, headers=START_HEADERS, json={**body, "replacement_ask_id": "other"})).status_code == 409
        result = await client.post(confirm_path, headers=START_HEADERS, json=body)
        assert result.status_code == 200, result.text
        native = append_event(db_uri=store.db_uri, event=events.TurnStarted(
            **hook_scope(store=store, agent=agent), data=events.TurnStartedData(turn_index=2, opened_by="user", prompt=question),
        ))
        receipt = await client.post(SESSION_RESUME_RECEIPT_PATH.format(session_id=agent_id), headers=START_HEADERS, json={
            "turn_seq": native.row.seq, "launch_seq": agent.launch_seq,
        })
        assert receipt.status_code == 204, receipt.text
        panel = (await client.get(FACTORY_COORDINATOR_PATH, headers=BEARER, params={"project_id": store.project_id})).json()
        assert panel["coordinator"]["session_id"] == agent_id and panel.get("lifecycle") is None
