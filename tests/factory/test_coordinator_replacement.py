"""Only a confirmed replacement spawn transfers a project's coordinator and its mail."""

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from cowork.capability_tokens import SessionScope
from cowork.factory import coordinator_successors, events
from cowork.factory import work_item_lifecycle as lifecycle
from cowork.factory.contract import (
    FACTORY_COORDINATOR_LIFECYCLE_PATH, FACTORY_COORDINATOR_PATH, HOSTED_TAB_PATH, KNOWN_EXIT_HEADER, LAUNCH_FAILED_PATH,
    REPLACED_SESSION_HEADER, SESSION_END_PATH, SESSION_RESUME_CONFIRM_PATH, SESSION_RESUME_CONTINUATION_PATH,
    STOP_OBSERVATION_PATH, STOP_READY_PATH, WRAP_UP_TEXT,
)
from cowork.factory.coordinator_successors import replacement_reservation, successor_id
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.handoffs import StepDoneInput, step_done
from cowork.factory.launches import hosted_skill_runtime
from cowork.factory.library import write_resume_card
from cowork.factory.lifecycle_contracts import Confirmation
from cowork.factory.mail import read_mail
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, start_work_item
from cowork.factory.write_path import read_transaction
from tests.factory.test_codex_tab import CODEX_CONVERSATION, codex_check, codex_spawn, exit_tab
from tests.factory.test_coordinator import _start
from tests.factory.test_coordinator_notices import handoff_notice, lifecycle_notice, notices, started_item
from tests.factory.test_factory_mcp import launch as launch_agent
from tests.factory.test_hosted_tab_relaunch import Agent, exited, hook_scope, relaunch, seq_headers, spawn_body, spawned, started, worked
from tests.factory.test_launch_go import BEARER, DESKTOP, OWNER, START_HEADERS, _client, check, store  # noqa: F401
from tests.factory.test_session_resume import preview, write_note


@pytest.fixture
async def window(store, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    async with _client() as client:
        yield client


async def panel(client, store):
    response = await client.get(FACTORY_COORDINATOR_PATH, headers=BEARER, params={"project_id": store.project_id})
    assert response.status_code == 200, response.text
    return response.json()


async def reviewed_replacement(client, store, *, codex=False):
    pick = {"pick": {"harness": "codex_tab", "model": "gpt-5.5", "effort": "high", "ultracode": False}} if codex else {}
    opening = await client.post(FACTORY_COORDINATOR_PATH, headers=START_HEADERS, json=_start(store.project_id, **pick))
    assert opening.status_code == 201, opening.text
    old_id = str(uuid4())
    go_check = codex_check if codex else check
    launch = await go_check(client, session_id=old_id, ask_id=opening.json()["proposal_ask_id"])
    assert launch.status_code == 200, launch.text
    old = Agent(session_id=old_id, launch_seq=launch.json()["launch_seq"], conversation=CODEX_CONVERSATION if codex else str(uuid4()))
    put = await client.put(HOSTED_TAB_PATH.format(session_id=old_id), headers=seq_headers(seq=old.launch_seq),
                           json=codex_spawn() if codex else spawn_body(agent=old))
    assert put.status_code == 204, put.text
    scope = hook_scope(store=store, agent=old)
    if codex:
        scope["harness"] = "codex_tab"

    async def record(event):
        await asyncio.to_thread(append_event, db_uri=store.db_uri, event=event)

    await record(events.SessionStarted(**scope, data=events.SessionStartedData(cwd="/work/wt")))
    await record(events.TurnStarted(**scope, data=events.TurnStartedData(turn_index=1, opened_by="user")))
    await record(events.TurnEnded(**scope, data=events.TurnEndedData(turn_index=1, reason="stop")))
    await record(events.Compacted(**scope, data=events.CompactedData(trigger="manual")))
    card = (await panel(client, store))["lifecycle"]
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
    await record(events.TurnStarted(**scope, data=events.TurnStartedData(turn_index=2, opened_by="wrap_up", prompt=WRAP_UP_TEXT)))
    await asyncio.to_thread(write_resume_card, db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id,
                            work_item_id=None, session_id=old_id, flow_agent="coordinator", harness=scope["harness"],
                            markdown="Handle the pending review")
    await record(events.TurnEnded(**scope, data=events.TurnEndedData(turn_index=2, reason="stop")))
    assert (await panel(client, store))["lifecycle"]["stage"] == "review"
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
    return body


async def post_review(client, body):
    path = SESSION_RESUME_CONTINUATION_PATH.format(session_id=body["target_session_id"])
    return await client.post(path, headers=START_HEADERS, json=body)


async def test_a_review_opened_while_the_old_process_ends_starts_the_replacement_after_it(window, store):
    body = await reviewed_replacement(window, store)
    old = (await panel(window, store))["coordinator"]
    assert old["state"] == "stopping"
    agent = Agent(session_id=old["session_id"], launch_seq=old["launch_seq"], conversation="")
    await exited(client=window, agent=agent, quitting=True)
    opened = await post_review(window, body)
    assert opened.status_code == 200, opened.text


async def reserve(client, store, body, *, codex=False, trust_step=False):
    opened = await post_review(client, body)
    assert opened.status_code == 200, opened.text
    new_id = str(uuid4())
    check_go = codex_check if codex else check
    checked = await check_go(client, session_id=new_id, ask_id=opened.json()["ask_id"],
                             **({"trust_step": True} if trust_step else {}))
    assert checked.status_code == 200, checked.text
    assert checked.json()["start_line"] == body["start_line"]
    held = (await panel(client, store))["coordinator"]
    assert (held["session_id"], held["launch_mode"]) == (body["target_session_id"], None if codex else "own_login")
    assert (await post_review(client, body)).status_code == 409
    return Agent(session_id=new_id, launch_seq=checked.json()["launch_seq"], conversation=str(uuid4()))


async def assert_published(client, store, old_id, new_id):
    current = await panel(client, store)
    assert current["coordinator"]["session_id"] == new_id and current.get("lifecycle") is None
    assert current["coordinator"]["launch_mode"] == (None if current["coordinator"]["harness"] == "codex_tab" else "own_login")
    with read_transaction(db_uri=store.db_uri) as session:
        assert successor_id(session=session, owner=OWNER, project_id=store.project_id, session_id=old_id) == new_id
        assert not replacement_reservation(session=session, owner=OWNER, project_id=store.project_id)
    journal = events_after(db_uri=store.db_uri, after=0)
    change = next(event for event in journal if event.session_id == new_id and event.kind == "session.launching")
    assert (change.data["continues"], change.data["replaces"], change.data["attempt"]) == (old_id, old_id, 1)
    assert sum(e.kind == "session.ended" and e.session_id == old_id for e in journal) == 1


@pytest.mark.parametrize("before_success", ["none", "spawn_failed", "early_exit", "early_quit", "known_exit", "lost"])
async def test_only_a_confirmed_spawn_takes_the_coordinators_name_and_address(window, store, monkeypatch, before_success):
    body = await reviewed_replacement(window, store)
    old_id = body["target_session_id"]
    old_pin = hosted_skill_runtime().snapshots / old_id
    assert old_pin.is_dir()
    if before_success != "none":
        failed = await reserve(window, store, body)
        path = HOSTED_TAB_PATH.format(session_id=failed.session_id)
        headers = seq_headers(seq=failed.launch_seq)
        spawn = spawn_body(agent=failed)
        snapshot = hosted_skill_runtime().snapshots / failed.session_id
        assert snapshot.is_dir()
        if before_success == "known_exit":
            headers[KNOWN_EXIT_HEADER] = json.dumps({"pid": spawn["pid"], "quitting": False, "exit_code": 1})
            for _ in range(2):
                ack = await window.put(path, headers=headers, json=spawn)
                assert (ack.status_code, ack.json()["detail"]) == (404, "launch_ended")
        if before_success in {"known_exit", "early_exit", "early_quit"}:
            await exited(client=window, agent=failed, quitting=before_success == "early_quit", exit_code=1)
            assert not snapshot.exists()
            # An older cancellation may have committed and left its snapshot on disk.
            snapshot.mkdir()
        if before_success == "lost":
            with monkeypatch.context() as clock:
                clock.setattr(coordinator_successors, "REPLACEMENT_RESERVATION_TIMEOUT", timedelta(0))
                assert (await post_review(window, body)).status_code == 200
            late = await window.put(path, headers=headers, json=spawn)
            assert late.status_code == 404
        else:
            result = await window.post(LAUNCH_FAILED_PATH.format(session_id=failed.session_id), headers=DESKTOP,
                                       json={"reason": "spawn_failed"})
            assert result.status_code == 204, result.text
        assert not snapshot.exists()
        assert failed.session_id not in {row.session_id for row in read_factory_state(db_uri=store.db_uri).sessions}
        assert (await panel(window, store))["coordinator"]["session_id"] == old_id

    new = await reserve(window, store, body)
    assert old_pin.is_dir()
    spawn = spawn_body(agent=new)
    # A lost acknowledgement is still owed when desktop already observed this successfully registered child exit.
    for extra in ({}, {KNOWN_EXIT_HEADER: json.dumps({"pid": spawn["pid"], "quitting": True, "exit_code": None})}):
        receipt = await window.put(HOSTED_TAB_PATH.format(session_id=new.session_id), headers=seq_headers(seq=new.launch_seq) | extra,
                                   json=spawn)
        assert receipt.status_code == 204 and receipt.headers[REPLACED_SESSION_HEADER] == old_id
        assert not old_pin.exists()
        assert (hosted_skill_runtime().snapshots / new.session_id).is_dir()
    await assert_published(window, store, old_id, new.session_id)


def hand_off(store) -> tuple[str, str, str]:
    """A Build agent's hand-off to Review on a new work item, and the notice it leaves, addressed to no one yet."""
    built = create_work_item(db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id,
                             item=WorkItemCreate(title="Add retry to the sync job", work_kind="docs"))
    agent = SessionScope(db_uri=store.db_uri, user_id=OWNER, project_id=store.project_id, work_item_id=built.id,
                         harness="claude_code", flow_agent="build", launch_mode="own_login")
    seq = launch_agent(agent, "build-session", "build-agent").row.seq
    start_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=built.id, session_id="build-session",
                    flow_step="build", launch_id="build-agent", start_line="Read the work item")
    step_done(session_id="build-session", scope=replace(agent, launch_seq=seq),
              args=StepDoneInput(summary="Built it", next="review"))
    return handoff_notice("", name="build-agent", item_id=built.id, step="Build", stop="next: Review")


def close(store) -> tuple[str, str, str]:
    """A work item closed as Done, and the notice it leaves, addressed to no one yet."""
    closed = started_item(store.db_uri, store.project_id)
    assert lifecycle.transition(db_uri=store.db_uri, owner=OWNER, ids=[closed.id], action="done",
                                choice=Confirmation()).closed
    return lifecycle_notice("", closed.id, "closed: Done")


def to(session_id: str, *sent: tuple[str, str, str]) -> list[tuple[str, str, str]]:
    return [(session_id, subject, body) for _, subject, body in sent]


async def test_a_replacement_reads_the_notices_its_predecessor_never_read(window, store):
    body = await reviewed_replacement(window, store)
    old_id = body["target_session_id"]
    closed = close(store)
    new = await reserve(window, store, body)
    handed = hand_off(store)
    assert notices(store.db_uri) == to(old_id, closed, handed)

    receipt = await window.put(HOSTED_TAB_PATH.format(session_id=new.session_id), headers=seq_headers(seq=new.launch_seq),
                               json=spawn_body(agent=new))
    assert receipt.status_code == 204 and receipt.headers[REPLACED_SESSION_HEADER] == old_id
    # The successor keeps the project's pages, so it reads both, with the receipt that names its predecessor.
    coordinator = SessionScope(db_uri=store.db_uri, user_id=OWNER, project_id=store.project_id, work_item_id=None,
                               harness="claude_code", flow_agent="coordinator", launch_mode="own_login",
                               launch_seq=new.launch_seq)
    unread = read_mail(scope=coordinator, session_id=new.session_id, unread_only=True, notices_only=True)
    assert sorted(view["subject"] for view in unread) == sorted([closed[1], handed[1], "replaced"])
    assert {to_session for to_session, _, _ in notices(store.db_uri)} == {new.session_id}


async def test_a_notice_never_goes_to_a_successor_that_waits_for_its_spawn(window, store):
    body = await reviewed_replacement(window, store)
    old_id = body["target_session_id"]
    new = await reserve(window, store, body)
    ended = await window.post(SESSION_END_PATH.format(session_id=old_id), headers=DESKTOP, json={"ask_ids": []})
    assert ended.status_code == 204, ended.text
    # With no coordinator open, the notice goes to the predecessor, the last coordinator that started.
    closed = close(store)
    assert notices(store.db_uri) == to(old_id, closed)
    late = await window.put(HOSTED_TAB_PATH.format(session_id=new.session_id), headers=seq_headers(seq=new.launch_seq),
                            json=spawn_body(agent=new))
    assert late.status_code == 404
    assert notices(store.db_uri) == to(old_id, closed)


async def test_fresh_start_recovers_an_expired_reservation_after_ending_its_predecessor(window, store, monkeypatch):
    body = await reviewed_replacement(window, store)
    abandoned = await reserve(window, store, body)
    end = await window.post(SESSION_END_PATH.format(session_id=body["target_session_id"]), headers=DESKTOP, json={"ask_ids": []})
    assert end.status_code == 204, end.text
    with monkeypatch.context() as clock:
        clock.setattr(coordinator_successors, "REPLACEMENT_RESERVATION_TIMEOUT", timedelta(0))
        fresh = await window.post(FACTORY_COORDINATOR_PATH, headers=START_HEADERS, json=_start(store.project_id))
        assert fresh.status_code == 201, fresh.text
        fresh_id = str(uuid4())
        accepted = await check(window, session_id=fresh_id, ask_id=fresh.json()["proposal_ask_id"])
    assert accepted.status_code == 200, accepted.text
    late = await window.put(HOSTED_TAB_PATH.format(session_id=abandoned.session_id), headers=seq_headers(seq=abandoned.launch_seq),
                            json=spawn_body(agent=abandoned))
    assert late.status_code == 404
    assert (await panel(window, store))["coordinator"]["session_id"] == fresh_id
    assert not (hosted_skill_runtime().snapshots / abandoned.session_id).exists()


@pytest.mark.parametrize("next_action", ["start_again", "reopen_review", "trust_in_place"])
async def test_codex_trust_reaches_a_real_agent_before_replacing_the_incumbent(window, store, next_action):
    body = await reviewed_replacement(window, store, codex=True)
    old_id = body["target_session_id"]
    new = await reserve(window, store, body, codex=True, trust_step=next_action != "trust_in_place")
    path = HOSTED_TAB_PATH.format(session_id=new.session_id)
    trust = await window.put(path, headers=seq_headers(seq=new.launch_seq), json={**codex_spawn(), "trust_step": True})
    assert trust.status_code == 204 and REPLACED_SESSION_HEADER not in trust.headers
    existing = await post_review(window, body)
    assert existing.status_code == 200 and existing.json()["trust_session_id"] == new.session_id
    assert (await post_review(window, {**body, "start_line": "Changed"})).status_code == 409
    await exit_tab(window, session_id=new.session_id, seq=new.launch_seq, quitting=False, exit_code=0)
    assert (await panel(window, store))["coordinator"]["session_id"] == old_id
    assert new.session_id not in {row.session_id for row in read_factory_state(db_uri=store.db_uri).sessions}

    if next_action == "reopen_review":
        # A window that lost the stopped trust tab can repeat the review. Its old tab can no longer relaunch.
        cancelled = new
        new = await reserve(window, store, body, codex=True)
        late = await relaunch(client=window, session_id=cancelled.session_id, intent="start_again", seq=cancelled.launch_seq)
        assert late.status_code in (404, 409)
        seq = new.launch_seq
    else:
        again = await relaunch(client=window, session_id=new.session_id, intent="start_again", seq=new.launch_seq)
        assert again.status_code == 200, again.text
        assert again.json()["start_line"] == body["start_line"]
        seq = again.json()["launch_seq"]
    assert (await panel(window, store))["coordinator"]["session_id"] == old_id
    receipt = await window.put(HOSTED_TAB_PATH.format(session_id=new.session_id), headers=seq_headers(seq=seq), json=codex_spawn())
    assert receipt.status_code == 204 and receipt.headers[REPLACED_SESSION_HEADER] == old_id
    await assert_published(window, store, old_id, new.session_id)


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
