"""Only a confirmed replacement spawn transfers a project's coordinator and its mail."""

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from cowork.capability_tokens import SessionScope
from sqlmodel import select

from cowork.factory import coordinator_successors, events, library
from cowork.factory import work_item_lifecycle as lifecycle
from cowork.factory.contract import (
    FACTORY_COORDINATOR_LIFECYCLE_PATH, FACTORY_COORDINATOR_PATH, HOSTED_TAB_PATH, KNOWN_EXIT_HEADER, LAUNCH_FAILED_PATH,
    FACTORY_COORDINATOR_REPLACEMENT_HOLD_PATH, FACTORY_COORDINATOR_REPLACEMENTS_PATH, REPLACED_SESSION_HEADER, SESSION_END_PATH,
    SESSION_RESUME_CONFIRM_PATH, SESSION_RESUME_CONTINUATION_PATH, STOP_OBSERVATION_PATH, STOP_READY_PATH, WRAP_UP_TEXT,
)
from cowork.factory.coordinator_successors import replacement_reservation, successor_id
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.handoffs import StepDoneInput, step_done
from cowork.factory.launches import hosted_skill_runtime
from cowork.factory.coordinator_lifecycle import reconcile_stopped_coordinators
from cowork.factory.library import RESUMED_FROM_SHOWN_SUMMARY, write_resume_card
from cowork.factory.lifecycle_contracts import Confirmation
from cowork.factory.mail import read_mail
from cowork.factory.models import AskRow, FactoryEventRow, LibraryPageRow, PageVersionRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, start_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_codex_tab import CODEX_CONVERSATION, codex_check, codex_spawn, exit_tab
from tests.factory.test_coordinator import _start
from tests.factory.test_coordinator_notices import handoff_notice, lifecycle_notice, notices, started_item
from tests.factory.test_factory_mcp import launch as launch_agent
from tests.factory.test_hosted_tab_relaunch import Agent, exited, hook_scope, relaunch, seq_headers, spawn_body, spawned, started, worked
from tests.factory.test_launch_go import BEARER, DESKTOP, OWNER, START_HEADERS, _client, check, store  # noqa: F401
from tests.factory.test_session_resume import preview, write_note


#: The note the old coordinator writes for the Replace, which its successor starts from.
NOTE = "Handle the pending review"


@pytest.fixture
async def window(store, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    async with _client() as client:
        yield client


async def panel(client, store):
    response = await client.get(FACTORY_COORDINATOR_PATH, headers=BEARER, params={"project_id": store.project_id})
    assert response.status_code == 200, response.text
    return response.json()


async def accepted_replacement(client, store, *, codex=False):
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
                            markdown=NOTE)
    await record(events.TurnEnded(**scope, data=events.TurnEndedData(turn_index=2, reason="stop")))
    assert (await panel(client, store))["lifecycle"]["stage"] == "starting"
    starting, = [ask for ask in read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER).open_asks
                 if ask.ask_id == card["ask_id"]]
    assert (starting.coordinator_writing, starting.coordinator_starting, starting.replace_hold) == (False, True, None)
    listed = await client.get(FACTORY_COORDINATOR_REPLACEMENTS_PATH, headers=BEARER)
    assert listed.status_code == 200, listed.text
    # The list holds the owner's Replaces in every project, so pick this one's.
    ready, = [row for row in listed.json()["replacements"] if row["ask_id"] == card["ask_id"]]
    assert (ready["session_id"], ready["project_id"]) == (old_id, store.project_id)
    shown = await preview(client=client, session_id=old_id)
    assert shown.status_code == 200, shown.text
    body = {"revision": shown.json()["revision"], "replacement_ask_id": card["ask_id"], "target_session_id": old_id,
            "note_page_id": ready["page_id"], "note_version": ready["version"]}
    route = SESSION_RESUME_CONTINUATION_PATH.format(session_id=old_id)
    assert (await client.post(route, headers=START_HEADERS, json={**body, "replacement_ask_id": "obsolete"})).status_code == 409
    return body


async def post_review(client, body):
    path = SESSION_RESUME_CONTINUATION_PATH.format(session_id=body["target_session_id"])
    return await client.post(path, headers=START_HEADERS, json=body)


async def test_a_review_opened_while_the_old_process_ends_starts_the_replacement_after_it(window, store):
    body = await accepted_replacement(window, store)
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
    assert checked.json()["start_line"] == NOTE
    held = (await panel(client, store))["coordinator"]
    assert (held["session_id"], held["launch_mode"]) == (body["target_session_id"], None if codex else "own_login")
    pending = await post_review(client, body)
    # The same Replace's own launch holds the reservation, so a Retry waits rather than starting a second.
    assert (pending.status_code, pending.json()["detail"]) == (409, "replacement_pending")
    return Agent(session_id=new_id, launch_seq=checked.json()["launch_seq"], conversation=str(uuid4()))


async def assert_published(client, store, old_id, new_id):
    current = await panel(client, store)
    assert current["coordinator"]["session_id"] == new_id and current.get("lifecycle") is None
    source = current["coordinator"]["started_from"]
    with read_transaction(db_uri=store.db_uri) as session:
        page = session.exec(select(LibraryPageRow).where(LibraryPageRow.writer_session_id == old_id,
                                                         LibraryPageRow.kind == "resume")).one()
        versions = session.exec(select(PageVersionRow).where(PageVersionRow.page_id == page.page_id)).all()
    assert (source["page_id"], source["version"], source["writer_name"]) == (page.page_id, page.head_version, "coord-alpha")
    # Nobody read the note, so no version records it as the user's word.
    assert all(version.summary != RESUMED_FROM_SHOWN_SUMMARY for version in versions)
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
    body = await accepted_replacement(window, store)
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
    body = await accepted_replacement(window, store)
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
    body = await accepted_replacement(window, store)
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
    body = await accepted_replacement(window, store)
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
    body = await accepted_replacement(window, store, codex=True)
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
        assert again.json()["start_line"] == NOTE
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
        # A confirm never answers a Replace, so nothing there records an unread note as reviewed.
        assert (await client.post(confirm_path, headers=START_HEADERS, json={**body, "replacement_ask_id": "other"})).status_code == 422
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


def _resume_page(store, session_id: str) -> LibraryPageRow:
    with read_transaction(db_uri=store.db_uri) as session:
        return session.exec(select(LibraryPageRow).where(LibraryPageRow.writer_session_id == session_id,
                                                         LibraryPageRow.kind == "resume")).one()


def _replace_ask(store, ask_id: str) -> AskRow:
    with read_transaction(db_uri=store.db_uri) as session:
        return session.get(AskRow, ask_id)


@pytest.mark.parametrize("change", ["user_save", "older_version", "other_page"])
async def test_a_note_that_is_not_the_one_written_for_the_replace_starts_nothing_and_closes_it(window, store, change):
    body = await accepted_replacement(window, store)
    old_id = body["target_session_id"]
    page = _resume_page(store, old_id)
    if change == "user_save":
        await asyncio.to_thread(
            library.save_page_version, db_uri=store.db_uri, owner_user_id=OWNER, page_id=page.page_id,
            base_version=page.head_version, markdown="Edited in the window", summary=None, save_id=str(uuid4()),
        )
        # Desktop main sends the version the list names, which is now the user's.
        ready, = (await window.get(FACTORY_COORDINATOR_REPLACEMENTS_PATH, headers=BEARER)).json()["replacements"]
        assert ready["version"] == page.head_version + 1
        body = {**body, "note_version": ready["version"]}
    elif change == "older_version":
        body = {**body, "note_version": body["note_version"] - 1} if body["note_version"] > 1 else {**body, "note_version": 99}
    else:
        body = {**body, "note_page_id": "pg_" + "0" * 32}
    # Desktop main reads the preview again before each start, as after the user's save.
    shown = await preview(client=window, session_id=old_id)
    refused = await post_review(window, {**body, "revision": shown.json()["revision"]})
    assert (refused.status_code, refused.json()["detail"]) == (409, "note_changed")
    ask = _replace_ask(store, body["replacement_ask_id"])
    assert (ask.state, ask.launch_failure_reason) == ("withdrawn", "note_changed")
    kept = _resume_page(store, old_id)
    with read_transaction(db_uri=store.db_uri) as session:
        versions = session.exec(select(PageVersionRow).where(PageVersionRow.page_id == kept.page_id)).all()
    # The note stays as its last writer left it, and nothing records it as reviewed.
    assert kept.head_version == page.head_version + (change == "user_save")
    assert all(version.summary != RESUMED_FROM_SHOWN_SUMMARY for version in versions)
    # Desktop main ends the old process, and the Restart card opens once it has.
    reconcile_stopped_coordinators(db_uri=store.db_uri, now=datetime.now(UTC) + timedelta(hours=1))
    restart = (await panel(window, store))["lifecycle"]
    assert (restart["kind"], restart["replace_refused"]) == ("coordinator_restart", "note_changed")
    listed = await window.get(FACTORY_COORDINATOR_REPLACEMENTS_PATH, headers=BEARER)
    assert listed.json()["replacements"] == []


async def test_a_note_event_after_the_click_for_another_page_never_binds_a_head_written_before_it(window, store):
    """The stopped coordinator's resume page holds a version written before the click, and the only note event after
    the click names another page. The Replace reads as written, but the head isn't the note written for it."""
    body = await accepted_replacement(window, store)
    old_id = body["target_session_id"]
    with write_transaction(db_uri=store.db_uri) as session:
        ask = session.get(AskRow, body["replacement_ask_id"])
        written = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.session_id == old_id, FactoryEventRow.kind == "resume_card.written",
        )).one()
        ask.replace_start = {**ask.replace_start, "sent_seq": written.seq}
        session.add(ask)
    await asyncio.to_thread(append_event, db_uri=store.db_uri, event=events.ResumeCardWritten(
        user_id=OWNER, project_id=store.project_id, session_id=old_id, harness="claude_code", work_item_id=None,
        data=events.ResumeCardWrittenData(page_id="pg_" + "0" * 32, version=1),
    ))
    assert (await panel(window, store))["lifecycle"]["stage"] == "starting"
    shown = await preview(client=window, session_id=old_id)
    refused = await post_review(window, {**body, "revision": shown.json()["revision"]})
    assert (refused.status_code, refused.json()["detail"]) == (409, "note_changed")


@pytest.mark.parametrize("order", ["clock_stepped_back", "written_before_the_click"])
async def test_the_note_counts_as_written_for_the_replace_by_event_order_never_by_clock(window, store, order):
    """The note's ``resume_card.written`` event decides whether it came after the click, by the owner's seq. A clock
    that stepped back while the note was written stamps it before ``sent_at`` and still starts the successor. A note
    whose event came before the click starts nothing, whatever its stamps say."""
    body = await accepted_replacement(window, store)
    old_id = body["target_session_id"]
    page = _resume_page(store, old_id)
    with write_transaction(db_uri=store.db_uri) as session:
        ask = session.get(AskRow, body["replacement_ask_id"])
        written = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.session_id == old_id, FactoryEventRow.kind == "resume_card.written",
        )).one()
        if order == "clock_stepped_back":
            earlier = ask.sent_at - timedelta(hours=1)
            written.received_at = earlier
            session.get(PageVersionRow, (page.page_id, page.head_version)).created_at = earlier
            session.add(written)
        else:
            ask.replace_start = {**ask.replace_start, "sent_seq": written.seq}
            session.add(ask)
    shown = await preview(client=window, session_id=old_id)
    opened = await post_review(window, {**body, "revision": shown.json()["revision"]})
    if order == "clock_stepped_back":
        assert opened.status_code == 200, opened.text
    else:
        assert (opened.status_code, opened.json()["detail"]) == (409, "resume_changed")
        assert (await panel(window, store))["lifecycle"]["stage"] == "writing"
        listed = await window.get(FACTORY_COORDINATOR_REPLACEMENTS_PATH, headers=BEARER)
        assert listed.json()["replacements"] == []


async def test_a_start_line_from_the_window_never_replaces_the_note(window, store):
    body = await accepted_replacement(window, store)
    for extra in ({"start_line": "Something else"}, {"note_page_id": None}, {"note_version": None}):
        sent = {key: value for key, value in {**body, **extra}.items() if value is not None}
        assert (await post_review(window, sent)).status_code == 409
    assert _replace_ask(store, body["replacement_ask_id"]).state == "open"


async def test_a_held_start_shows_why_and_starts_again_only_on_its_own_answer(window, store):
    body = await accepted_replacement(window, store)
    scope = {"project_id": store.project_id, "session_id": body["target_session_id"], "ask_id": body["replacement_ask_id"]}
    warning = {"code": "codex_folder_trust_unknown", "level": "warning"}

    async def lifecycle(action, **extra):
        return await window.post(FACTORY_COORDINATOR_LIFECYCLE_PATH, headers=START_HEADERS, json={**scope, "action": action, **extra})

    async def hold(**held):
        return await window.post(FACTORY_COORDINATOR_REPLACEMENT_HOLD_PATH, headers=START_HEADERS, json={**scope, "hold": held})

    assert (await hold(code="checks", checks=[warning])).status_code == 204
    held = (await panel(window, store))["lifecycle"]
    assert (held["stage"], held["hold"]) == ("held", {"code": "checks", "go": None, "reason": None, "checks": [warning]})
    # The Inbox row reads the same hold from the snapshot's open ask.
    row, = [ask for ask in read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER).open_asks if ask.ask_id == held["ask_id"]]
    assert row.model_dump(mode="json")["replace_hold"] == held["hold"] and not (row.coordinator_writing or row.coordinator_starting)
    assert (await window.get(FACTORY_COORDINATOR_REPLACEMENTS_PATH, headers=BEARER)).json()["replacements"] == []
    # A second report keeps the first reason, and Retry can't skip a warning nobody accepted.
    assert (await hold(code="spawn_failed")).status_code == 204
    assert (await panel(window, store))["lifecycle"]["hold"]["code"] == "checks"
    assert (await lifecycle("retry")).status_code == 409
    accepted = {"acknowledged_warnings": [warning], "skill_warning_revision": "rev-2",
                "codex_checkouts": [{"path": "~/src/app", "base_ref": "main", "include_copy": False}]}
    assert (await lifecycle("accept", accepted=accepted)).status_code == 200
    ready, = (await window.get(FACTORY_COORDINATOR_REPLACEMENTS_PATH, headers=BEARER)).json()["replacements"]
    assert ready["accepted"] == accepted
    assert (await panel(window, store))["lifecycle"]["stage"] == "starting"
    assert (await hold(code="go_refused", go="mindshub_cost_records_pending")).status_code == 204
    assert (await lifecycle("accept", accepted=accepted)).status_code == 409
    assert (await lifecycle("retry")).status_code == 200
    ready, = (await window.get(FACTORY_COORDINATOR_REPLACEMENTS_PATH, headers=BEARER)).json()["replacements"]
    # Retry starts again from the same page and version, with what the click accepted.
    assert (ready["page_id"], ready["version"], ready["accepted"]) == (body["note_page_id"], body["note_version"], accepted)
    assert (await lifecycle("retry")).status_code == 200
    # A failed launch keeps its reason, for the row's line, and a reason that is no code is refused.
    assert (await hold(code="launch_failed", reason="spawn_failed")).status_code == 204
    assert (await panel(window, store))["lifecycle"]["hold"] == {"code": "launch_failed", "go": None, "reason": "spawn_failed", "checks": []}
    assert (await lifecycle("retry")).status_code == 200
    assert (await hold(code="launch_failed", reason="Claude isn't signed in")).status_code == 422


@pytest.mark.parametrize("accepted", [
    {"acknowledged_warnings": [{"code": "cli_missing", "level": "refusal"}]},
    {"acknowledged_warnings": [{"code": "x", "level": "warning", "detail": {"text": "y" * 5000}}]},
    {"acknowledged_warnings": [{"code": "x", "level": "warning", "extra": 1}]},
    {"codex_checkouts": [{"path": "relative/app"}]},
    {"codex_checkouts": [{"path": "/work/../etc"}]},
])
async def test_a_replace_accepts_only_warnings_it_could_have_shown(window, store, accepted):
    opening = await window.post(FACTORY_COORDINATOR_LIFECYCLE_PATH, headers=START_HEADERS, json={
        "project_id": store.project_id, "session_id": str(uuid4()), "ask_id": "x", "action": "replace", "accepted": accepted,
    })
    assert opening.status_code == 422
