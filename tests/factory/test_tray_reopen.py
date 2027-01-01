"""A tray send to an ended writer waits, Proposed, for the user's go to reopen that writer, through the real app.

The writer is a Claude Code agent that End agent ended. Its send's notes leave the tray, and its ``writer_reopen``
ask shows on the send's Sent row alone. Resolve, Back to tray and Send to the coordinator each take the send out of
Proposed and withdraw that ask. A missing transcript turns Reopen off for each send then waiting, until that send's
go. The window's Reopen records the go, and desktop main's reopen uses it once: a Claude Code writer and a Codex tab
take the notes as their first prompt, whose read that prompt records. A reopened launch that ends before that read
moves the send to Needs attention.
"""

import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from cowork import app_secret
from cowork.factory import events as ev
from cowork.factory.contract import (
    FACTORY_LIBRARY_THREADS_PATH,
    FACTORY_SIGNED_IN_HEADER,
    FACTORY_WORK_ITEMS_PATH,
    STOP_NOW_PATH,
    FACTORY_TRAY_COORDINATOR_PATH,
    FACTORY_TRAY_NOTES_PATH,
    FACTORY_TRAY_REOPEN_PATH,
    FACTORY_TRAY_RESOLVE_PATH,
    FACTORY_TRAY_SEND_PATH,
    FACTORY_TRAY_SENDS_PATH,
    FACTORY_TRAY_TAKE_BACK_PATH,
    HOSTED_TAB_PATH,
    HOSTED_TAB_REOPEN_PATH,
    SESSION_END_PATH,
    SESSION_RESUME_MISSING_TRANSCRIPT_PATH,
    SESSION_RESUME_PATH,
)
from cowork.factory.codex_hook_adapter import store_hook
from cowork.factory.codex_hook_inputs import CODEX_HOOK_INPUT
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.hooks import ReceivedHook
from cowork.factory.library import get_page, write_page
from cowork.factory.models import AskRow, FactoryHostedTab, FactorySessionRow, LibraryTraySendRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.tray_reopen import REOPEN_WITHDRAW_REASON, reopen_go_recorded, reopen_pending
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_codex_tab import CODEX_CONVERSATION, codex_launched, codex_spawn, exit_tab, telemetry_started
from tests.factory.test_hosted_tab_relaunch import (
    Agent, exited, launched, relaunch, seq_headers, spawned, started, stop_now,
)
from tests.factory.test_launch_go import (  # noqa: F401
    DESKTOP, HANDOFF, HARNESS_VERSION, OWNER, START_HEADERS, Store, _client, launches_of, store,
)
from tests.factory.tray_setup import FIRST, hook, hook_capability, note_body, set_state, spawn

#: Desktop main's headers on a tray write: its secret, and the window's proof and signed-in assertion.
TRAY = {**DESKTOP, app_secret.WINDOW_PROOF_HEADER: HANDOFF.window_proof, FACTORY_SIGNED_IN_HEADER: "1"}


@pytest.fixture(autouse=True)
def signed_in(monkeypatch):
    from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR

    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)


async def ended_writer(*, client: httpx.AsyncClient, store: Store) -> tuple[Agent, str]:
    """A Start work agent that wrote a Library page and that End agent then ended; the agent and its page."""
    agent = await launched(client=client, store=store)
    page = write_page(
        db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id, session_id=agent.session_id,
        flow_agent="start_work", harness="claude_code", work_item_id=store.work_item_id, kind="findings",
        title="Clock test", markdown=FIRST, base_version=None,
    )
    ended = await client.post(SESSION_END_PATH.format(session_id=agent.session_id), headers=DESKTOP)
    assert ended.status_code == 204, ended.text
    await exited(client=client, agent=agent, quitting=False, exit_code=None)
    assert _row(store=store, session_id=agent.session_id).projection["state"] == "done"
    return agent, page.page_id


async def add_note(*, client: httpx.AsyncClient, page_id: str) -> dict:
    page = await client.get(f"/api/v1/factory/library/pages/{page_id}", headers=TRAY)
    assert page.status_code == 200, page.text
    body = note_body(page_id=page_id, version=page.json()["version"])
    body["anchor"]["block_line"] = page.json()["body_markdown"].splitlines().index(body["anchor"]["quote"]) + 1
    added = await client.post(FACTORY_TRAY_NOTES_PATH, json=body, headers=TRAY)
    assert added.status_code == 201, added.text
    return added.json()


async def send_notes(*, client: httpx.AsyncClient, page_id: str, notes: list[dict]) -> httpx.Response:
    return await client.post(FACTORY_TRAY_SEND_PATH, headers=TRAY, json={
        "page_id": page_id, "to": "writer",
        "notes": [{"note_id": note["note_id"], "resolved_version": note["anchor"]["version"],
                   "line": note["anchor"]["block_line"], "number": number}
                  for number, note in enumerate(notes, start=1)],
    })


async def proposed_send(*, client: httpx.AsyncClient, store: Store) -> tuple[Agent, str, dict]:
    agent, page_id = await ended_writer(client=client, store=store)
    note = await add_note(client=client, page_id=page_id)
    answer = await send_notes(client=client, page_id=page_id, notes=[note])
    assert answer.status_code == 200, answer.text
    return agent, page_id, answer.json()


async def tray_note_ids(*, client: httpx.AsyncClient, page_id: str) -> list[str]:
    listed = await client.get(FACTORY_TRAY_NOTES_PATH, params={"page_id": page_id}, headers=TRAY)
    assert listed.status_code == 200, listed.text
    return [note["note_id"] for note in listed.json()["notes"]]


async def listed_sends(*, client: httpx.AsyncClient, page_id: str, open_only: bool = False) -> list[dict]:
    listed = await client.get(FACTORY_TRAY_SENDS_PATH, params={"page_id": page_id, "open": open_only}, headers=TRAY)
    assert listed.status_code == 200, listed.text
    return listed.json()["sends"]


def _row(*, store: Store, session_id: str) -> FactorySessionRow:
    with read_transaction(db_uri=store.db_uri) as db:
        return db.get(FactorySessionRow, session_id)


def _ask(*, store: Store, ask_id: str) -> AskRow:
    with read_transaction(db_uri=store.db_uri) as db:
        return db.get(AskRow, ask_id)


def _send(*, store: Store, send_id: str) -> LibraryTraySendRow:
    with read_transaction(db_uri=store.db_uri) as db:
        return db.get(LibraryTraySendRow, send_id)


def use_go(*, store: Store, ask_id: str) -> None:
    """A used go with no new launch, for the refusal that needs that state."""
    with write_transaction(db_uri=store.db_uri) as db:
        ask = db.get(AskRow, ask_id)
        now = datetime.now(UTC)
        ask.state, ask.decision, ask.go_by, ask.go_recorded_at, ask.go_used_at = "answered", "reopen", "click", now, now
        db.add(ask)


def record_go(*, store: Store, ask_id: str) -> None:
    """The user's go recorded and not yet used, as a Reopen recorded it before the send's Reopen turned off."""
    with write_transaction(db_uri=store.db_uri) as db:
        ask = db.get(AskRow, ask_id)
        ask.state, ask.decision, ask.go_by, ask.go_recorded_at = "answered", "reopen", "click", datetime.now(UTC)
        db.add(ask)


@pytest.mark.parametrize("at_rest,quitting,cleanup_delayed", [
    (False, False, False), (False, True, True), (True, False, False),
], ids=["closed-tab", "quit-receipt-and-late-cleanup", "at-rest"])
async def test_closed_claude_writer_answers_on_its_passage(
    store, monkeypatch, at_rest, quitting, cleanup_delayed,
):
    """The close lists a writer that a wakeup will start again, and the user stops it. It lists no writer at rest, and
    ends that one itself after the toast. Either writer reopens for the note."""
    from cowork.coding.skill_layers import pinned_manifest
    from cowork.factory import work_item_lifecycle as lifecycle
    from cowork.factory.launches import hosted_skill_runtime
    from cowork.factory.lifecycle_receipt import read_receipt, stored_receipt
    from cowork.factory.models import FactoryWorkItemRow
    from cowork.factory.work_item_cleanup import CleanupResult
    from cowork.factory.work_item_close_ends import CLOSE_UNDO_GRACE
    from cowork.factory.work_items import get_work_item
    from tests.factory.test_work_item_lifecycle import sweep_after_the_toast

    async with _client() as client:
        agent = await launched(client=client, store=store)
        page = write_page(
            db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id, session_id=agent.session_id,
            flow_agent="start_work", harness="claude_code", work_item_id=store.work_item_id, kind="findings",
            title="Clock test", markdown=FIRST, base_version=None,
        )
        if not at_rest:
            with write_transaction(db_uri=store.db_uri) as db:
                row = db.get(FactorySessionRow, agent.session_id)
                row.projection = {**row.projection, "pending_wakeups": 1}
        url = f"{FACTORY_WORK_ITEMS_PATH}/{store.work_item_id}/done"
        checked = await client.post(url, headers=START_HEADERS, json={})
        assert checked.status_code == 200 and checked.json()["needs_confirm"] is not at_rest
        with monkeypatch.context() as patch:
            if cleanup_delayed:
                patch.setattr(lifecycle, "apply_item", lambda *, confirmed, **_: CleanupResult(status="held", remaining=confirmed))
            closed = checked if at_rest else await client.post(url, headers=START_HEADERS, json={
                "confirm": True, "confirmation_token": checked.json()["confirmation_token"],
            })
            assert closed.status_code == 200 and closed.json()["closed"]
            sweep_after_the_toast(store.db_uri, owner=OWNER)
        selected = {"session_id": agent.session_id, "close_work_item_id": store.work_item_id}
        if at_rest:
            with write_transaction(db_uri=store.db_uri) as db:
                item_row = db.get(FactoryWorkItemRow, store.work_item_id)
                receipt = read_receipt(stored=item_row.lifecycle_receipt)
                receipt.closed_at -= CLOSE_UNDO_GRACE
                item_row.lifecycle_receipt = stored_receipt(receipt=receipt)
            ended = await client.post(SESSION_END_PATH.format(session_id=agent.session_id), headers=DESKTOP, json={
                "close": {"work_item_id": store.work_item_id, "launch_seq": agent.launch_seq},
            })
            assert ended.status_code == 204, ended.text
        else:
            stopped = await client.post(STOP_NOW_PATH, headers=seq_headers(seq=agent.launch_seq), json=selected)
            assert stopped.status_code == 200, stopped.text
        assert _row(store=store, session_id=agent.session_id).projection["state"] == ("done" if at_rest else "stopped")
        await exited(client=client, agent=agent, quitting=quitting)

        snapshot = hosted_skill_runtime().snapshots / agent.session_id
        assert snapshot.exists() == cleanup_delayed
        added = await add_note(client=client, page_id=page.page_id)
        sent = await send_notes(client=client, page_id=page.page_id, notes=[added])
        assert sent.status_code == 200, sent.text
        answer = sent.json()
        assert answer["delivered"] == "proposed" and answer["reopen"]["off"] is None
        before = len(launches_of(store))
        refused = await reopen_writer(client=client, session_id=agent.session_id, seq=agent.launch_seq, send_id=answer["send_id"])
        assert refused.status_code == 409 and len(launches_of(store)) == before
        preview = await client.get(SESSION_RESUME_PATH.format(session_id=agent.session_id),
                                   params={"reopen": "true"}, headers=START_HEADERS)
        assert preview.status_code == 200 and preview.json()["agent"]["harness_session_id"] == agent.conversation
        if quitting:
            marked = await report_missing(client=client, session_id=agent.session_id, launch_seq=agent.launch_seq,
                                          conversation=agent.conversation)
            assert marked.status_code == 204, marked.text
            (row,) = await listed_sends(client=client, page_id=page.page_id)
            assert row["reopen"]["off"] == "transcript_missing"

        # Desktop checked the original transcript and now records the go for exactly this send.
        seq = await reopened_with_go(client=client, store=store, agent=agent, answer=answer)
        assert _row(store=store, session_id=agent.session_id).projection["state"] == "idle"
        assert len(launches_of(store)) == before + 1
        again = await reopen_writer(client=client, session_id=agent.session_id, seq=seq, send_id=answer["send_id"])
        assert again.status_code == 409 and len(launches_of(store)) == before + 1
        old_stop = await client.post(STOP_NOW_PATH, headers=seq_headers(seq=agent.launch_seq), json=selected)
        assert old_stop.status_code == 412
        lifecycle.retry_cleanup(db_uri=store.db_uri, owner=OWNER, work_item_id=store.work_item_id,
                                at=datetime.now(UTC) + CLOSE_UNDO_GRACE)
        bundle, _ = pinned_manifest(snapshot, launches_of(store)[-1].skill_bundle_digest)
        assert bundle.skills

        message = "".join(part["text"] for part in _send(store=store, send_id=answer["send_id"]).parts)
        capability = hook_capability(db_uri=store.db_uri, seq=seq, session_id=agent.session_id)
        hook(capability=capability, kind="UserPromptSubmit", prompt=message, prompt_id="clock", session_id=agent.conversation)
        hook(capability=capability, kind="Stop", last_assistant_message="The clock is UTC.", session_id=agent.conversation)
        threads = await client.get(FACTORY_LIBRARY_THREADS_PATH.format(page_id=page.page_id), headers=TRAY)
        assert threads.status_code == 200
        (thread,) = threads.json()
        assert thread["anchor"] == added["anchor"]
        reply = thread["entries"][-1]
        assert (reply["author"], reply["text"], reply["send_id"]) == (answer["agent_name"], "The clock is UTC.", answer["send_id"])
        item = get_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.work_item_id)
        closed_at = datetime.fromisoformat(closed.json()["results"][0]["finished_at"])
        assert (item.state, item.outcome, item.finished_at) == ("done", "accepted", closed_at)


async def test_a_send_to_an_ended_writer_waits_proposed_on_its_own_reopen_go(store):
    async with _client() as client:
        agent, page_id, answer = await proposed_send(client=client, store=store)
        reopen = answer["reopen"]
        assert (answer["delivered"], answer["reason"], answer["parts"], answer["session_id"]) == (
            "proposed", None, [], agent.session_id,
        )
        assert (reopen["go"], reopen["off"]) == ("open", None)
        # The notes left the tray with the send, which holds its message for the reopened writer.
        assert await tray_note_ids(client=client, page_id=page_id) == []
        stored = _send(store=store, send_id=answer["send_id"])
        assert (stored.state, stored.reason, stored.reopen_ask_id) == ("proposed", None, reopen["ask_id"])
        assert stored.parts and answer["send_id"] in "".join(part["text"] for part in stored.parts)
        for open_only in (False, True):
            (row,) = await listed_sends(client=client, page_id=page_id, open_only=open_only)
            assert (row["state"], row["reopen"]) == ("proposed", reopen)
        ask = _ask(store=store, ask_id=reopen["ask_id"])
        assert (ask.kind, ask.state, ask.session_id, ask.user_id) == ("writer_reopen", "open", agent.session_id, OWNER)
        # Only the send's Sent row shows the go: no Inbox list, and the ended agent stays Ended.
        assert reopen["ask_id"] not in {listed.ask_id for listed in read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER).open_asks}
        assert _row(store=store, session_id=agent.session_id).projection["state"] == "done"


@pytest.mark.parametrize(("path", "state", "in_tray"), [
    (FACTORY_TRAY_RESOLVE_PATH, "resolved", False),
    (FACTORY_TRAY_TAKE_BACK_PATH, "returned", True),
], ids=["resolve", "back-to-tray"])
async def test_resolve_and_back_to_tray_withdraw_the_reopen_go(store, path, state, in_tray):
    async with _client() as client:
        _, page_id, answer = await proposed_send(client=client, store=store)
        moved = await client.post(path.replace("{send_id}", answer["send_id"]), headers=TRAY)
        assert moved.status_code == 200, moved.text
        assert (moved.json()["state"], moved.json().get("reopen")) == (state, None)
        assert _ask(store=store, ask_id=answer["reopen"]["ask_id"]).state == "withdrawn"
        (withdrawn,) = [event for event in events_after(db_uri=store.db_uri, after=0) if event.kind == "ask.withdrawn"]
        assert (withdrawn.data["ask_id"], withdrawn.data["reason"]) == (answer["reopen"]["ask_id"], REOPEN_WITHDRAW_REASON)
        assert (await tray_note_ids(client=client, page_id=page_id) != []) is in_tray


async def test_send_to_the_coordinator_takes_a_proposed_send_and_withdraws_its_go(store):
    async with _client() as client:
        _, page_id, answer = await proposed_send(client=client, store=store)
        coordinator = "a3161e32-e525-4a49-8238-dcf69aa321c6"
        seq = append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
            user_id=OWNER, project_id=store.project_id, session_id=coordinator, harness="claude_code",
            source="launcher", data=ev.SessionLaunchingData(
                name="coord-alpha", mode="manual", flow_agent="coordinator", launch_mode="own_login",
            ),
        )).row.seq
        spawn(db_uri=store.db_uri, session_id=coordinator, expected_seq=seq)
        set_state(db_uri=store.db_uri, state="idle", session_id=coordinator)
        moved = await client.post(FACTORY_TRAY_COORDINATOR_PATH.replace("{send_id}", answer["send_id"]),
                                  json={"attempt_id": "ra_" + "a" * 32}, headers=TRAY)
        assert moved.status_code == 200, moved.text
        assert (moved.json()["delivered"], moved.json()["session_id"]) == ("to_type", coordinator)
        stored = _send(store=store, send_id=answer["send_id"])
        assert (stored.state, stored.recipient_kind) == ("sending", "coordinator")
        assert _ask(store=store, ask_id=answer["reopen"]["ask_id"]).state == "withdrawn"
        assert await tray_note_ids(client=client, page_id=page_id) == []


async def test_a_retry_to_the_writer_still_refuses_a_proposed_send(store):
    from cowork.factory.contract import FACTORY_TRAY_RETRY_PATH

    async with _client() as client:
        _, _, answer = await proposed_send(client=client, store=store)
        refused = await client.post(FACTORY_TRAY_RETRY_PATH.replace("{send_id}", answer["send_id"]),
                                    json={"attempt_id": "ra_" + "b" * 32}, headers=TRAY)
        assert (refused.status_code, refused.json()["detail"]) == (409, "send_not_retryable")
        assert _ask(store=store, ask_id=answer["reopen"]["ask_id"]).state == "open"


async def test_desktop_main_reads_the_ended_writers_conversation_while_its_reopen_waits(store):
    async with _client() as client:
        agent, _, answer = await proposed_send(client=client, store=store)
        path = SESSION_RESUME_PATH.format(session_id=agent.session_id)
        preview = await client.get(path, params={"reopen": "true"}, headers=START_HEADERS)
        assert preview.status_code == 200, preview.text
        target = preview.json()["agent"]
        assert (target["session_id"], target["harness"], target["harness_session_id"]) == (
            agent.session_id, "claude_code", agent.conversation,
        )
        assert "claude_config_dir" in target and "conversation_empty" in target
        # Without the flag, or once no send waits on a reopen, an Ended agent has no resume preview.
        assert (await client.get(path, headers=START_HEADERS)).status_code == 409
        resolved = await client.post(FACTORY_TRAY_RESOLVE_PATH.replace("{send_id}", answer["send_id"]), headers=TRAY)
        assert resolved.status_code == 200, resolved.text
        assert (await client.get(path, params={"reopen": "true"}, headers=START_HEADERS)).status_code == 409


async def report_missing(*, client: httpx.AsyncClient, session_id: str, launch_seq: int,
                         conversation: str) -> httpx.Response:
    """Desktop main's report that its check found the writer's conversation file gone."""
    return await client.post(SESSION_RESUME_MISSING_TRANSCRIPT_PATH.format(session_id=session_id), headers=START_HEADERS,
                             json={"launch_seq": launch_seq, "harness_session_id": conversation})


def _reopen(sends: list[dict], send_id: str) -> dict:
    return next(sent["reopen"] for sent in sends if sent["send_id"] == send_id)


def _stamped(*, store: Store, send_id: str) -> int:
    """How many times the sidecar told the window that the send's Reopen changed."""
    return len([event for event in events_after(db_uri=store.db_uri, after=0) if event.kind == "tray_send.changed"
                and event.source == "sidecar" and event.data["send_id"] == send_id])


async def test_a_missing_transcript_turns_off_each_waiting_sends_reopen_until_that_sends_go(store):
    async with _client() as client:
        agent, page_id = await ended_writer(client=client, store=store)
        missing = dict(client=client, session_id=agent.session_id, launch_seq=agent.launch_seq,
                       conversation=agent.conversation)
        # An ended agent no send waits on takes no such report, as before.
        early = await report_missing(**missing)
        assert (early.status_code, early.json()["detail"]) == (409, "resume_changed")
        first = (await send_notes(client=client, page_id=page_id,
                                  notes=[await add_note(client=client, page_id=page_id)])).json()
        assert first["reopen"]["off"] is None
        # Desktop main checks the transcript before the window posts the go, so the report comes while it is open.
        for _ in range(2):
            marked = await report_missing(**missing)
            assert marked.status_code == 204, marked.text
        projection = _row(store=store, session_id=agent.session_id).projection
        assert (projection["state"], projection["line_code"], projection["action_code"]) == (
            "done", "transcript_missing", None,
        )
        (row,) = await listed_sends(client=client, page_id=page_id)
        assert row["reopen"] == {**first["reopen"], "go": "open", "off": "transcript_missing"}
        assert _stamped(store=store, send_id=first["send_id"]) == 1
        # A later send to a row that says the transcript is gone starts off, and its Reopen checks again.
        later = (await send_notes(client=client, page_id=page_id,
                                  notes=[await add_note(client=client, page_id=page_id)])).json()
        assert later["reopen"]["off"] == "transcript_missing"
        # The check found the transcript back, so the window posts the later send's go, which turns its own Reopen on.
        assert (await give_go(client=client, store=store, ask_id=later["reopen"]["ask_id"])).status_code == 200
        sends = await listed_sends(client=client, page_id=page_id)
        assert (_reopen(sends, later["send_id"])["go"], _reopen(sends, later["send_id"])["off"]) == ("recorded", None)
        assert _reopen(sends, first["send_id"])["off"] == "transcript_missing"
        # Desktop main's reopen checks again and finds it gone: the report turns the recorded go's Reopen off again,
        # and the reopen uses no go.
        assert (await report_missing(**missing)).status_code == 204
        sends = await listed_sends(client=client, page_id=page_id)
        assert [_reopen(sends, sent["send_id"])["off"] for sent in (first, later)] == [
            "transcript_missing", "transcript_missing",
        ]
        before = len(launches_of(store))
        refused = await reopen_writer(client=client, session_id=agent.session_id, seq=agent.launch_seq,
                                      send_id=later["send_id"])
        assert (refused.status_code, refused.json()) == (409, {"detail": "reopen_unavailable"})
        assert _ask(store=store, ask_id=later["reopen"]["ask_id"]).go_used_at is None
        assert len(launches_of(store)) == before
        # A repeated Reopen, once the check finds the transcript back, answers the recorded go and turns it on again.
        repeated = await give_go(client=client, store=store, ask_id=later["reopen"]["ask_id"])
        assert (repeated.status_code, repeated.json()["state"]) == (200, "answered")
        sends = await listed_sends(client=client, page_id=page_id)
        assert (_reopen(sends, later["send_id"])["off"], _reopen(sends, first["send_id"])["off"]) == (
            None, "transcript_missing",
        )


async def test_a_row_an_agents_resume_marked_takes_a_send_whose_go_turns_its_reopen_on(store):
    """The Agents row's Resume found the transcript gone, not any tray send's Reopen."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        page = write_page(
            db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id, session_id=agent.session_id,
            flow_agent="start_work", harness="claude_code", work_item_id=store.work_item_id, kind="findings",
            title="Clock test", markdown=FIRST, base_version=None,
        )
        await stop_now(client=client, agent=agent)
        await exited(client=client, agent=agent, quitting=True)
        marked = await report_missing(client=client, session_id=agent.session_id, launch_seq=agent.launch_seq,
                                      conversation=agent.conversation)
        assert marked.status_code == 204, marked.text
        assert _row(store=store, session_id=agent.session_id).projection["line_code"] == "transcript_missing"
        answer = (await send_notes(client=client, page_id=page.page_id,
                                   notes=[await add_note(client=client, page_id=page.page_id)])).json()
        assert (answer["delivered"], answer["reopen"]["off"]) == ("proposed", "transcript_missing")
        assert (await give_go(client=client, store=store, ask_id=answer["reopen"]["ask_id"])).status_code == 200
        (row,) = await listed_sends(client=client, page_id=page.page_id)
        assert (row["reopen"]["go"], row["reopen"]["off"]) == ("recorded", None)
        assert _send(store=store, send_id=answer["send_id"]).reopen_transcript_missing_at is None


async def writer_with_a_stamped_go(*, client: httpx.AsyncClient, store: Store) -> tuple[Agent, str, dict]:
    """An ended writer whose send's go is recorded and whose check then found the transcript gone: the writer, its
    page and the send."""
    agent, page_id, answer = await proposed_send(client=client, store=store)
    assert (await give_go(client=client, store=store, ask_id=answer["reopen"]["ask_id"])).status_code == 200
    marked = await report_missing(client=client, session_id=agent.session_id, launch_seq=agent.launch_seq,
                                  conversation=agent.conversation)
    assert marked.status_code == 204, marked.text
    (row,) = await listed_sends(client=client, page_id=page_id)
    assert (row["reopen"]["go"], row["reopen"]["off"]) == ("recorded", "transcript_missing")
    return agent, page_id, answer


async def test_a_send_whose_transcript_is_gone_keeps_its_notes_and_the_coordinator_gets_them_once(store):
    async with _client() as client:
        _, page_id, answer = await writer_with_a_stamped_go(client=client, store=store)
        # The stored message still holds the note's own words and its passage, not only the send's header line.
        message = "".join(part["text"] for part in _send(store=store, send_id=answer["send_id"]).parts)
        written = note_body(page_id=page_id)
        assert answer["send_id"] in message
        assert written["note"] in message and written["anchor"]["quote"] in message
        coordinator = "a3161e32-e525-4a49-8238-dcf69aa321c6"
        seq = append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
            user_id=OWNER, project_id=store.project_id, session_id=coordinator, harness="claude_code",
            source="launcher", data=ev.SessionLaunchingData(
                name="coord-alpha", mode="manual", flow_agent="coordinator", launch_mode="own_login",
            ),
        )).row.seq
        spawn(db_uri=store.db_uri, session_id=coordinator, expected_seq=seq)
        set_state(db_uri=store.db_uri, state="idle", session_id=coordinator)
        path = FACTORY_TRAY_COORDINATOR_PATH.replace("{send_id}", answer["send_id"])
        attempt = {"attempt_id": "ra_" + "a" * 32}
        moved = [await client.post(path, json=attempt, headers=TRAY) for _ in range(2)]
        assert [reply.status_code for reply in moved] == [200, 200], moved[-1].text
        assert moved[0].json() == moved[1].json()
        assert (moved[0].json()["delivered"], moved[0].json()["session_id"]) == ("to_type", coordinator)
        stored = _send(store=store, send_id=answer["send_id"])
        assert (stored.state, stored.recipient_kind, stored.transfer_attempt_id) == (
            "sending", "coordinator", attempt["attempt_id"],
        )
        # The go was recorded, so the ask stays answered, and no reopen uses it: the send left Proposed.
        ask = _ask(store=store, ask_id=answer["reopen"]["ask_id"])
        assert (ask.state, ask.go_used_at) == ("answered", None)
        assert await tray_note_ids(client=client, page_id=page_id) == []


async def test_a_later_send_reopens_the_writer_once_its_transcript_is_back(store):
    async with _client() as client:
        agent, page_id, _ = await writer_with_a_stamped_go(client=client, store=store)
        later = (await send_notes(client=client, page_id=page_id,
                                  notes=[await add_note(client=client, page_id=page_id)])).json()
        # The window's check found the transcript back, so it posts the go with no new report.
        assert (await give_go(client=client, store=store, ask_id=later["reopen"]["ask_id"])).status_code == 200
        before = len(launches_of(store))
        reopened_answer = await reopen_writer(client=client, session_id=agent.session_id, seq=agent.launch_seq,
                                              send_id=later["send_id"])
        assert reopened_answer.status_code == 200, reopened_answer.text
        assert len(launches_of(store)) == before + 1
        assert _row(store=store, session_id=agent.session_id).projection["line_code"] != "transcript_missing"
        assert _ask(store=store, ask_id=later["reopen"]["ask_id"]).go_used_at is not None


async def reopened(*, client: httpx.AsyncClient, store: Store, agent: Agent) -> int:
    """The writer's reopen launch, its process registered and started; the launch's seq."""
    answer = await relaunch(client=client, session_id=agent.session_id, intent="reopen", seq=agent.launch_seq)
    assert answer.status_code == 200, answer.text
    seq = answer.json()["launch_seq"]
    await spawned(client=client, agent=agent, seq=seq)
    started(store=store, agent=agent, work_item_id=store.work_item_id)
    return seq


async def reopened_with_go(*, client, store, agent, answer, seq=None):
    assert (await give_go(client=client, store=store, ask_id=answer["reopen"]["ask_id"])).status_code == 200
    result = await reopen_writer(client=client, session_id=agent.session_id, seq=seq or agent.launch_seq,
                                 send_id=answer["send_id"])
    assert result.status_code == 200, result.text
    launch_seq = result.json()["launch"]["launch_seq"]
    await spawned(client=client, agent=agent, seq=launch_seq)
    started(store=store, agent=agent, work_item_id=store.work_item_id)
    return launch_seq


async def test_the_reopened_writers_first_prompt_reads_the_proposed_send(store):
    async with _client() as client:
        agent, page_id, answer = await proposed_send(client=client, store=store)
        message = "".join(part["text"] for part in _send(store=store, send_id=answer["send_id"]).parts)
        seq = await reopened(client=client, store=store, agent=agent)
        capability = hook_capability(db_uri=store.db_uri, seq=seq, session_id=agent.session_id)
        # A plain reopen has not used this send's go, so even the same prompt reads nothing.
        assert (await give_go(client=client, store=store, ask_id=answer["reopen"]["ask_id"])).status_code == 200
        assert _send(store=store, send_id=answer["send_id"]).state == "proposed"
        hook(capability=capability, kind="UserPromptSubmit", prompt=message, prompt_id="p-early",
             session_id=agent.conversation)
        hook(capability=capability, kind="Stop", last_assistant_message="Read it.", session_id=agent.conversation)
        assert _send(store=store, send_id=answer["send_id"]).state == "proposed"
        await exited(client=client, agent=agent, quitting=False, seq=seq, exit_code=0)
        seq = await reopened_with_go(client=client, store=store, agent=agent, answer=answer, seq=seq)
        capability = hook_capability(db_uri=store.db_uri, seq=seq, session_id=agent.session_id)
        (row,) = await listed_sends(client=client, page_id=page_id)
        assert row["reopen"]["go"] == "used"
        hook(capability=capability, kind="UserPromptSubmit", prompt=message, prompt_id="p-1", session_id=agent.conversation)
        stored = _send(store=store, send_id=answer["send_id"])
        assert (stored.state, stored.reading_prompt_id) == ("read", "p-1")
        (row,) = await listed_sends(client=client, page_id=page_id)
        assert (row["state"], row.get("reopen")) == ("read", None)


@pytest.mark.parametrize("go_used,quitting,working", [
    (False, False, False), (True, False, False), (True, True, False), (True, True, True),
])
async def test_a_reopened_launch_that_ends_before_its_prompt_moves_only_a_used_go_to_needs_attention(
    store, go_used, quitting, working,
):
    async with _client() as client:
        agent, _, answer = await proposed_send(client=client, store=store)
        if go_used:
            seq = await reopened_with_go(client=client, store=store, agent=agent, answer=answer)
        else:
            seq = await reopened(client=client, store=store, agent=agent)
        if working:
            hook(capability=hook_capability(db_uri=store.db_uri, seq=seq, session_id=agent.session_id),
                 kind="UserPromptSubmit", prompt="Other work", prompt_id="p-else", session_id=agent.conversation)
        await exited(client=client, agent=agent, quitting=quitting, seq=seq, exit_code=None if quitting else 1)
        stored = _send(store=store, send_id=answer["send_id"])
        reason = "writer_interrupted" if quitting else "writer_ended"
        assert (stored.state, stored.reason) == (("needs_attention", reason) if go_used else ("proposed", None))
        if not go_used:
            assert _ask(store=store, ask_id=answer["reopen"]["ask_id"]).state == "open"


async def test_a_retry_after_a_reopen_that_ended_unread_waits_proposed_on_a_new_go(store):
    from cowork.factory.contract import FACTORY_TRAY_RETRY_PATH

    async with _client() as client:
        agent, page_id, answer = await proposed_send(client=client, store=store)
        seq = await reopened_with_go(client=client, store=store, agent=agent, answer=answer)
        # The reopened writer ended before its first prompt read the notes.
        await exited(client=client, agent=agent, quitting=False, seq=seq, exit_code=0)
        assert (_send(store=store, send_id=answer["send_id"]).state, _row(store=store, session_id=agent.session_id).projection["state"]) == (
            "needs_attention", "done",
        )
        retried = await client.post(FACTORY_TRAY_RETRY_PATH.replace("{send_id}", answer["send_id"]),
                                    json={"attempt_id": "ra_" + "c" * 32}, headers=TRAY)
        assert retried.status_code == 200, retried.text
        again = retried.json()
        assert (again["delivered"], again["parts"], again["reopen"]["go"]) == ("proposed", [], "open")
        repeated = await client.post(FACTORY_TRAY_RETRY_PATH.format(send_id=answer["send_id"]),
                                     json={"attempt_id": "ra_" + "c" * 32}, headers=TRAY)
        assert repeated.status_code == 200, repeated.text
        assert repeated.json() == again
        assert again["reopen"]["ask_id"] != answer["reopen"]["ask_id"]
        assert _ask(store=store, ask_id=again["reopen"]["ask_id"]).state == "open"
        (row,) = await listed_sends(client=client, page_id=page_id)
        assert (row["state"], row["reopen"]) == ("proposed", again["reopen"])


def answer_path(ask_id: str) -> str:
    return f"/api/v1/factory/asks/{ask_id}/answer"


async def give_go(*, client: httpx.AsyncClient, store: Store, ask_id: str, headers=START_HEADERS) -> httpx.Response:
    """The user's Reopen on the send's Sent row, at the opening it showed."""
    return await client.post(answer_path(ask_id), headers=headers, json={
        "decision": "reopen", "opened_seq": _ask(store=store, ask_id=ask_id).opened_seq,
    })


async def reopen_writer(*, client: httpx.AsyncClient, session_id: str, seq: int, send_id: str,
                        **body) -> httpx.Response:
    return await client.post(HOSTED_TAB_REOPEN_PATH.format(session_id=session_id), headers=seq_headers(seq=seq), json={
        "send_id": send_id, "harness_version": HARNESS_VERSION, "telemetry": "cowork", **body,
    })


async def test_only_the_windows_reopen_records_the_go_and_once(store):
    async with _client() as client:
        _, page_id, answer = await proposed_send(client=client, store=store)
        ask_id = answer["reopen"]["ask_id"]
        refused = await give_go(client=client, store=store, ask_id=ask_id, headers=DESKTOP)
        assert refused.status_code == 403
        assert refused.json()["detail"] == "window_proof_required"
        assert _ask(store=store, ask_id=ask_id).state == "open"
        wrong = await client.post(answer_path(ask_id), headers=START_HEADERS, json={"decision": "start", "opened_seq": 1})
        assert wrong.status_code == 422
        for _ in range(2):
            recorded = await give_go(client=client, store=store, ask_id=ask_id)
            assert recorded.status_code == 200, recorded.text
            assert recorded.json()["state"] == "answered"
        ask = _ask(store=store, ask_id=ask_id)
        assert (ask.decision, ask.go_by, ask.go_used_at) == ("reopen", "click", None)
        (row,) = await listed_sends(client=client, page_id=page_id)
        assert (row["state"], row["reopen"]["go"]) == ("proposed", "recorded")


@pytest.mark.parametrize("case", ["other_opening", "resolved", "other_account", "go_used"])
async def test_a_reopen_the_go_cant_take_records_nothing(store, monkeypatch, case):
    """An opening other than the Sent row's, a send resolved in another window, another account's ask, and a go a
    reopen already used each leave the ask as it was and launch nothing."""
    from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR

    async with _client() as client:
        agent, _, answer = await proposed_send(client=client, store=store)
        ask_id = answer["reopen"]["ask_id"]
        opened_seq = _ask(store=store, ask_id=ask_id).opened_seq
        if case == "other_opening":
            opened_seq += 1
            expected = (409, {"reason": "moved_on"})
        elif case == "resolved":
            # Resolve in one window, then Reopen in another.
            resolved = await client.post(FACTORY_TRAY_RESOLVE_PATH.replace("{send_id}", answer["send_id"]),
                                         headers=TRAY)
            assert resolved.status_code == 200, resolved.text
            expected = (409, {"state": "withdrawn"})
        elif case == "other_account":
            monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "someone-else")
            expected = (404, {"detail": "Ask not found"})
        else:
            assert (await give_go(client=client, store=store, ask_id=ask_id)).status_code == 200
            reopened_answer = await reopen_writer(client=client, session_id=agent.session_id, seq=agent.launch_seq,
                                                  send_id=answer["send_id"])
            assert reopened_answer.status_code == 200, reopened_answer.text
            expected = (409, {"state": "answered"})
        before = _ask(store=store, ask_id=ask_id)
        launched_count = len(launches_of(store))
        refused = await client.post(answer_path(ask_id), headers=START_HEADERS,
                                    json={"decision": "reopen", "opened_seq": opened_seq})
        assert (refused.status_code, refused.json()) == expected
        after = _ask(store=store, ask_id=ask_id)
        assert (after.state, after.go_recorded_at, after.go_used_at) == (
            before.state, before.go_recorded_at, before.go_used_at,
        )
        assert len(launches_of(store)) == launched_count


async def test_a_reopen_with_no_recorded_go_or_a_used_one_launches_nothing(store):
    async with _client() as client:
        agent, _, answer = await proposed_send(client=client, store=store)
        before = len(launches_of(store))
        unrecorded = await reopen_writer(client=client, session_id=agent.session_id, seq=agent.launch_seq,
                                         send_id=answer["send_id"])
        assert (unrecorded.status_code, unrecorded.json()) == (409, {"detail": "reopen_unavailable"})
        use_go(store=store, ask_id=answer["reopen"]["ask_id"])
        used = await reopen_writer(client=client, session_id=agent.session_id, seq=agent.launch_seq,
                                   send_id=answer["send_id"])
        assert (used.status_code, used.json()) == (409, {"detail": "go_used"})
        assert len(launches_of(store)) == before


async def test_a_claude_code_reopen_takes_the_notes_as_its_prompt_and_its_first_prompt_reads_them(store):
    async with _client() as client:
        agent, page_id, answer = await proposed_send(client=client, store=store)
        assert (await give_go(client=client, store=store, ask_id=answer["reopen"]["ask_id"])).status_code == 200
        reopened_answer = await reopen_writer(client=client, session_id=agent.session_id, seq=agent.launch_seq,
                                              send_id=answer["send_id"])
        assert reopened_answer.status_code == 200, reopened_answer.text
        launch, send = reopened_answer.json()["launch"], reopened_answer.json()["send"]
        assert (launch["harness"], launch["harness_session_id"]) == ("claude_code", agent.conversation)
        assert launches_of(store)[-1].data["relaunch"] == "reopen"
        message = "".join(part["text"] for part in send["parts"])
        assert (send["send_id"], send["delivered"], send["reason"]) == (answer["send_id"], "proposed", None)
        assert message.startswith(answer["send_id"] + ":")
        assert _ask(store=store, ask_id=answer["reopen"]["ask_id"]).go_used_at is not None
        (row,) = await listed_sends(client=client, page_id=page_id)
        assert (row["state"], row["reopen"]["go"]) == ("proposed", "used")
        moved = await client.post(FACTORY_TRAY_COORDINATOR_PATH.format(send_id=answer["send_id"]),
                                  json={"attempt_id": "ra_" + "a" * 32}, headers=TRAY)
        assert (moved.status_code, moved.json()["detail"]) == (409, "send_not_retryable")
        stored = _send(store=store, send_id=answer["send_id"])
        assert (stored.state, stored.session_id) == ("proposed", agent.session_id)
        # Desktop main lost that answer: its retry on the reopen's own launch answers the same send again.
        replay = await reopen_writer(client=client, session_id=agent.session_id, seq=launch["launch_seq"],
                                     send_id=answer["send_id"])
        assert replay.status_code == 200, replay.text
        assert replay.json()["send"] == send
        seq = replay.json()["launch"]["launch_seq"]
        await spawned(client=client, agent=agent, seq=seq)
        started(store=store, agent=agent, work_item_id=store.work_item_id)
        hook(capability=hook_capability(db_uri=store.db_uri, seq=seq, session_id=agent.session_id),
             kind="UserPromptSubmit", prompt=message, prompt_id="p-1", session_id=agent.conversation)
        assert _send(store=store, send_id=answer["send_id"]).state == "read"
        # The go is used, so a later reopen with it launches nothing more.
        await exited(client=client, agent=agent, quitting=False, seq=seq, exit_code=0)
        again = await reopen_writer(client=client, session_id=agent.session_id, seq=seq, send_id=answer["send_id"])
        assert (again.status_code, again.json()) == (409, {"detail": "go_used"})


@pytest.mark.parametrize("first_run_setup", [False, True])
async def test_a_claude_code_reopen_records_claude_codes_unfinished_first_run_setup(store, first_run_setup):
    async with _client() as client:
        agent, _, answer = await proposed_send(client=client, store=store)
        assert (await give_go(client=client, store=store, ask_id=answer["reopen"]["ask_id"])).status_code == 200
        reopened = await reopen_writer(client=client, session_id=agent.session_id, seq=agent.launch_seq,
                                       send_id=answer["send_id"], first_run_setup=first_run_setup)
        assert reopened.status_code == 200, reopened.text
    launch = launches_of(store)[-1]
    assert launch.data["relaunch"] == "reopen"
    assert launch.data.get("first_run_setup") is (True if first_run_setup else None)


async def test_a_go_whose_send_was_resolved_launches_nothing(store):
    async with _client() as client:
        agent, _, answer = await proposed_send(client=client, store=store)
        assert (await give_go(client=client, store=store, ask_id=answer["reopen"]["ask_id"])).status_code == 200
        resolved = await client.post(FACTORY_TRAY_RESOLVE_PATH.replace("{send_id}", answer["send_id"]), headers=TRAY)
        assert resolved.status_code == 200, resolved.text
        with read_transaction(db_uri=store.db_uri) as db:
            assert not reopen_go_recorded(session=db, owner=OWNER, session_id=agent.session_id,
                                          send_id=answer["send_id"])
            assert not reopen_pending(session=db, owner=OWNER, session_id=agent.session_id)
        before = len(launches_of(store))
        refused = await reopen_writer(client=client, session_id=agent.session_id, seq=agent.launch_seq,
                                      send_id=answer["send_id"])
        assert (refused.status_code, refused.json()) == (409, {"detail": "reopen_unavailable"})
        assert len(launches_of(store)) == before
        assert _row(store=store, session_id=agent.session_id).projection["state"] == "done"


async def test_a_second_sends_reopen_goes_to_the_writer_the_first_ones_reopen_brought_back(store):
    async with _client() as client:
        agent, page_id, first = await proposed_send(client=client, store=store)
        second = (await send_notes(client=client, page_id=page_id,
                                   notes=[await add_note(client=client, page_id=page_id)])).json()
        assert second["delivered"] == "proposed"
        for answer in (first, second):
            assert (await give_go(client=client, store=store, ask_id=answer["reopen"]["ask_id"])).status_code == 200
        reopened_answer = await reopen_writer(client=client, session_id=agent.session_id, seq=agent.launch_seq,
                                              send_id=first["send_id"])
        assert reopened_answer.status_code == 200, reopened_answer.text
        seq = reopened_answer.json()["launch"]["launch_seq"]
        await spawned(client=client, agent=agent, seq=seq)
        started(store=store, agent=agent, work_item_id=store.work_item_id)
        launched_count = len(launches_of(store))
        # The writer runs again, so desktop main's reopen of the second send relaunches nothing and uses no go.
        running = await reopen_writer(client=client, session_id=agent.session_id, seq=seq, send_id=second["send_id"])
        assert (running.status_code, running.json()) == (409, {"detail": "not_reopenable"})
        assert _ask(store=store, ask_id=second["reopen"]["ask_id"]).go_used_at is None
        # The tray's reopen then uses the second send's go and sends its notes to the running writer as a Retry does.
        delivered = await client.post(FACTORY_TRAY_REOPEN_PATH.replace("{send_id}", second["send_id"]), headers=TRAY,
                                      json={"attempt_id": "ra_" + "d" * 32})
        assert delivered.status_code == 200, delivered.text
        assert delivered.json()["delivered"] in ("to_type", "queued")
        assert "".join(part["text"] for part in delivered.json()["parts"]).startswith(second["send_id"] + ":")
        assert _ask(store=store, ask_id=second["reopen"]["ask_id"]).go_used_at is not None
        assert _send(store=store, send_id=second["send_id"]).state in ("sending", "queued")
        assert len(launches_of(store)) == launched_count


async def test_the_trays_reopen_leaves_an_ended_hosted_writer_to_desktop_main(store):
    async with _client() as client:
        agent, _, answer = await proposed_send(client=client, store=store)
        assert (await give_go(client=client, store=store, ask_id=answer["reopen"]["ask_id"])).status_code == 200
        refused = await client.post(FACTORY_TRAY_REOPEN_PATH.replace("{send_id}", answer["send_id"]), headers=TRAY,
                                    json={"attempt_id": "ra_" + "e" * 32})
        assert (refused.status_code, refused.json()["detail"]) == (409, "reopen_unavailable")
        assert _ask(store=store, ask_id=answer["reopen"]["ask_id"]).go_used_at is None
        assert _send(store=store, send_id=answer["send_id"]).state == "proposed"
        assert _row(store=store, session_id=agent.session_id).projection["state"] == "done"


def codex_hook(*, store: Store, session_id: str, seq: int, name: str, **fields) -> None:
    """One Codex hook from the writer's launch ``seq``, through the hook adapter, in its conversation."""
    assert store_hook(hook=ReceivedHook(
        capability=hook_capability(db_uri=store.db_uri, seq=seq, session_id=session_id),
        payload=CODEX_HOOK_INPUT.validate_python({"session_id": CODEX_CONVERSATION, "hook_event_name": name, **fields}),
        received_at=datetime.now(UTC),
    ))


@pytest.mark.parametrize("oversize", [False, True])
async def test_a_codex_tab_reopen_takes_the_notes_as_its_prompt_and_its_first_prompt_reads_them(store, oversize):
    """A resumed Codex runs no hook before its first prompt, so its row never reads as taking input until then:
    the notes ride ``codex resume`` as that prompt, and the send stays Proposed until the prompt reads it."""
    async with _client() as client:
        session_id, seq = await codex_launched(client, store)
        codex_hook(store=store, session_id=session_id, seq=seq, name="SessionStart", source="startup")
        page = write_page(
            db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id, session_id=session_id,
            flow_agent="start_work", harness="codex_tab", work_item_id=store.work_item_id, kind="findings",
            title="Clock test", markdown=FIRST, base_version=None,
        )
        assert (await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)).status_code == 204
        await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=None)
        if oversize:
            first = await add_note(client=client, page_id=page.page_id)
            bodies = [note_body(page_id=page.page_id, note="字" * 4000, version=page.version) for _ in range(100)]
            notes = [(await client.post(FACTORY_TRAY_NOTES_PATH, headers=TRAY, json={
                **body, "anchor": first["anchor"],
            })).json() for body in bodies]
        else:
            notes = [await add_note(client=client, page_id=page.page_id)]
        answer = (await send_notes(client=client, page_id=page.page_id, notes=notes)).json()
        assert (answer["delivered"], answer["harness"]) == ("proposed", "codex_tab")
        assert (await give_go(client=client, store=store, ask_id=answer["reopen"]["ask_id"])).status_code == 200
        reopened_answer = await reopen_writer(client=client, session_id=session_id, seq=seq, send_id=answer["send_id"])
        assert reopened_answer.status_code == 200, reopened_answer.text
        launch, send = reopened_answer.json()["launch"], reopened_answer.json()["send"]
        assert (launch["harness"], launch["harness_session_id"]) == ("codex_tab", CODEX_CONVERSATION)
        assert (send["delivered"], send["reason"]) == ("proposed", None)
        message = "".join(part["text"] for part in send["parts"])
        assert message.startswith(answer["send_id"] + ":")
        if oversize:
            assert not send["inline"] and len(send["parts"]) == 1
            assert "tray_read" in message and len(message.encode()) <= 262_144
        assert _send(store=store, send_id=answer["send_id"]).state == "proposed"
        reopen_seq = launch["launch_seq"]
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=reopen_seq),
                               json=codex_spawn())
        assert put.status_code == 204, put.text
        telemetry_started(store, session_id=session_id, seq=reopen_seq)
        codex_hook(store=store, session_id=session_id, seq=reopen_seq, name="UserPromptSubmit", turn_id="turn-1",
                   prompt=message)
        assert _send(store=store, send_id=answer["send_id"]).state == "read"


async def ended_coordinator_page(*, client: httpx.AsyncClient, store: Store) -> tuple[Agent, str]:
    """A coordinator that wrote a findings page with ``library_write`` and that End agent then ended; the agent and
    its page."""
    from tests.factory.test_coordinator_lifecycle import coordinator

    first = await coordinator(client, store, datetime.now(UTC))
    page = write_page(
        db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id, session_id=first.session_id,
        flow_agent="coordinator", harness="claude_code", work_item_id=None, kind="findings", title="Clock test",
        markdown=FIRST, base_version=None,
    )
    ended = await client.post(SESSION_END_PATH.format(session_id=first.session_id), headers=DESKTOP)
    assert ended.status_code == 204, ended.text
    await exited(client=client, agent=first, quitting=False, exit_code=None)
    return first, page.page_id


async def take_over(*, client: httpx.AsyncClient, store: Store, how: str, replaces: str) -> str:
    """A later coordinator of the project: the launch of a replacement's successor, or one the user started fresh."""
    from tests.factory.test_coordinator_lifecycle import coordinator

    if how == "fresh":
        return (await coordinator(client, store, datetime.now(UTC))).session_id
    successor = "b4272f43-f636-4b5a-9349-ed07a8b432d7"
    append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        user_id=OWNER, project_id=store.project_id, session_id=successor, harness="claude_code", source="launcher",
        data=ev.SessionLaunchingData(
            name="coord-alpha", mode="manual", flow_agent="coordinator", launch_mode="own_login", replaces=replaces,
        ),
    ))
    return successor


@pytest.mark.parametrize("how", ["replaced", "fresh"])
async def test_a_coordinator_a_later_one_took_over_from_is_never_reopened(store, how):
    """Its page still names it as the writer, but a reopen would run a second coordinator beside the current one."""
    async with _client() as client:
        first, page_id = await ended_coordinator_page(client=client, store=store)
        earlier = (await send_notes(client=client, page_id=page_id,
                                    notes=[await add_note(client=client, page_id=page_id)])).json()
        assert (earlier["delivered"], earlier["reopen"]["off"]) == ("proposed", None)
        await take_over(client=client, store=store, how=how, replaces=first.session_id)
        # A new send finds no writer, so the Send menu offers the project's coordinator.
        refused = await send_notes(client=client, page_id=page_id,
                                   notes=[await add_note(client=client, page_id=page_id)])
        assert (refused.status_code, refused.json()["detail"]) == (422, "no_writer")
        listed = await client.get(FACTORY_TRAY_NOTES_PATH, params={"page_id": page_id}, headers=TRAY)
        assert listed.json()["writer"] is None
        # The send made before the takeover turns its Reopen off, and neither its go nor a reopen takes it.
        (row,) = await listed_sends(client=client, page_id=page_id)
        assert (row["reopen"]["off"], row["reopen"]["held_by"]) == ("coordinator_replaced", None)
        ask_id = earlier["reopen"]["ask_id"]
        moved_on = await give_go(client=client, store=store, ask_id=ask_id)
        assert (moved_on.status_code, moved_on.json()) == (409, {"reason": "moved_on"})
        assert _ask(store=store, ask_id=ask_id).go_recorded_at is None
        record_go(store=store, ask_id=ask_id)
        before = len(launches_of(store))
        reopened_answer = await reopen_writer(client=client, session_id=first.session_id, seq=first.launch_seq,
                                              send_id=earlier["send_id"])
        assert (reopened_answer.status_code, reopened_answer.json()) == (409, {"detail": "reopen_unavailable"})
        # The composer's Send reopens the send's own writer, so it is refused as the reopen is, not as a new send.
        composer = await client.post(FACTORY_TRAY_REOPEN_PATH.replace("{send_id}", earlier["send_id"]), headers=TRAY,
                                     json={"attempt_id": "ra_" + "f" * 32})
        assert (composer.status_code, composer.json()["detail"]) == (409, "reopen_unavailable")
        assert _ask(store=store, ask_id=ask_id).go_used_at is None
        assert _send(store=store, send_id=earlier["send_id"]).state == "proposed"
        assert len(launches_of(store)) == before


async def test_the_reopen_preview_names_no_coordinator_so_one_that_cant_resume_never_fails_it(store):
    """Desktop main reads only the writer from it, to check the writer's transcript before the reopen."""
    async with _client() as client:
        agent, _, _ = await proposed_send(client=client, store=store)
        coordinator = "a3161e32-e525-4a49-8238-dcf69aa321c6"
        append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
            user_id=OWNER, project_id=store.project_id, session_id=coordinator, harness="codex_engine",
            source="launcher", data=ev.SessionLaunchingData(name="coord-alpha", mode="manual", flow_agent="coordinator"),
        ))
        # The Codex · MindsHub coordinator ended and its records were deleted, so nothing continues its thread.
        with write_transaction(db_uri=store.db_uri) as db:
            row = db.get(FactorySessionRow, coordinator)
            row.projection = {**row.projection, "state": "done", "records_deleted": True}
            db.add(row)
        path = SESSION_RESUME_PATH.format(session_id=agent.session_id)
        preview = await client.get(path, params={"reopen": "true"}, headers=START_HEADERS)
        assert preview.status_code == 200, preview.text
        assert (preview.json()["agent"]["session_id"], preview.json()["coordinator"]) == (agent.session_id, None)


async def ended_codex_writer(*, client: httpx.AsyncClient, store: Store, trust_step: bool) -> tuple[str, int, str]:
    """A Codex tab writer that wrote a page and that End agent then ended, with no SessionStart hook, so its tab
    recorded no conversation. With ``trust_step``, its launch opened Codex's trust step and its tab names an earlier
    conversation. The session, its launch seq and its page."""
    session_id, seq = await codex_launched(client, store, trust_step=trust_step)
    if trust_step:
        with write_transaction(db_uri=store.db_uri) as db:
            tab = db.get(FactoryHostedTab, session_id)
            tab.harness_session_id = CODEX_CONVERSATION
            db.add(tab)
    page = write_page(
        db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id, session_id=session_id,
        flow_agent="start_work", harness="codex_tab", work_item_id=store.work_item_id, kind="findings",
        title="Clock test", markdown=FIRST, base_version=None,
    )
    assert (await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)).status_code == 204
    await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=None)
    return session_id, seq, page.page_id


async def test_a_codex_tab_writer_with_no_conversation_offers_no_reopen_and_its_reopen_uses_no_go(store):
    async with _client() as client:
        session_id, seq, page_id = await ended_codex_writer(client=client, store=store, trust_step=False)
        answer = (await send_notes(client=client, page_id=page_id,
                                   notes=[await add_note(client=client, page_id=page_id)])).json()
        assert (answer["delivered"], answer["reopen"]["off"]) == ("proposed", "conversation_unknown")
        ask_id = answer["reopen"]["ask_id"]
        moved_on = await give_go(client=client, store=store, ask_id=ask_id)
        assert (moved_on.status_code, moved_on.json()) == (409, {"reason": "moved_on"})
        record_go(store=store, ask_id=ask_id)
        before = len(launches_of(store))
        refused = await reopen_writer(client=client, session_id=session_id, seq=seq, send_id=answer["send_id"])
        assert (refused.status_code, refused.json()) == (409, {"detail": "conversation_unknown"})
        assert _ask(store=store, ask_id=ask_id).go_used_at is None
        assert len(launches_of(store)) == before


async def test_a_codex_tab_reopen_that_would_run_codexs_trust_step_uses_no_go(store):
    """The trust step runs in place of ``codex resume``, so the notes would reach no conversation."""
    async with _client() as client:
        session_id, seq, page_id = await ended_codex_writer(client=client, store=store, trust_step=True)
        answer = (await send_notes(client=client, page_id=page_id,
                                   notes=[await add_note(client=client, page_id=page_id)])).json()
        assert (answer["delivered"], answer["reopen"]["off"]) == ("proposed", None)
        ask_id = answer["reopen"]["ask_id"]
        assert (await give_go(client=client, store=store, ask_id=ask_id)).status_code == 200
        before = len(launches_of(store))
        refused = await reopen_writer(client=client, session_id=session_id, seq=seq, send_id=answer["send_id"])
        assert (refused.status_code, refused.json()) == (409, {"detail": "conversation_unknown"})
        assert _ask(store=store, ask_id=ask_id).go_used_at is None
        assert len(launches_of(store)) == before


async def test_a_codex_tab_writers_missing_rollout_turns_its_sends_reopen_off(store):
    """Desktop main reads the tab's Codex home from the reopen preview and checks the conversation's rollout file
    under it, then reports a missing one as it does a Claude Code transcript."""
    codex_home = "/Users/someone/.codex"
    async with _client() as client:
        session_id, seq = await codex_launched(client, store)
        codex_hook(store=store, session_id=session_id, seq=seq, name="SessionStart", source="startup")
        codex_hook(store=store, session_id=session_id, seq=seq, name="UserPromptSubmit", turn_id="turn-1",
                   prompt="Fix the clock.")
        with write_transaction(db_uri=store.db_uri) as db:
            tab = db.get(FactoryHostedTab, session_id)
            tab.codex_home = codex_home
            db.add(tab)
        page = write_page(
            db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id, session_id=session_id,
            flow_agent="start_work", harness="codex_tab", work_item_id=store.work_item_id, kind="findings",
            title="Clock test", markdown=FIRST, base_version=None,
        )
        assert (await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)).status_code == 204
        await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=None)
        answer = (await send_notes(client=client, page_id=page.page_id,
                                   notes=[await add_note(client=client, page_id=page.page_id)])).json()
        assert (answer["delivered"], answer["reopen"]["off"]) == ("proposed", None)
        preview = await client.get(SESSION_RESUME_PATH.format(session_id=session_id), params={"reopen": "true"},
                                   headers=START_HEADERS)
        assert preview.status_code == 200, preview.text
        target = preview.json()["agent"]
        assert (target["harness"], target["harness_session_id"], target["codex_home"]) == (
            "codex_tab", CODEX_CONVERSATION, codex_home,
        )
        marked = await report_missing(client=client, session_id=session_id, launch_seq=seq,
                                      conversation=CODEX_CONVERSATION)
        assert marked.status_code == 204, marked.text
        projection = _row(store=store, session_id=session_id).projection
        assert (projection["state"], projection["line_code"]) == ("done", "transcript_missing")
        (row,) = await listed_sends(client=client, page_id=page.page_id)
        assert (row["reopen"]["go"], row["reopen"]["off"]) == ("open", "transcript_missing")


@pytest.mark.parametrize("case", ["moved", "stale", "during_take_back"])
async def test_hosted_reopen_checks_the_passages_before_spending_the_go(store, monkeypatch, case):
    from cowork.factory import relaunch as launches

    async with _client() as client:
        agent, page_id = await ended_writer(client=client, store=store)
        notes = [await add_note(client=client, page_id=page_id) for _ in range(2)]
        answer = (await send_notes(client=client, page_id=page_id, notes=notes)).json()
        ask_id = answer["reopen"]["ask_id"]
        assert (await give_go(client=client, store=store, ask_id=ask_id)).status_code == 200
        before = len(launches_of(store))

        def advance():
            write_page(
                db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id, session_id=agent.session_id,
                flow_agent="start_work", harness="claude_code", work_item_id=store.work_item_id, kind="findings",
                title="Clock test", markdown=FIRST.replace("The clock drifts.", "A new line.\n\nThe clock drifts."
                                                          if case == "moved" else "The clock stopped."),
                page_id=page_id, base_version=notes[0]["anchor"]["version"],
            )

        if case == "during_take_back":
            original = launches.take_branch_back

            def advance_before_launch(**kwargs):
                advance()
                return original(**kwargs)

            monkeypatch.setattr(launches, "take_branch_back", advance_before_launch)
        else:
            advance()
        ids = [note["note_id"] for note in notes]
        found = [{"note_id": key, "resolved_version": notes[0]["anchor"]["version"] + 1, "line": 5} for key in ids] if case == "moved" else []
        result = await client.post(HOSTED_TAB_REOPEN_PATH.format(session_id=agent.session_id),
                                   headers=seq_headers(seq=agent.launch_seq), json={
                                       "send_id": answer["send_id"], "harness_version": HARNESS_VERSION,
                                       "telemetry": "cowork", "notes": found,
                                   })
        if case == "moved":
            assert result.status_code == 200, result.text
            message = "".join(part["text"] for part in result.json()["send"]["parts"])
            assert message.count(f"library:{page_id}#L5") == 2
        else:
            assert result.status_code == 409, result.text
            assert result.json()["detail"] == "stale_passage"
            assert set(result.json()["notes"]) == set(ids)
            stored = _send(store=store, send_id=answer["send_id"])
            assert (stored.state, stored.reason) == ("returned", "stale_passage")
            assert set(await tray_note_ids(client=client, page_id=page_id)) == set(ids)
            assert _ask(store=store, ask_id=ask_id).go_used_at is None
            assert len(launches_of(store)) == before


@pytest.mark.parametrize("case", ["other_writer", "not_found", "invalid_argument", "page_check_failed",
                                  "malformed", "surrogate"])
async def test_hosted_reopen_rejects_bad_requests_before_launch(store, monkeypatch, case):
    from cowork.factory import tray

    async with _client() as client:
        agent, _, answer = await proposed_send(client=client, store=store)
        ask_id = answer["reopen"]["ask_id"]
        assert (await give_go(client=client, store=store, ask_id=ask_id)).status_code == 200
        before = len(launches_of(store))
        other = case == "other_writer"
        session_id = "a3161e32-e525-4a49-8238-dcf69aa321c6" if other else agent.session_id
        send_id = {"not_found": "snd_" + "f" * 32, "malformed": "snd_XYZ", "surrogate": "snd_\ud800"}.get(
            case, answer["send_id"],
        )
        if other or case == "page_check_failed":
            def failed(**kwargs):
                raise tray.TrayError(code="page_check_failed")

            monkeypatch.setattr(tray, "_check_page_for_a_send", failed)
        notes = [{"note_id": "other", "resolved_version": 1, "line": 1}] if case == "invalid_argument" else []
        result = await client.post(HOSTED_TAB_REOPEN_PATH.format(session_id=session_id),
                                   headers={**seq_headers(seq=agent.launch_seq), "Content-Type": "application/json"},
                                   content=json.dumps({"send_id": send_id, "harness_version": HARNESS_VERSION,
                                                       "telemetry": "cowork", "notes": notes}))
        if case in ("malformed", "surrogate"):
            assert result.status_code == 422, result.text
        else:
            reason = "page_check_failed" if case == "page_check_failed" else "reopen_unavailable"
            assert (result.status_code, result.json()) == (409, {"detail": reason})
        assert _ask(store=store, ask_id=ask_id).go_used_at is None
        assert len(launches_of(store)) == before


@pytest.mark.parametrize("next_launch", ["restore", "second_send", "replay"])
async def test_only_the_reopen_launch_for_the_same_send_keeps_it_proposed(store, next_launch):
    from cowork.factory.tray_checks import settle_due_sends

    async with _client() as client:
        agent, page_id, first = await proposed_send(client=client, store=store)
        note = await add_note(client=client, page_id=page_id)
        second = (await send_notes(client=client, page_id=page_id, notes=[note])).json()
        for send in (first, second):
            assert (await give_go(client=client, store=store, ask_id=send["reopen"]["ask_id"])).status_code == 200
        initial = await reopen_writer(client=client, session_id=agent.session_id, seq=agent.launch_seq,
                                      send_id=first["send_id"])
        assert initial.status_code == 200, initial.text
        seq = initial.json()["launch"]["launch_seq"]
        assert launches_of(store)[-1].data["reopen_send_id"] == first["send_id"]
        due = _send(store=store, send_id=first["send_id"]).check_due_at
        assert due is not None
        if next_launch == "restore":
            result = await relaunch(client=client, session_id=agent.session_id, seq=seq, intent="restore")
        else:
            target = second if next_launch == "second_send" else first
            result = await reopen_writer(client=client, session_id=agent.session_id, seq=seq, send_id=target["send_id"])
        assert result.status_code == 200, result.text
        stored = _send(store=store, send_id=first["send_id"])
        if next_launch != "replay":
            assert (stored.state, stored.reason) == ("needs_attention", "writer_interrupted")
            if next_launch == "second_send":
                assert _send(store=store, send_id=second["send_id"]).state == "proposed"
                before = len(launches_of(store))
                rejected = await reopen_writer(client=client, session_id=agent.session_id,
                                               seq=result.json()["launch"]["launch_seq"], send_id=first["send_id"])
                assert (rejected.status_code, rejected.json()) == (409, {"detail": "go_used"})
                assert len(launches_of(store)) == before
            return
        assert stored.state == "proposed" and stored.check_due_at > due
        assert settle_due_sends(db_uri=store.db_uri, now=stored.check_due_at - timedelta(milliseconds=1)) == 0
        assert settle_due_sends(db_uri=store.db_uri, now=stored.check_due_at) == 1
        late = _send(store=store, send_id=first["send_id"])
        assert (late.state, late.reason) == ("needs_attention", "reopen_unconfirmed")
        seq = result.json()["launch"]["launch_seq"]
        await spawned(client=client, agent=agent, seq=seq)
        started(store=store, agent=agent, work_item_id=store.work_item_id)
        hook(capability=hook_capability(db_uri=store.db_uri, seq=seq, session_id=agent.session_id),
             kind="UserPromptSubmit", prompt="".join(part["text"] for part in stored.parts), prompt_id="p-late",
             session_id=agent.conversation)
        assert _send(store=store, send_id=first["send_id"]).state == "read"


async def test_a_withdrawn_reopen_ask_gives_the_sent_row_no_reopen(store):
    from cowork.factory.tray_reopen import withdraw_reopen

    async with _client() as client:
        _, page_id, answer = await proposed_send(client=client, store=store)
        with write_transaction(db_uri=store.db_uri) as db:
            withdraw_reopen(session=db, send=db.get(LibraryTraySendRow, answer["send_id"]))
        (row,) = await listed_sends(client=client, page_id=page_id)
        assert row["state"] == "proposed" and row.get("reopen") is None


@pytest.mark.parametrize("spent", [False, True])
async def test_a_stale_composer_fallback_cannot_return_notes_without_an_unused_approval(store, spent):
    async with _client() as client:
        agent, page_id, answer = await proposed_send(client=client, store=store)
        ask_id = answer["reopen"]["ask_id"]
        if spent:
            await reopened_with_go(client=client, store=store, agent=agent, answer=answer)
        write_page(db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id,
                   session_id=agent.session_id, flow_agent="start_work", harness="claude_code",
                   work_item_id=store.work_item_id, kind="findings", title="Clock test",
                   markdown="The clock stopped.", page_id=page_id, base_version=get_page(
                       db_uri=store.db_uri, owner_user_id=OWNER, page_id=page_id,
                   ).version)
        response = await client.post(FACTORY_TRAY_REOPEN_PATH.format(send_id=answer["send_id"]), headers=TRAY,
                                     json={"attempt_id": "ra_" + "d" * 32})
        assert response.status_code == 409
        assert response.json()["detail"] == ("go_used" if spent else "reopen_unavailable")
        assert _send(store=store, send_id=answer["send_id"]).state == "proposed"
        assert (_ask(store=store, ask_id=ask_id).go_used_at is not None) == spent


async def test_a_page_keeps_its_reopen_until_permanent_deletion(store):
    from cowork.factory.library import move_to_trash
    from cowork.factory.models import FactoryWorkItemRow, LibraryPageRow

    async with _client() as client:
        agent, page_id, answer = await proposed_send(client=client, store=store)
        with write_transaction(db_uri=store.db_uri) as session:
            page = session.get(LibraryPageRow, page_id)
            assert not move_to_trash(session=session, page=page, at=datetime.now(UTC))
            session.get(FactoryWorkItemRow, store.work_item_id).state = "done"
            assert move_to_trash(session=session, page=page, at=datetime.now(UTC))
        await reopened_with_go(client=client, store=store, agent=agent, answer=answer)
        assert _ask(store=store, ask_id=answer["reopen"]["ask_id"]).go_used_at is not None
