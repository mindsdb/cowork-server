"""A tray send to an ended writer waits, Proposed, for the user's go to reopen that writer, through the real app.

The writer is a Claude Code agent that End agent ended. Its send's notes leave the tray, and its ``writer_reopen``
ask shows on the send's Sent row alone. Resolve, Back to tray and Send to the coordinator each take the send out of
Proposed and withdraw that ask. A missing transcript turns Reopen off. The window's Reopen records the go, and
desktop main's reopen uses it once: a Claude Code writer takes the notes as its prompt, whose read the first prompt
records, and a Codex tab's send joins the send queue. A reopened launch that ends before that read moves the send to
Needs attention.
"""

from datetime import UTC, datetime

import httpx
import pytest
from cowork import app_secret
from cowork.factory import events as ev
from cowork.factory.contract import (
    FACTORY_SIGNED_IN_HEADER,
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
from cowork.factory.library import write_page
from cowork.factory.models import AskRow, FactorySessionRow, LibraryTraySendRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.tray_reopen import REOPEN_WITHDRAW_REASON, reopen_go_recorded, reopen_pending
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_codex_tab import CODEX_CONVERSATION, codex_launched, codex_spawn, exit_tab, telemetry_started
from tests.factory.test_hosted_tab_relaunch import Agent, exited, launched, relaunch, seq_headers, spawned, started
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
    added = await client.post(FACTORY_TRAY_NOTES_PATH, json=note_body(page_id=page_id), headers=TRAY)
    assert added.status_code == 201, added.text
    return added.json()


async def send_notes(*, client: httpx.AsyncClient, page_id: str, notes: list[dict]) -> httpx.Response:
    return await client.post(FACTORY_TRAY_SEND_PATH, headers=TRAY, json={
        "page_id": page_id, "to": "writer",
        "notes": [{"note_id": note["note_id"], "resolved_version": 1, "line": 3, "number": number}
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
    """The user's go recorded and the launch that reopens the writer using it, as the reopen's relaunch does."""
    with write_transaction(db_uri=store.db_uri) as db:
        ask = db.get(AskRow, ask_id)
        now = datetime.now(UTC)
        ask.state, ask.decision, ask.go_by, ask.go_recorded_at, ask.go_used_at = "answered", "reopen", "click", now, now
        db.add(ask)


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


async def test_a_missing_transcript_at_reopen_marks_the_ended_row_and_turns_that_sends_reopen_off(store):
    async with _client() as client:
        agent, page_id = await ended_writer(client=client, store=store)
        path = SESSION_RESUME_MISSING_TRANSCRIPT_PATH.format(session_id=agent.session_id)
        evidence = {"launch_seq": agent.launch_seq, "harness_session_id": agent.conversation}
        # An ended agent no send waits on takes no such report, as before.
        early = await client.post(path, json=evidence, headers=START_HEADERS)
        assert (early.status_code, early.json()["detail"]) == (409, "resume_changed")
        note = await add_note(client=client, page_id=page_id)
        answer = (await send_notes(client=client, page_id=page_id, notes=[note])).json()
        # The window's Reopen records the go, then desktop main's check finds the transcript gone.
        assert (await give_go(client=client, store=store, ask_id=answer["reopen"]["ask_id"])).status_code == 200
        for _ in range(2):
            marked = await client.post(path, json=evidence, headers=START_HEADERS)
            assert marked.status_code == 204, marked.text
        projection = _row(store=store, session_id=agent.session_id).projection
        assert (projection["state"], projection["line_code"], projection["action_code"]) == (
            "done", "transcript_missing", None,
        )
        (row,) = await listed_sends(client=client, page_id=page_id)
        assert row["reopen"] == {**answer["reopen"], "go": "recorded", "off": "transcript_missing"}
        # A later send offers Reopen, so a transcript that came back reopens; its own Reopen checks again.
        again = (await send_notes(client=client, page_id=page_id, notes=[await add_note(client=client, page_id=page_id)])).json()
        assert again["reopen"].get("off") is None
        assert (await give_go(client=client, store=store, ask_id=again["reopen"]["ask_id"])).status_code == 200
        later = next(sent for sent in await listed_sends(client=client, page_id=page_id) if sent["send_id"] == again["send_id"])
        assert later["reopen"]["off"] == "transcript_missing"


async def reopened(*, client: httpx.AsyncClient, store: Store, agent: Agent) -> int:
    """The writer's reopen launch, its process registered and started; the launch's seq."""
    answer = await relaunch(client=client, session_id=agent.session_id, intent="reopen", seq=agent.launch_seq)
    assert answer.status_code == 200, answer.text
    seq = answer.json()["launch_seq"]
    await spawned(client=client, agent=agent, seq=seq)
    started(store=store, agent=agent, work_item_id=store.work_item_id)
    return seq


async def test_the_reopened_writers_first_prompt_reads_the_proposed_send(store):
    async with _client() as client:
        agent, page_id, answer = await proposed_send(client=client, store=store)
        message = "".join(part["text"] for part in _send(store=store, send_id=answer["send_id"]).parts)
        seq = await reopened(client=client, store=store, agent=agent)
        capability = hook_capability(db_uri=store.db_uri, seq=seq, session_id=agent.session_id)
        # The reopen's own launch never moved the send, and a prompt before the go is used reads nothing.
        assert _send(store=store, send_id=answer["send_id"]).state == "proposed"
        hook(capability=capability, kind="UserPromptSubmit", prompt=message, prompt_id="p-early",
             session_id=agent.conversation)
        hook(capability=capability, kind="Stop", last_assistant_message="Read it.", session_id=agent.conversation)
        assert _send(store=store, send_id=answer["send_id"]).state == "proposed"
        use_go(store=store, ask_id=answer["reopen"]["ask_id"])
        (row,) = await listed_sends(client=client, page_id=page_id)
        assert row["reopen"]["go"] == "used"
        hook(capability=capability, kind="UserPromptSubmit", prompt=message, prompt_id="p-1", session_id=agent.conversation)
        stored = _send(store=store, send_id=answer["send_id"])
        assert (stored.state, stored.reading_prompt_id) == ("read", "p-1")
        (row,) = await listed_sends(client=client, page_id=page_id)
        assert (row["state"], row.get("reopen")) == ("read", None)


@pytest.mark.parametrize("go_used", [True, False], ids=["go-used", "go-unused"])
async def test_a_reopened_launch_that_ends_before_its_prompt_moves_only_a_used_go_to_needs_attention(store, go_used):
    async with _client() as client:
        agent, _, answer = await proposed_send(client=client, store=store)
        if go_used:
            use_go(store=store, ask_id=answer["reopen"]["ask_id"])
        seq = await reopened(client=client, store=store, agent=agent)
        await exited(client=client, agent=agent, quitting=False, seq=seq, exit_code=1)
        stored = _send(store=store, send_id=answer["send_id"])
        assert (stored.state, stored.reason) == (("needs_attention", "writer_ended") if go_used else ("proposed", None))
        if not go_used:
            assert _ask(store=store, ask_id=answer["reopen"]["ask_id"]).state == "open"


async def test_a_retry_after_a_reopen_that_ended_unread_waits_proposed_on_a_new_go(store):
    from cowork.factory.contract import FACTORY_TRAY_RETRY_PATH

    async with _client() as client:
        agent, page_id, answer = await proposed_send(client=client, store=store)
        use_go(store=store, ask_id=answer["reopen"]["ask_id"])
        seq = await reopened(client=client, store=store, agent=agent)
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


async def reopen_writer(*, client: httpx.AsyncClient, session_id: str, seq: int, send_id: str) -> httpx.Response:
    return await client.post(HOSTED_TAB_REOPEN_PATH.format(session_id=session_id), headers=seq_headers(seq=seq), json={
        "send_id": send_id, "harness_version": HARNESS_VERSION, "telemetry": "cowork",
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


async def test_a_go_whose_send_was_resolved_launches_nothing(store):
    async with _client() as client:
        agent, _, answer = await proposed_send(client=client, store=store)
        assert (await give_go(client=client, store=store, ask_id=answer["reopen"]["ask_id"])).status_code == 200
        resolved = await client.post(FACTORY_TRAY_RESOLVE_PATH.replace("{send_id}", answer["send_id"]), headers=TRAY)
        assert resolved.status_code == 200, resolved.text
        with read_transaction(db_uri=store.db_uri) as db:
            assert not reopen_go_recorded(session=db, owner=OWNER, session_id=agent.session_id)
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


async def test_a_codex_tab_reopen_takes_the_notes_as_its_prompt_and_its_first_prompt_reads_them(store):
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
        note = await add_note(client=client, page_id=page.page_id)
        answer = (await send_notes(client=client, page_id=page.page_id, notes=[note])).json()
        assert (answer["delivered"], answer["harness"]) == ("proposed", "codex_tab")
        assert (await give_go(client=client, store=store, ask_id=answer["reopen"]["ask_id"])).status_code == 200
        reopened_answer = await reopen_writer(client=client, session_id=session_id, seq=seq, send_id=answer["send_id"])
        assert reopened_answer.status_code == 200, reopened_answer.text
        launch, send = reopened_answer.json()["launch"], reopened_answer.json()["send"]
        assert (launch["harness"], launch["harness_session_id"]) == ("codex_tab", CODEX_CONVERSATION)
        assert (send["delivered"], send["reason"]) == ("proposed", None)
        message = "".join(part["text"] for part in send["parts"])
        assert message.startswith(answer["send_id"] + ":")
        assert _send(store=store, send_id=answer["send_id"]).state == "proposed"
        reopen_seq = launch["launch_seq"]
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=reopen_seq),
                               json=codex_spawn())
        assert put.status_code == 204, put.text
        telemetry_started(store, session_id=session_id, seq=reopen_seq)
        codex_hook(store=store, session_id=session_id, seq=reopen_seq, name="UserPromptSubmit", turn_id="turn-1",
                   prompt=message)
        assert _send(store=store, send_id=answer["send_id"]).state == "read"
