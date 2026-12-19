"""A records delete of a page's writer keeps the tray's sends to it and their
notes, and closes for good each send that may still change: an answered one
is resolved, every other open one returns its notes to the tray, and a
returned one that may still read closes. Nothing that lands after the delete
changes them, and a delete applied again finds nothing of the writer's left."""

import json
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlmodel import col, select

from cowork.factory.contract import FACTORY_TRAY_NOTES_PATH
from cowork.factory.event_stream import append_event
from cowork.factory.events import END_AGENT_REASON, ReasonData, SessionEnded
from cowork.factory.models import AskRow, FactoryEventRow, FactoryHostedTab, LibraryTrayNoteRow, LibraryTraySendNoteRow
from cowork.factory.records_delete import DELETIONS_LOG, delete_agent_records, delete_all_records
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_tray_back_to_tray import _back, _in
from tests.factory.test_tray_joins import (
    _delivery,
    _prompt,
    _read_at_a_fresh_prompt,
    _resolve,
    _send,
    _working_send,
    writer,  # noqa: F401
)
from tests.factory.tray_setup import (
    MAIN,
    OWNER,
    PROJECT,
    WINDOW,
    WRITER,
    add_note,
    hook,
    send,
    sends,
    set_state,
    tray_events,
    tray_notes,
    written,
)

#: Every state a send may still change in, with what the delete leaves:
#: its state, its reason, and whether its notes come back to the tray.
CLOSES = {
    "proposed": ("returned", "not_delivered", True),
    # Desktop main's queue holds it; its next release is refused, and desktop main drops it.
    "queued": ("returned", "not_delivered", True),
    "sending": ("returned", "not_delivered", True),
    "typed": ("returned", "not_delivered", True),
    "next_step": ("returned", "not_delivered", True),
    "read": ("returned", "not_delivered", True),
    # Its reading turn ended with no reply, so nothing settled it.
    "read_no_reply": ("returned", "not_delivered", True),
    "answered": ("resolved", None, False),
    # The user's Up took the queued message back, and the user may submit it again.
    "taken_back": ("returned", "taken_back", True),
}


def _open_send(*, state: str, factory_home, library_api, page_id: str, capability, start: datetime) -> dict:
    """A send to the writer in ``state``, the writer's turn ``p-1`` started at ``start``."""
    if state == "proposed":
        with write_transaction(db_uri=factory_home.db_uri) as session:
            tab = session.get(FactoryHostedTab, WRITER)
            tab.pid, tab.closed_at = None, datetime.now(UTC)
        append_event(db_uri=factory_home.db_uri, event=SessionEnded(
            user_id=OWNER, project_id=PROJECT, session_id=WRITER, work_item_id="wi_12", harness="claude_code",
            source="launcher", data=ReasonData(reason=END_AGENT_REASON),
        ))
        answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)])
        assert answer.json()["delivered"] == "proposed"
        assert answer.json()["reopen"]["go"] == "open"
        return answer.json()
    if state in ("sending", "queued"):
        if state == "queued":
            set_state(db_uri=factory_home.db_uri, state="needs_you")
        answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)])
        assert answer.json()["delivered"] == ("queued" if state == "queued" else "to_type")
        return answer.json()
    if state == "read_no_reply":
        answer = _read_at_a_fresh_prompt(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                         capability=capability, at=start)
        hook(capability=capability, kind="Stop", last_assistant_message="", prompt_id="p-1",
             received_at=start + timedelta(seconds=2))
        return answer
    if state == "taken_back":
        answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                               capability=capability, at=start)
        taken = library_api.post(_delivery(send_id=answer["send_id"]), json={
            "result": "taken_back", "at": (start + timedelta(seconds=1)).isoformat(), "evidence": "queued",
        }, headers=MAIN)
        assert (taken.json()["state"], taken.json()["reason"], taken.json()["closed"]) == (
            "returned", "taken_back", False,
        )
        return answer
    return _in(state=state, factory_home=factory_home, library_api=library_api, page_id=page_id,
               capability=capability, start=start)


def _delete(*, operation: str, factory_home, state: str) -> None:
    """The writer's records go: Settings' Delete all while it runs, or its row's Delete records once it stopped."""
    if operation == "all":
        delete_all_records(db_uri=factory_home.db_uri, user_id=OWNER)
    else:
        if state != "proposed":
            set_state(db_uri=factory_home.db_uri, state="stopped")
        delete_agent_records(db_uri=factory_home.db_uri, user_id=OWNER, session_id=WRITER)


def _deleted_sessions(*, factory_home) -> list[str]:
    log = factory_home.database.with_name(DELETIONS_LOG)
    return [json.loads(line)["session_id"] for line in log.read_text().splitlines()] if log.exists() else []


def _turn_events(*, factory_home) -> int:
    with read_transaction(db_uri=factory_home.db_uri) as session:
        return len(session.exec(select(FactoryEventRow.seq).where(
            FactoryEventRow.session_id == WRITER, col(FactoryEventRow.kind).in_(("turn.started", "turn.ended")),
        )).all())


def _returned_reason(*, client: TestClient, page_id: str) -> str | None:
    returned = client.get(FACTORY_TRAY_NOTES_PATH, params={"page_id": page_id}).json()["returned"]
    return returned["reason"] if returned is not None else None


@pytest.mark.parametrize("operation", ["all", "row"])
@pytest.mark.parametrize("state", sorted(CLOSES))
def test_a_records_delete_closes_each_send_that_may_still_change_and_keeps_its_notes(
    *, factory_home, library_api, writer, state, operation,
):
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _open_send(state=state, factory_home=factory_home, library_api=library_api, page_id=page_id,
                        capability=capability, start=start)
    send_id = answer["send_id"]
    before = _send(factory_home=factory_home, send_id=send_id)
    assert [row["send_id"] for row in sends(client=library_api, page_id=page_id)] == [send_id]
    events = tray_events(db_uri=factory_home.db_uri)

    _delete(operation=operation, factory_home=factory_home, state=state)

    assert _deleted_sessions(factory_home=factory_home) == [WRITER]
    assert _turn_events(factory_home=factory_home) == 0
    stored = _send(factory_home=factory_home, send_id=send_id)
    state_after, reason_after, in_tray = CLOSES[state]
    assert (stored.state, stored.reason) == (state_after, reason_after)
    # No send to the writer is left for desktop main's watch.
    assert sends(client=library_api, page_id=page_id) == []
    notes = tray_notes(client=library_api, page_id=page_id)
    assert len(notes) == (1 if in_tray else 0)
    # The person's notes stay, and the send still carries each of them.
    with read_transaction(db_uri=factory_home.db_uri) as session:
        if state == "proposed":
            assert before.reopen_ask_id == answer["reopen"]["ask_id"]
            assert session.get(AskRow, before.reopen_ask_id).state == "withdrawn"
        assert len(session.exec(select(LibraryTrayNoteRow.note_id)).all()) == 1
        assert len(session.exec(select(LibraryTraySendNoteRow.note_id).where(
            LibraryTraySendNoteRow.send_id == send_id,
        )).all()) == 1
    # The change events from before the delete stay, and the window gets one for each send the delete moved.
    after = tray_events(db_uri=factory_home.db_uri)
    assert after[:len(events)] == events
    if state == "taken_back":
        assert after == events
        assert stored.closed_at is not None
    else:
        assert after[len(events):] == [(send_id, state_after, reason_after, "sidecar")]
    if state == "answered":
        assert (stored.reply, stored.resolved_at is not None) == (before.reply, True)
        listed = sends(client=library_api, page_id=page_id, open=False)
        assert [(row["send_id"], row["state"], row["reply"], row["closed"]) for row in listed] == [
            (send_id, "resolved", before.reply, True),
        ]
    else:
        assert _returned_reason(client=library_api, page_id=page_id) == reason_after
    if reason_after == "not_delivered":
        assert (stored.read_at, stored.reading_turn_index, stored.reading_prompt_id, stored.entered_at) == (
            None, None, None, None,
        )


@pytest.mark.parametrize("state", sorted(CLOSES))
def test_nothing_that_lands_after_a_records_delete_changes_a_send_it_closed(
    *, factory_home, library_api, writer, state,
):
    """The user's submit of the same message, the old turn's Stop and desktop
    main's typing report each answer the send as it stands: its notes stay
    where the delete left them, and the writer may get them twice."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _open_send(state=state, factory_home=factory_home, library_api=library_api, page_id=page_id,
                        capability=capability, start=start)
    send_id = answer["send_id"]
    delete_all_records(db_uri=factory_home.db_uri, user_id=OWNER)
    stored = _send(factory_home=factory_home, send_id=send_id)
    notes = tray_notes(client=library_api, page_id=page_id)
    events = tray_events(db_uri=factory_home.db_uri)
    later = datetime.now(UTC) + timedelta(seconds=3)

    # A Proposed answer types nothing. Send the actual stored message in the late hook.
    prompt = "".join(part["text"] for part in stored.parts) if state == "proposed" else _prompt(answer=answer)
    hook(capability=capability, kind="UserPromptSubmit", prompt=prompt, prompt_id="p-9",
         received_at=later, started_at=later - timedelta(milliseconds=5))
    hook(capability=capability, kind="Stop", last_assistant_message="A late reply.", prompt_id="p-9",
         received_at=later + timedelta(seconds=1))
    report = library_api.post(_delivery(send_id=send_id), json=written(), headers=MAIN)
    assert (report.status_code, report.json()["state"], report.json()["closed"]) == (200, stored.state, True)

    after = _send(factory_home=factory_home, send_id=send_id)
    assert (after.state, after.reason, after.reply, after.read_at) == (
        stored.state, stored.reason, stored.reply, stored.read_at,
    )
    assert tray_notes(client=library_api, page_id=page_id) == notes
    assert tray_events(db_uri=factory_home.db_uri) == events


def test_a_records_delete_applied_again_finds_nothing_of_the_writer_s_left(*, factory_home, library_api, writer):
    """The delete keeps the change events of the sends it closed, so a second
    Delete all neither deletes nor logs the writer again."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _in(state="read", factory_home=factory_home, library_api=library_api, page_id=page_id,
                 capability=capability, start=start)
    delete_all_records(db_uri=factory_home.db_uri, user_id=OWNER)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    events = tray_events(db_uri=factory_home.db_uri)
    assert events[-1] == (answer["send_id"], "returned", "not_delivered", "sidecar")

    delete_all_records(db_uri=factory_home.db_uri, user_id=OWNER)

    assert _deleted_sessions(factory_home=factory_home) == [WRITER]
    assert tray_events(db_uri=factory_home.db_uri) == events
    assert _send(factory_home=factory_home, send_id=answer["send_id"]) == stored


def test_a_records_delete_leaves_a_closed_send_as_it_stands(*, factory_home, library_api, writer):
    """A resolved send and a send taken back with Back to tray stay as the
    Sent tab lists them, with their notes out of the tray and in it as before."""
    page_id, capability = writer
    start = datetime.now(UTC)
    resolved = _in(state="answered", factory_home=factory_home, library_api=library_api, page_id=page_id,
                   capability=capability, start=start)
    assert library_api.post(_resolve(send_id=resolved["send_id"]), headers=WINDOW).json()["state"] == "resolved"
    typed = _in(state="typed", factory_home=factory_home, library_api=library_api, page_id=page_id,
                capability=capability, start=start)
    back = _back(library_api=library_api, send_id=typed["send_id"])
    assert (back.json()["state"], back.json()["reason"]) == ("returned", "taken_back_by_user")
    listed = sends(client=library_api, page_id=page_id, open=False)
    notes = tray_notes(client=library_api, page_id=page_id)
    events = tray_events(db_uri=factory_home.db_uri)
    rows = {send_id: _send(factory_home=factory_home, send_id=send_id)
            for send_id in (resolved["send_id"], typed["send_id"])}

    delete_all_records(db_uri=factory_home.db_uri, user_id=OWNER)

    assert sends(client=library_api, page_id=page_id, open=False) == listed
    assert tray_notes(client=library_api, page_id=page_id) == notes
    assert tray_events(db_uri=factory_home.db_uri) == events
    assert {send_id: _send(factory_home=factory_home, send_id=send_id) for send_id in rows} == rows


def test_deleting_an_archived_page_withdraws_its_proposed_sends_ask(factory_home, library_api, writer):
    from cowork.factory.library import move_to_trash
    from cowork.factory.library_purge import delete_archived_page
    from cowork.factory.models import LibraryPageRow

    page_id, capability = writer
    answer = _open_send(state="proposed", factory_home=factory_home, library_api=library_api, page_id=page_id,
                        capability=capability, start=datetime.now(UTC))
    ask_id = answer["reopen"]["ask_id"]
    with write_transaction(db_uri=factory_home.db_uri) as session:
        assert move_to_trash(session=session, page=session.get(LibraryPageRow, page_id), at=datetime.now(UTC))
    with write_transaction(db_uri=factory_home.db_uri) as session:
        assert session.get(AskRow, ask_id).state == "open"
        assert delete_archived_page(session=session, page_id=page_id, keep_file=False)
    with read_transaction(db_uri=factory_home.db_uri) as session:
        assert session.get(AskRow, ask_id).state == "withdrawn"
