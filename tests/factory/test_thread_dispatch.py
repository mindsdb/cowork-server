"""Passage replies go through the same recipient, handoff and answer paths as a Library send."""

from uuid import uuid4

import pytest

from cowork.factory import tray
from cowork.factory.contract import (
    FACTORY_TRAY_COORDINATOR_PATH,
    FACTORY_TRAY_DELIVERY_PATH,
    FACTORY_TRAY_NOTE_PATH,
    FACTORY_TRAY_SEND_PATH,
)
from cowork.factory.library_contracts import Anchor
from cowork.factory.library_threads import LibraryThread, ThreadCreate, create_thread, list_threads
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import LibraryPageRow, LibraryTrayNoteRow
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_tray_routes import _age, _coordinator, _stored
from tests.factory.tray_setup import (
    MAIN,
    OWNER,
    PROJECT,
    WINDOW,
    WRITER,
    WRITER_NAME,
    add_note,
    exit_writer,
    hook,
    hook_capability,
    note_body,
    ready_writer,
    release,
    send,
    sends,
    set_state,
    tray_events,
    tray_notes,
    write,
    written,
)


@pytest.fixture
def page(*, factory_home, library_api, handoff_held):
    run_factory_migrations(db_uri=factory_home.db_uri)
    return write(db_uri=factory_home.db_uri).page_id


@pytest.fixture
def thread(*, factory_home, page):
    return create_thread(
        db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=page,
        create=ThreadCreate(
            request_id=uuid4(), anchor=Anchor.model_validate(note_body(page_id=page)["anchor"]), text="Local only",
        ),
    )


def _thread(*, db_uri, page) -> LibraryThread:
    [thread] = list_threads(db_uri=db_uri, owner_user_id=OWNER, page_id=page)
    return thread


def _body(*, thread: LibraryThread, to="writer", **fields) -> dict:
    return {
        "page_id": thread.page_id, "to": to, "notes": [],
        "thread_reply": {
            "thread_id": thread.thread_id, "revision": thread.revision, "version": thread.anchor.version,
            "line": thread.anchor.block_line, "text": "How far?", "to": to, "request_id": str(uuid4()), **fields,
        },
    }


def _reply(*, client, body) -> dict:
    response = client.post(FACTORY_TRAY_SEND_PATH, headers=MAIN, json=body)
    assert response.status_code == 200, response.text
    return response.json()


def test_only_the_explicit_reply_goes_to_the_writer_once_and_the_answer_joins_it(
    *, factory_home, library_api, page, thread, monkeypatch,
):
    db_uri = factory_home.db_uri
    seq = ready_writer(db_uri=db_uri)
    cap = hook_capability(db_uri=db_uri, seq=seq)
    hook(capability=cap, kind="SessionStart", source="startup")
    hook(capability=cap, kind="UserPromptSubmit", prompt="Write the clock report.", prompt_id="p-0")
    hook(capability=cap, kind="Stop", last_assistant_message="Saved it.")
    set_state(db_uri=db_uri, state="idle")
    body = _body(thread=thread)
    sent = _reply(client=library_api, body=body)
    assert (sent["delivered"], sent["session_id"]) == ("to_type", WRITER)
    prompt = "".join(part["text"] for part in sent["parts"])
    assert thread.anchor.quote in prompt and "How far?" in prompt and "Local only" not in prompt

    monkeypatch.setattr(tray, "check_page_file", lambda **_: "pending")
    receipt = _reply(client=library_api, body=body)
    assert (receipt["send_id"], receipt["delivered"], receipt["parts"]) == (
        sent["send_id"], "already_dispatched", [],
    )
    changed = {**body, "thread_reply": {**body["thread_reply"], "text": "Another question"}}
    refused = library_api.post(FACTORY_TRAY_SEND_PATH, headers=MAIN, json=changed)
    assert (refused.status_code, refused.json()["detail"]) == (409, "request_conflict")
    assert tray_events(db_uri=db_uri) == [(sent["send_id"], "sending", None, "window")]

    delivery = FACTORY_TRAY_DELIVERY_PATH.format(send_id=sent["send_id"])
    assert library_api.post(delivery, json=written(), headers=MAIN).json()["state"] == "typed"
    hook(capability=cap, kind="UserPromptSubmit", prompt=prompt, prompt_id="p-1")
    hook(capability=cap, kind="Stop", last_assistant_message="Two seconds.")
    joined = _thread(db_uri=db_uri, page=page)
    assert (joined.thread_id, joined.send_ids) == (thread.thread_id, [sent["send_id"]])
    assert [(e.author, e.text, e.send_id) for e in joined.entries] == [
        ("user", "Local only", None), ("user", "How far?", sent["send_id"]),
        (WRITER_NAME, "Two seconds.", sent["send_id"]),
    ]


def test_a_refused_reply_leaves_no_snapshot_or_send(*, factory_home, library_api, page, thread):
    db_uri = factory_home.db_uri
    ready_writer(db_uri=db_uri)
    body = _body(thread=thread)
    for headers in ({}, WINDOW):
        assert library_api.post(FACTORY_TRAY_SEND_PATH, headers=headers, json=body).status_code == 403
    for invalid in (
        {**body, "to": "coordinator"}, {**body, "summary": "Extra"}, {**body, "intent": "start_line"},
        {**body, "notes": [{"note_id": "foreign", "line": 3, "resolved_version": 1, "number": 1}]},
        _body(thread=thread, session=WRITER), _body(thread=thread, line=True), _body(thread=thread, text="   "),
    ):
        assert library_api.post(FACTORY_TRAY_SEND_PATH, headers=MAIN, json=invalid).status_code == 422
    stale = library_api.post(FACTORY_TRAY_SEND_PATH, headers=MAIN, json=_body(thread=thread, version=2))
    assert (stale.status_code, stale.headers["X-Cowork-Reason"], stale.json()) == (422, "stale_passage", {"notes": []})
    conflict = library_api.post(FACTORY_TRAY_SEND_PATH, headers=MAIN, json=_body(thread=thread, revision=2))
    assert (conflict.status_code, conflict.json()["detail"]) == (409, "request_conflict")
    unavailable = library_api.post(FACTORY_TRAY_SEND_PATH, headers=MAIN, json=_body(thread=thread, to="coordinator"))
    assert (unavailable.status_code, unavailable.headers["X-Cowork-Reason"]) == (422, "no_coordinator")
    assert _thread(db_uri=db_uri, page=page) == thread
    assert tray_events(db_uri=db_uri) == []
    with read_transaction(db_uri=db_uri) as session:
        assert session.exec(LibraryTrayNoteRow.__table__.select()).first() is None


@pytest.mark.parametrize("blocked", [False, True])
def test_only_main_still_waiting_for_the_reply_can_recover_the_handoff(
    *, factory_home, library_api, page, thread, blocked,
):
    db_uri = factory_home.db_uri
    ready_writer(db_uri=db_uri)
    if blocked:
        set_state(db_uri=db_uri, state="needs_you", blocking=True)
    attempt = "ra_" + "1" * 32
    body = _body(thread=thread, handoff_attempt=attempt)
    first = _reply(client=library_api, body=body)
    recovered = _reply(client=library_api, body=body)
    assert recovered == first
    assert recovered["delivered"] == ("queued" if blocked else "to_type")
    assert recovered["parts"]
    assert _thread(db_uri=db_uri, page=page).send_ids == [first["send_id"]]

    # Main consumed the response, but the renderer did not hear back. Its new
    # transport attempt can never authorize a second Enter or queue registration.
    seen = _reply(client=library_api, body={
        **body, "thread_reply": {**body["thread_reply"], "handoff_attempt": "ra_" + "2" * 32},
    })
    assert (seen["send_id"], seen["delivered"], seen["parts"]) == (first["send_id"], "already_dispatched", [])
    if blocked:
        set_state(db_uri=db_uri, state="idle")
        available = release(client=library_api, send_id=first["send_id"])
        assert available.json()["delivered"] == "to_type"
        assert available.json()["parts"] == first["parts"]
    path = FACTORY_TRAY_DELIVERY_PATH.format(send_id=first["send_id"])
    assert library_api.post(path, headers=MAIN, json=written()).json()["state"] == "typed"
    assert _reply(client=library_api, body=body)["delivered"] == "already_dispatched"


@pytest.mark.parametrize("blocked", [False, True])
def test_a_new_main_cannot_retype_an_unacknowledged_reply_after_restart(
    *, factory_home, library_api, page, thread, blocked,
):
    db_uri = factory_home.db_uri
    ready_writer(db_uri=db_uri)
    if blocked:
        set_state(db_uri=db_uri, state="needs_you", blocking=True)
    body = _body(thread=thread, handoff_attempt="ra_" + "1" * 32)
    send_id = _reply(client=library_api, body=body)["send_id"]

    # The old process died before recording a delivery. Its transport token
    # died with it. The new process may see the receipt but cannot authorize Enter.
    body["thread_reply"]["handoff_attempt"] = "ra_" + "2" * 32
    receipt = _reply(client=library_api, body=body)
    assert (receipt["send_id"], receipt["delivered"], receipt["parts"]) == (send_id, "already_dispatched", [])
    if blocked:
        # The new queue's startRead posts this delivery for every unclaimed tray send.
        route = FACTORY_TRAY_DELIVERY_PATH.format(send_id=send_id)
        assert library_api.post(route, headers=MAIN, json={"result": "removed", "reason": "restarted"}).status_code == 200
    else:
        _age(factory_home=factory_home, send_id=send_id, seconds=121)
        sends(client=library_api, page_id=page)
    returned = _stored(factory_home=factory_home, send_id=send_id)
    assert (returned.state, returned.reason) == ("returned", "restarted" if blocked else "not_delivered")
    recovered = _thread(db_uri=db_uri, page=page)
    assert recovered.send_ids == [send_id]
    assert recovered.entries[-1].text == body["thread_reply"]["text"]
    assert recovered.resolve_wait is None
    assert _reply(client=library_api, body=body)["delivered"] == "already_dispatched"


def test_a_returned_reply_keeps_its_snapshot_out_of_the_tray(*, factory_home, library_api, page, thread):
    db_uri = factory_home.db_uri
    ready_writer(db_uri=db_uri)
    write(db_uri=db_uri, base_version=1, markdown="# Clock test\n\nIntro\n\nThe clock drifts.\n")
    sent = _reply(client=library_api, body=_body(thread=thread, version=2, line=5))
    [row] = sends(client=library_api, page_id=page)
    [note] = row["sent_notes"]
    delivery = FACTORY_TRAY_DELIVERY_PATH.format(send_id=sent["send_id"])
    returned = library_api.post(delivery, headers=MAIN, json={"result": "queued", "reason": "not_delivered"})
    assert returned.json()["state"] == "returned"
    assert tray_notes(client=library_api, page_id=page) == []
    assert _thread(db_uri=db_uri, page=page).send_ids == [sent["send_id"]]
    delete = library_api.delete(FACTORY_TRAY_NOTE_PATH.format(note_id=note["note_id"]), headers=WINDOW)
    again = send(client=library_api, page_id=page, notes=[note], version=2, line=5)
    for refused in (delete, again):
        assert (refused.status_code, refused.json()["detail"]) == (409, "note_not_in_tray")
    read = tray.read_send_notes(
        db_uri=db_uri, owner_user_id=OWNER, project_id=PROJECT, session_id=WRITER, send_id=sent["send_id"], cursor=None,
    )
    [snapshot] = read.notes
    assert (snapshot.version, snapshot.line, snapshot.quote, snapshot.note) == (2, 5, "The clock drifts.", "How far?")


def test_ended_writer_requires_explicit_transfer_and_only_the_recipient_reads(
    *, factory_home, library_api, page, thread,
):
    db_uri = factory_home.db_uri
    exit_writer(db_uri=db_uri, seq=ready_writer(db_uri=db_uri), exit_code=0)
    coord = _coordinator(db_uri=db_uri)
    proposed = _reply(client=library_api, body=_body(thread=thread))
    assert (proposed["delivered"], proposed["session_id"], proposed["parts"]) == ("proposed", WRITER, [])

    def read(recipient):
        return tray.read_send_notes(
            db_uri=db_uri, owner_user_id=OWNER, project_id=PROJECT, session_id=recipient,
            send_id=proposed["send_id"], cursor=None,
        )

    before = read(WRITER)
    assert before.notes[0].note == "How far?" and read(coord) is None
    path = FACTORY_TRAY_COORDINATOR_PATH.format(send_id=proposed["send_id"])
    moved = library_api.post(path, headers=MAIN, json={"attempt_id": "ra_" + "a" * 32})
    assert moved.json()["session_id"] == coord
    assert read(WRITER) is None and read(coord) == before
    current = _thread(db_uri=db_uri, page=page)
    assert (current.to, current.send_ids) == ("coordinator", [proposed["send_id"]])
    back = _reply(client=library_api, body=_body(thread=current, to="writer", text="Have another look."))
    assert (back["delivered"], back["session_id"]) == ("proposed", WRITER)


@pytest.mark.parametrize(("blocking", "watch", "reason"), [(True, "full", "needs_you"), (False, "none", "no_input_state")])
def test_writerless_page_uses_the_coordinators_input_gate(
    *, factory_home, library_api, page, thread, blocking, watch, reason,
):
    db_uri = factory_home.db_uri
    with write_transaction(db_uri=db_uri) as session:
        row = session.get(LibraryPageRow, page)
        row.writer_session_id = None
        session.add(row)
    coord = _coordinator(db_uri=db_uri)
    set_state(db_uri=db_uri, state="idle", watch_level=watch, blocking=blocking, session_id=coord)
    refused = library_api.post(FACTORY_TRAY_SEND_PATH, headers=MAIN, json=_body(thread=thread))
    assert refused.headers["X-Cowork-Reason"] == "no_writer"
    queued = _reply(client=library_api, body=_body(thread=thread, to="coordinator"))
    assert (queued["session_id"], queued["delivered"], queued["reason"]) == (coord, "queued", reason)
    assert _thread(db_uri=db_uri, page=page).resolve_wait == "queued"
    delivery = FACTORY_TRAY_DELIVERY_PATH.format(send_id=queued["send_id"])
    removed = library_api.post(delivery, headers=MAIN, json={"result": "removed", "reason": "removed_by_user"})
    assert removed.json()["state"] == "returned"
    assert tray_notes(client=library_api, page_id=page) == []
    current = _thread(db_uri=db_uri, page=page)
    assert current.resolve_wait is None and current.send_ids == [queued["send_id"]]


def test_reply_to_a_tray_send_stays_on_its_original_thread(*, factory_home, library_api, page):
    db_uri = factory_home.db_uri
    ready_writer(db_uri=db_uri)
    added = add_note(client=library_api, page_id=page)
    root = send(client=library_api, page_id=page, notes=[added]).json()
    thread = _thread(db_uri=db_uri, page=page)
    assert thread.thread_id == root["send_id"]
    sent = _reply(client=library_api, body=_body(thread=thread))
    joined = _thread(db_uri=db_uri, page=page)
    assert joined.send_ids == [root["send_id"], sent["send_id"]]
    assert [entry.text for entry in joined.entries] == [added["note"], "How far?"]
