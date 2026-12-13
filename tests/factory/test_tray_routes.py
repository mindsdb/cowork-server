"""The Library tray's routes: notes, sends, deliveries and resolves, their guards, and the writer's state."""

import ast
import errno
import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import get_args

import pytest
from sqlalchemy.exc import OperationalError
from sqlmodel import select

from cowork import app_secret
from cowork.factory import library, tray, tray_routes
from cowork.factory.contract import (
    FACTORY_SIGNED_IN_HEADER,
    FACTORY_TRAY_DELIVERY_PATH,
    FACTORY_TRAY_NOTE_PATH,
    FACTORY_TRAY_NOTES_PATH,
    FACTORY_TRAY_RESOLVE_PATH,
    FACTORY_TRAY_SEND_PATH,
    FACTORY_TRAY_SENDS_PATH,
    FACTORY_TRAY_TAKE_BACK_PATH,
    LIBRARY_MAX_BODY_BYTES,
)
from cowork.factory.hosted_tabs import set_visibility
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactorySessionRow, LibraryPageRow, LibraryTrayNoteRow, LibraryTraySendRow
from cowork.factory.session_state import SessionProjection, SessionState
from cowork.factory.tray_contracts import TrayReason, TrayRefusal, TrayWriterHarness
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.tray_setup import (
    MAIN,
    OWNER,
    WINDOW,
    WRITER,
    WRITER_NAME,
    add_note,
    exit_before_any_hook,
    exit_writer,
    launch,
    note_body,
    ready_writer,
    send,
    sends,
    set_state,
    spawn,
    tray_events,
    tray_notes,
    write,
    written,
)


def _delivery(*, send_id: str) -> str:
    return FACTORY_TRAY_DELIVERY_PATH.replace("{send_id}", send_id)


def _resolve(*, send_id: str) -> str:
    return FACTORY_TRAY_RESOLVE_PATH.replace("{send_id}", send_id)


def _back_to_tray(*, send_id: str) -> str:
    return FACTORY_TRAY_TAKE_BACK_PATH.replace("{send_id}", send_id)


def _note_path(*, note_id: str) -> str:
    return FACTORY_TRAY_NOTE_PATH.replace("{note_id}", note_id)


def _stored(*, factory_home, send_id: str) -> LibraryTraySendRow:
    with read_transaction(db_uri=factory_home.db_uri) as session:
        return session.get(LibraryTraySendRow, send_id)


def _age(*, factory_home, send_id: str, seconds: int) -> None:
    """Make the send look as if nothing touched it for ``seconds``."""
    with write_transaction(db_uri=factory_home.db_uri) as session:
        row = session.get(LibraryTraySendRow, send_id)
        row.updated_at = datetime.now(UTC) - timedelta(seconds=seconds)
        session.add(row)


@pytest.fixture
def page(*, factory_home, library_api, handoff_held):
    """The writer's page at version 1, with the writer launched, its tab open and its row idle."""
    run_factory_migrations(db_uri=factory_home.db_uri)
    return write(db_uri=factory_home.db_uri).page_id


@pytest.fixture
def writer(*, factory_home, page):
    return ready_writer(db_uri=factory_home.db_uri)


def test_a_note_is_added_once_per_request_listed_oldest_first_and_removed(*, factory_home, library_api, page):
    first = add_note(client=library_api, page_id=page, request_id="00000000-0000-4000-8000-000000000001")
    assert (first["page_id"], first["project_id"], first["note"]) == (page, "alpha", "Why only on Mondays?")
    assert first["note_id"].startswith("tn_")
    again = add_note(client=library_api, page_id=page, request_id="00000000-0000-4000-8000-000000000001")
    assert again == first
    changed = library_api.post(FACTORY_TRAY_NOTES_PATH, headers=WINDOW, json=note_body(
        page_id=page, request_id="00000000-0000-4000-8000-000000000001", note="Other words",
    ))
    assert (changed.status_code, changed.json()["detail"]) == (409, "request_conflict")
    highlight = add_note(client=library_api, page_id=page, note="  \n ", quote="The cause is the NTP poll.")
    assert highlight["note"] is None
    assert tray_notes(client=library_api, page_id=page) == [first["note_id"], highlight["note_id"]]

    removed = library_api.delete(_note_path(note_id=first["note_id"]), headers=WINDOW)
    assert (removed.status_code, removed.content) == (204, b"")
    assert tray_notes(client=library_api, page_id=page) == [highlight["note_id"]]
    assert library_api.delete(_note_path(note_id=first["note_id"]), headers=WINDOW).status_code == 404


REQUEST = "00000000-0000-4000-8000-000000000002"


def test_a_repeated_request_makes_a_new_note_once_its_note_left_the_tray_in_a_send(
    *, factory_home, library_api, page, writer,
):
    """The window repeats a request id only for a save that failed, so a
    retry of a save that reached the sidecar may come after a send took the
    note. That repeat makes a new note, whatever it carries, and a repeat of
    it answers the new note."""
    first = add_note(client=library_api, page_id=page, request_id=REQUEST, note=None)
    sent = send(client=library_api, page_id=page, notes=[first]).json()
    assert sent["delivered"] == "to_type"
    library_api.post(_delivery(send_id=sent["send_id"]), json=written(), headers=MAIN)
    assert tray_notes(client=library_api, page_id=page) == []

    again = add_note(client=library_api, page_id=page, request_id=REQUEST, note="Now with words")
    assert again["note_id"] != first["note_id"] and again["note"] == "Now with words"
    assert tray_notes(client=library_api, page_id=page) == [again["note_id"]]
    assert add_note(client=library_api, page_id=page, request_id=REQUEST, note="Now with words") == again
    # The send still carries the first note.
    assert sends(client=library_api, page_id=page)[0]["note_count"] == 1
    other = library_api.post(FACTORY_TRAY_NOTES_PATH, headers=WINDOW, json=note_body(
        page_id=page, request_id=REQUEST, note=None,
    ))
    assert (other.status_code, other.json()["detail"]) == (409, "request_conflict")


def test_a_repeated_request_after_its_send_came_back_answers_the_returned_note(
    *, factory_home, library_api, page, writer,
):
    first = add_note(client=library_api, page_id=page, request_id=REQUEST)
    sent = send(client=library_api, page_id=page, notes=[first]).json()
    library_api.post(_delivery(send_id=sent["send_id"]), json={"result": "queued", "reason": "not_delivered"}, headers=MAIN)
    assert tray_notes(client=library_api, page_id=page) == [first["note_id"]]
    assert add_note(client=library_api, page_id=page, request_id=REQUEST) == first
    assert tray_notes(client=library_api, page_id=page) == [first["note_id"]]


def test_a_repeated_request_while_its_send_still_types_answers_the_note_it_carries(
    *, factory_home, library_api, page, writer,
):
    """A send still typing may yet bring its note back, so a repeat then
    answers that note rather than making a second one the tray would hold
    twice once the send comes back."""
    first = add_note(client=library_api, page_id=page, request_id=REQUEST)
    sent = send(client=library_api, page_id=page, notes=[first]).json()
    assert sent["delivered"] == "to_type"
    assert add_note(client=library_api, page_id=page, request_id=REQUEST) == first
    other = library_api.post(FACTORY_TRAY_NOTES_PATH, headers=WINDOW, json=note_body(
        page_id=page, request_id=REQUEST, note="Other words",
    ))
    assert (other.status_code, other.json()["detail"]) == (409, "request_conflict")
    library_api.post(_delivery(send_id=sent["send_id"]), json={"result": "queued", "reason": "not_delivered"}, headers=MAIN)
    assert tray_notes(client=library_api, page_id=page) == [first["note_id"]]


def test_a_repeated_request_answers_its_newest_note_when_a_send_brings_an_older_one_back(
    *, factory_home, library_api, page,
):
    """A send typed at the writer's next step carries the first note, so a
    repeat makes a second one. Once the user takes that send back, both
    notes are in the tray under one request id, and a repeat answers the
    newer one."""
    ready_writer(db_uri=factory_home.db_uri, state="working")
    first = add_note(client=library_api, page_id=page, request_id=REQUEST)
    sent = send(client=library_api, page_id=page, notes=[first]).json()
    library_api.post(_delivery(send_id=sent["send_id"]), json=written(), headers=MAIN)
    again = add_note(client=library_api, page_id=page, request_id=REQUEST, note="Second words")
    assert again["note_id"] != first["note_id"]
    taken = library_api.post(_delivery(send_id=sent["send_id"]), json=_taken_back(), headers=MAIN)
    assert taken.json()["state"] == "returned"
    assert tray_notes(client=library_api, page_id=page) == [first["note_id"], again["note_id"]]
    assert add_note(client=library_api, page_id=page, request_id=REQUEST, note="Second words") == again
    assert tray_notes(client=library_api, page_id=page) == [first["note_id"], again["note_id"]]


def test_a_repeated_request_answers_a_note_stored_without_an_anchor_field_that_has_a_default(
    *, factory_home, library_api, page,
):
    """The repeat compares the stored anchor as an ``Anchor``, so a note
    stored before a field with a default joined the anchor still answers
    its request rather than a conflict."""
    body = note_body(page_id=page, request_id=REQUEST)
    first = library_api.post(FACTORY_TRAY_NOTES_PATH, json=body, headers=WINDOW).json()
    with write_transaction(db_uri=factory_home.db_uri) as session:
        row = session.get(LibraryTrayNoteRow, first["note_id"])
        row.anchor = {key: value for key, value in row.anchor.items() if key not in ("end_quote", "block_id")}
        session.add(row)
    again = library_api.post(FACTORY_TRAY_NOTES_PATH, json=body, headers=WINDOW)
    assert (again.status_code, again.json()) == (201, first)
    other = library_api.post(FACTORY_TRAY_NOTES_PATH, headers=WINDOW, json=note_body(
        page_id=page, request_id=REQUEST, quote="The cause is the NTP poll.",
    ))
    assert (other.status_code, other.json()["detail"]) == (409, "request_conflict")


@pytest.mark.parametrize(("quote", "end_quote", "status"), [
    ("q" * 500, None, 201),
    ("q" * 250, "e" * 250, 201),
    # A selection over the quote's limit keeps only its first and last 250 code points.
    ("q" * 251, "e" * 250, 422),
    ("q" * 500, "e" * 250, 422),
    ("", None, 422),
    # Only characters the tray drops from the page's text, so the writer would get an empty passage.
    ("​⁠​", None, 422),
], ids=["whole", "start-and-end", "start-past-its-part", "whole-with-end", "empty", "hidden-only"])
def test_a_note_s_passage_keeps_its_start_and_end_parts_and_some_text(
    *, factory_home, library_api, page, quote, end_quote, status,
):
    response = library_api.post(
        FACTORY_TRAY_NOTES_PATH, json=note_body(page_id=page, quote=quote, end_quote=end_quote), headers=WINDOW,
    )
    assert response.status_code == status, response.text
    if status == 422:
        assert response.json() == {"detail": "invalid_argument"}
        assert tray_notes(client=library_api, page_id=page) == []


def test_a_repeated_request_after_the_user_removed_its_note_makes_a_new_note(*, factory_home, library_api, page):
    first = add_note(client=library_api, page_id=page, request_id=REQUEST)
    assert library_api.delete(_note_path(note_id=first["note_id"]), headers=WINDOW).status_code == 204
    again = add_note(client=library_api, page_id=page, request_id=REQUEST, note="New words")
    assert again["note_id"] != first["note_id"] and again["note"] == "New words"
    assert tray_notes(client=library_api, page_id=page) == [again["note_id"]]


def test_a_note_must_anchor_on_its_own_owned_page_and_a_saved_version(*, factory_home, library_api, page):
    others = write(db_uri=factory_home.db_uri, owner="someone-else", title="Not yours").page_id
    cases = [
        (note_body(page_id="pg_missing"), 404),
        (note_body(page_id=others), 404),
        ({**note_body(page_id=page), "anchor": note_body(page_id=others)["anchor"]}, 422),
        (note_body(page_id=page, version=2), 422),
        (note_body(page_id=page, quote="x" * 501), 422),
        (note_body(page_id=page, note="n" * 4001), 422),
        (note_body(page_id=page, quote="half a pair \ud800"), 422),
        (note_body(page_id=page, note="half a pair \udfff"), 422),
    ]
    for body, status in cases:
        # json.dumps escapes a lone surrogate, which a client's UTF-8 encoder would refuse.
        response = library_api.post(
            FACTORY_TRAY_NOTES_PATH, content=json.dumps(body), headers={**WINDOW, "Content-Type": "application/json"},
        )
        assert response.status_code == status, (body, response.text)
    assert tray_notes(client=library_api, page_id=page) == []
    assert library_api.get(FACTORY_TRAY_NOTES_PATH, params={"page_id": others}).status_code == 404


@pytest.mark.parametrize("held", [True, False], ids=["handoff", "no-handoff"])
def test_every_tray_write_needs_the_window_proof(*, factory_home, library_api, request, held):
    request.getfixturevalue("handoff_held" if held else "nothing_held")
    run_factory_migrations(db_uri=factory_home.db_uri)
    page_id = write(db_uri=factory_home.db_uri).page_id
    writes = [
        ("POST", FACTORY_TRAY_NOTES_PATH, note_body(page_id=page_id)),
        ("DELETE", _note_path(note_id="tn_1"), None),
        ("POST", FACTORY_TRAY_SEND_PATH, {"page_id": page_id, "to": "writer", "notes": []}),
        ("POST", _delivery(send_id="snd_1"), {**written(), "reason": None}),
        ("POST", _delivery(send_id="snd_1"), _taken_back()),
        ("POST", _resolve(send_id="snd_1"), None),
        ("POST", _back_to_tray(send_id="snd_1"), None),
    ]
    # Outside a desktop launch no proof can be checked, so even a right one is refused.
    refused = [{}, {**MAIN, app_secret.WINDOW_PROOF_HEADER: "12" * 32}] if held else [{}, MAIN]
    for headers in refused:
        for method, path, body in writes:
            response = library_api.request(method, path, json=body, headers=headers)
            assert response.status_code == 403, (method, path, headers, response.text)
            assert response.json()["detail"] == "window_proof_required"
            assert response.headers["X-Cowork-Reason"] == "window_proof_required"
    assert tray_notes(client=library_api, page_id=page_id) == []
    # The reads take the owner's bearer token alone, as the Library's page reads do.
    assert library_api.get(FACTORY_TRAY_SENDS_PATH, params={"page_id": page_id}).status_code == 200


def test_the_send_and_its_delivery_need_the_launch_app_secret(*, factory_home, library_api, page, writer):
    note = add_note(client=library_api, page_id=page)
    refused = send(client=library_api, page_id=page, notes=[note], headers=WINDOW)
    assert (refused.status_code, refused.json()) == (403, {"detail": "app_secret_required"})
    assert refused.headers["X-Cowork-Reason"] == "app_secret_required"
    wrong = send(client=library_api, page_id=page, notes=[note], headers={**MAIN, app_secret.HEADER: "0" * 64})
    assert wrong.status_code == 403
    sent = send(client=library_api, page_id=page, notes=[note]).json()
    for headers in (WINDOW, {**MAIN, app_secret.HEADER: "0" * 64}):
        for body in (written(), _taken_back()):
            delivery = library_api.post(_delivery(send_id=sent["send_id"]), json=body, headers=headers)
            assert (delivery.status_code, delivery.json()) == (403, {"detail": "app_secret_required"})
    library_api.post(_delivery(send_id=sent["send_id"]), json=written(), headers=MAIN)
    # The window's own writes never need the app secret.
    assert library_api.post(_resolve(send_id=sent["send_id"]), headers=WINDOW).status_code == 200


def test_a_send_to_an_idle_writer_is_typed_and_its_delivery_answers_once(*, factory_home, library_api, page, writer):
    first = add_note(client=library_api, page_id=page)
    second = add_note(client=library_api, page_id=page, quote="The cause is the NTP poll.", note=None)
    response = send(client=library_api, page_id=page, notes=[first, second], line=5)
    assert response.status_code == 200, response.text
    answer = response.json()
    assert {key: answer[key] for key in ("session_id", "agent_name", "harness", "delivered", "reason", "writer_state",
                                         "inline")} == {
        "session_id": WRITER, "agent_name": WRITER_NAME, "harness": "claude_code", "delivered": "to_type",
        "reason": None, "writer_state": "idle", "inline": True,
    }
    send_id = answer["send_id"]
    assert send_id.startswith("snd_")
    assert [part["kind"] for part in answer["parts"]] == ["typed", "pasted", "typed", "pasted", "typed"]
    assert answer["parts"][0]["text"].startswith(f"{send_id}: notes from the Library tray on ")
    assert f"(library:{page}#L5)" in answer["parts"][2]["text"]
    assert tray_notes(client=library_api, page_id=page) == []
    listed = sends(client=library_api, page_id=page)
    assert [(row["send_id"], row["state"], row["note_count"], row["agent_name"]) for row in listed] == [
        (send_id, "sending", 2, WRITER_NAME),
    ]

    report = library_api.post(_delivery(send_id=send_id), json={**written(), "reason": None}, headers=MAIN)
    assert (report.status_code, report.json()["state"], report.json()["reason"]) == (200, "typed", None)
    # The same report again answers the send as it stands; it restarts only the sweep's clock.
    repeated = library_api.post(_delivery(send_id=send_id), json=written(), headers=MAIN)
    assert (repeated.status_code, repeated.json() | {"updated_at": None}) == (200, report.json() | {"updated_at": None})
    other = library_api.post(_delivery(send_id=send_id), json={"result": "tab_gone"}, headers=MAIN)
    assert (other.status_code, other.json()["detail"]) == (409, "delivery_conflict")
    assert tray_events(db_uri=factory_home.db_uri) == [
        (send_id, "sending", None, "window"), (send_id, "typed", None, "window"),
    ]
    assert library_api.post(_delivery(send_id="snd_missing"), json=written(), headers=MAIN).status_code == 404


def test_a_send_typed_while_the_writer_works_is_its_next_step(*, factory_home, library_api, page):
    ready_writer(db_uri=factory_home.db_uri, state="working")
    note = add_note(client=library_api, page_id=page)
    answer = send(client=library_api, page_id=page, notes=[note]).json()
    assert (answer["delivered"], answer["writer_state"]) == ("to_type", "working")
    report = library_api.post(_delivery(send_id=answer["send_id"]), json=written(), headers=MAIN)
    assert report.json()["state"] == "next_step"


@pytest.mark.parametrize(("delivery", "reason"), [
    # Desktop main typed nothing after the answer, or stopped after its first key.
    ({"result": "queued", "reason": "not_delivered"}, "not_delivered"),
    # The writer's tab watches as many open sends as desktop main keeps.
    ({"result": "queued", "reason": "open_sends_limit"}, "open_sends_limit"),
    ({"result": "tab_gone", "reason": None}, "tab_gone"),
])
def test_a_queued_or_gone_delivery_returns_the_notes_to_the_tray(
    *, factory_home, library_api, page, writer, delivery, reason,
):
    note = add_note(client=library_api, page_id=page)
    send_id = send(client=library_api, page_id=page, notes=[note]).json()["send_id"]
    returned = library_api.post(_delivery(send_id=send_id), json=delivery, headers=MAIN)
    assert (returned.status_code, returned.json()["state"], returned.json()["reason"], returned.json()["closed"]) == (
        200, "returned", reason, True,
    )
    assert tray_notes(client=library_api, page_id=page) == [note["note_id"]]
    assert sends(client=library_api, page_id=page) == sends(client=library_api, page_id=page, open=False) == []
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (send_id, "returned", reason, "window")
    # Its notes go out again in a new send.
    assert send(client=library_api, page_id=page, notes=[note]).json()["delivered"] == "to_type"


@pytest.mark.parametrize("body", [
    {"result": "queued"},
    {"result": "queued", "reason": None},
    # Only desktop main's own reasons come with a queued report.
    {"result": "queued", "reason": "tab_gone"},
    {"result": "queued", "reason": "no_writer"},
    {"result": "typed"},
    {"result": "written", "entered_at": "2026-12-06T10:00:00+00:00", "extra": 1},
    # Cowork's Enter comes with a written report, and only with it.
    {"result": "written"},
    {"result": "written", "entered_at": None},
    {"result": "written", "entered_at": "2026-12-06T10:00:00"},
    {"result": "queued", "reason": "unsent_text", "entered_at": "2026-12-06T10:00:00+00:00"},
    {"result": "tab_gone", "entered_at": "2026-12-06T10:00:00+00:00"},
    # A reason comes with a queued report, and only with it.
    {"result": "written", "entered_at": "2026-12-06T10:00:00+00:00", "reason": "needs_you"},
    {"result": "tab_gone", "reason": "needs_you"},
    {"result": "taken_back", "at": "2026-12-06T10:00:00+00:00", "reason": "unsent_text"},
    {"result": "hooks_running", "at": "2026-12-06T10:00:00+00:00", "reason": "unsent_text"},
], ids=[
    "no-reason", "null-reason", "tab-gone", "no-writer", "unknown", "extra", "written-without-enter",
    "written-null-enter", "written-naive-enter", "queued-with-enter", "tab-gone-with-enter", "written-with-reason",
    "tab-gone-with-reason", "taken-back-with-reason", "hooks-running-with-reason",
])
def test_a_delivery_with_a_reason_desktop_main_never_reports_is_refused(
    *, factory_home, library_api, page, writer, body,
):
    note = add_note(client=library_api, page_id=page)
    send_id = send(client=library_api, page_id=page, notes=[note]).json()["send_id"]
    response = library_api.post(_delivery(send_id=send_id), json=body, headers=MAIN)
    assert (response.status_code, response.json()) == (422, {"detail": "invalid_argument"})
    assert sends(client=library_api, page_id=page)[0]["state"] == "sending"


@pytest.mark.parametrize("reason", ["needs_you", "no_input_state", "writer_paused", "unsent_text", "input_not_clear"])
def test_a_send_desktop_main_holds_before_its_first_key_waits_in_its_queue(
    *, factory_home, library_api, page, writer, reason,
):
    """The agent list's read just before Cowork types finds the writer
    waiting on the user, or busy while the sidecar's answer read it idle,
    the tab's own state finds Factory paused the writer, or the input holds
    the user's keys or a menu. Cowork typed nothing, so the send waits in
    desktop main's queue with its notes."""
    note = add_note(client=library_api, page_id=page)
    send_id = send(client=library_api, page_id=page, notes=[note]).json()["send_id"]
    held = library_api.post(_delivery(send_id=send_id), json={"result": "queued", "reason": reason}, headers=MAIN)
    assert (held.status_code, held.json()["state"], held.json()["reason"], held.json()["closed"]) == (
        200, "queued", reason, False,
    )
    assert [listed["note_id"] for listed in held.json()["notes"]] == [note["note_id"]]
    assert tray_notes(client=library_api, page_id=page) == []
    stored = _stored(factory_home=factory_home, send_id=send_id)
    assert (stored.entered_at, stored.delivery_result, stored.writer_state) == (None, None, None)
    assert tray_events(db_uri=factory_home.db_uri) == [
        (send_id, "sending", None, "window"), (send_id, "queued", reason, "window"),
    ]


def test_a_take_back_with_cowork_s_enter_is_refused(*, factory_home, library_api, page):
    ready_writer(db_uri=factory_home.db_uri, state="working")
    send_id = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()["send_id"]
    body = {**_taken_back(), "entered_at": datetime.now(UTC).isoformat()}
    response = library_api.post(_delivery(send_id=send_id), json=body, headers=MAIN)
    assert (response.status_code, response.json()) == (422, {"detail": "invalid_argument"})
    assert sends(client=library_api, page_id=page)[0]["state"] == "sending"


def _taken_back(*, at: datetime | None = None) -> dict:
    """Desktop main's report that the user's Up or Ctrl+P took the queued message back at ``at``."""
    return {"result": "taken_back", "at": (at or datetime.now(UTC)).isoformat()}


@pytest.mark.parametrize("body", [
    {"result": "taken_back"},
    {"result": "taken_back", "at": None},
    {"result": "taken_back", "at": "2026-12-06T10:00:00"},
    {"result": "written", "entered_at": "2026-12-06T09:59:59+00:00", "at": "2026-12-06T10:00:00+00:00"},
    {"result": "queued", "reason": "unsent_text", "at": "2026-12-06T10:00:00+00:00"},
    {"result": "tab_gone", "at": "2026-12-06T10:00:00+00:00"},
], ids=["no-time", "null-time", "naive-time", "written-with-time", "queued-with-time", "tab-gone-with-time"])
def test_only_a_take_back_has_a_time_and_it_needs_one(*, factory_home, library_api, page, body):
    ready_writer(db_uri=factory_home.db_uri, state="working")
    send_id = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()["send_id"]
    library_api.post(_delivery(send_id=send_id), json=written(), headers=MAIN)
    response = library_api.post(_delivery(send_id=send_id), json=body, headers=MAIN)
    assert (response.status_code, response.json()) == (422, {"detail": "invalid_argument"})
    assert sends(client=library_api, page_id=page)[0]["state"] == "next_step"


def test_a_take_back_returns_a_send_typed_at_the_writers_next_step_with_its_notes(*, factory_home, library_api, page):
    ready_writer(db_uri=factory_home.db_uri, state="working")
    note = add_note(client=library_api, page_id=page)
    send_id = send(client=library_api, page_id=page, notes=[note]).json()["send_id"]
    library_api.post(_delivery(send_id=send_id), json=written(), headers=MAIN)
    assert tray_notes(client=library_api, page_id=page) == []

    taken = library_api.post(_delivery(send_id=send_id), json=_taken_back(), headers=MAIN)
    assert (taken.status_code, taken.json()["state"], taken.json()["reason"]) == (200, "returned", "taken_back")
    assert tray_notes(client=library_api, page_id=page) == [note["note_id"]]
    # The Sent tab lists it with its reason while its note is in the tray, and
    # desktop main's watch still does: the user can submit the message again.
    assert [(row["send_id"], row["reason"]) for row in sends(client=library_api, page_id=page, open=False)] == [
        (send_id, "taken_back"),
    ]
    assert [(row["send_id"], row["closed"]) for row in sends(client=library_api, page_id=page)] == [(send_id, False)]
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (send_id, "returned", "taken_back", "window")
    stored = _stored(factory_home=factory_home, send_id=send_id)
    assert (stored.delivery_result, stored.reading_turn_index, stored.read_at) == ("written", None, None)
    events = tray_events(db_uri=factory_home.db_uri)
    repeated = library_api.post(_delivery(send_id=send_id), json=_taken_back(), headers=MAIN)
    assert (repeated.status_code, repeated.json()) == (200, taken.json())
    # The typing report landed before the take-back, so it answers the send as it stands.
    report = library_api.post(_delivery(send_id=send_id), json=written(), headers=MAIN)
    assert (report.status_code, report.json()) == (200, taken.json())
    assert tray_events(db_uri=factory_home.db_uri) == events
    # Its notes go out again in a new send.
    assert send(client=library_api, page_id=page, notes=[note]).json()["delivered"] == "to_type"


def test_a_take_back_that_lands_before_the_typing_report_returns_the_send_and_keeps_the_report(
    *, factory_home, library_api, page,
):
    ready_writer(db_uri=factory_home.db_uri, state="working")
    note = add_note(client=library_api, page_id=page)
    send_id = send(client=library_api, page_id=page, notes=[note]).json()["send_id"]
    taken = library_api.post(_delivery(send_id=send_id), json=_taken_back(), headers=MAIN)
    assert (taken.json()["state"], taken.json()["reason"]) == ("returned", "taken_back")
    assert tray_notes(client=library_api, page_id=page) == [note["note_id"]]

    late = library_api.post(_delivery(send_id=send_id), json=written(), headers=MAIN)
    assert (late.status_code, late.json()) == (200, taken.json())
    assert _stored(factory_home=factory_home, send_id=send_id).delivery_result == "written"
    assert tray_notes(client=library_api, page_id=page) == [note["note_id"]]
    conflict = library_api.post(_delivery(send_id=send_id), json={"result": "tab_gone"}, headers=MAIN)
    assert (conflict.status_code, conflict.json()) == (409, {"detail": "delivery_conflict"})
    assert [event[1:3] for event in tray_events(db_uri=factory_home.db_uri)] == [
        ("sending", None), ("returned", "taken_back"),
    ]


@pytest.mark.parametrize("before", ["sending-to-idle", "typed", "returned", "resolved"])
def test_a_take_back_of_a_send_no_queue_holds_answers_it_as_it_stands(
    *, factory_home, library_api, page, writer, before,
):
    """Claude Code queues nothing for an idle writer, and a returned or
    resolved send left the input already."""
    note = add_note(client=library_api, page_id=page)
    send_id = send(client=library_api, page_id=page, notes=[note]).json()["send_id"]
    report = {"typed": written(), "returned": {"result": "queued", "reason": "unsent_text"},
              "resolved": written()}.get(before)
    if report is not None:
        library_api.post(_delivery(send_id=send_id), json=report, headers=MAIN)
    if before == "resolved":
        assert library_api.post(_resolve(send_id=send_id), headers=WINDOW).status_code == 200
    stood = _stored(factory_home=factory_home, send_id=send_id)
    events = tray_events(db_uri=factory_home.db_uri)
    taken = library_api.post(_delivery(send_id=send_id), json=_taken_back(), headers=MAIN)
    assert (taken.status_code, taken.json()["state"], taken.json()["reason"]) == (200, stood.state, stood.reason)
    assert tray_events(db_uri=factory_home.db_uri) == events


def test_a_passage_resolved_on_an_older_version_is_stale(*, factory_home, library_api, page, writer):
    old = add_note(client=library_api, page_id=page)
    write(db_uri=factory_home.db_uri, markdown="# Clock test\n\nThe clock drifts by 2 s.\n", base_version=1)
    fresh = add_note(client=library_api, page_id=page, version=2)
    response = send(client=library_api, page_id=page, notes=[old, fresh], version=1)
    assert response.status_code == 422
    assert response.headers["X-Cowork-Reason"] == "stale_passage"
    assert response.json() == {"notes": [old["note_id"], fresh["note_id"]]}
    mixed = library_api.post(FACTORY_TRAY_SEND_PATH, headers=MAIN, json={"page_id": page, "notes": [
        {"note_id": old["note_id"], "resolved_version": 1, "line": 3},
        {"note_id": fresh["note_id"], "resolved_version": 2, "line": 3},
    ]})
    assert (mixed.status_code, mixed.json()) == (422, {"notes": [old["note_id"]]})
    assert send(client=library_api, page_id=page, notes=[old], version=3).status_code == 422
    assert tray_notes(client=library_api, page_id=page) == [old["note_id"], fresh["note_id"]]
    assert sends(client=library_api, page_id=page) == [] and tray_events(db_uri=factory_home.db_uri) == []
    assert send(client=library_api, page_id=page, notes=[old, fresh], version=2).json()["delivered"] == "to_type"


def test_an_edit_made_outside_cowork_makes_the_passage_stale_before_the_send(
    *, factory_home, library_api, page, writer,
):
    note = add_note(client=library_api, page_id=page)
    detail = library_api.get(f"/api/v1/factory/library/pages/{page}").json()
    (factory_home.home / "library" / detail["project_id"] / detail["path"]).write_text("# Clock test\n\nEdited.\n")
    response = send(client=library_api, page_id=page, notes=[note], version=1)
    assert (response.status_code, response.headers["X-Cowork-Reason"]) == (422, "stale_passage")
    assert library_api.get(f"/api/v1/factory/library/pages/{page}").json()["version"] == 2


@pytest.mark.parametrize("setup", ["never-launched", "other-project", "other-owner"])
def test_a_page_without_a_writer_of_its_own_refuses_the_send(*, factory_home, library_api, page, setup):
    if setup == "other-project":
        launch(db_uri=factory_home.db_uri, project="beta")
    elif setup == "other-owner":
        launch(db_uri=factory_home.db_uri, owner="someone-else")
    note = add_note(client=library_api, page_id=page)
    response = send(client=library_api, page_id=page, notes=[note])
    assert (response.status_code, response.json(), response.headers["X-Cowork-Reason"]) == (
        422, {"detail": "no_writer"}, "no_writer",
    )
    assert tray_notes(client=library_api, page_id=page) == [note["note_id"]]


@pytest.mark.parametrize("harness", ["codex_tab", "codex_engine", "anton"])
def test_a_writer_on_another_harness_refuses_the_send(*, factory_home, library_api, page, harness):
    launch(db_uri=factory_home.db_uri, harness=harness)
    note = add_note(client=library_api, page_id=page)
    response = send(client=library_api, page_id=page, notes=[note])
    assert (response.status_code, response.json(), response.headers["X-Cowork-Reason"]) == (
        422, {"detail": "harness_not_supported"}, "harness_not_supported",
    )
    assert tray_notes(client=library_api, page_id=page) == [note["note_id"]]
    assert sends(client=library_api, page_id=page, open=False) == [] and tray_events(db_uri=factory_home.db_uri) == []


@pytest.mark.parametrize(("state", "watch_level", "blocking", "reason"), [
    ("needs_you", "full", False, "needs_you"),
    ("waiting_on_approval", "full", False, "needs_you"),
    ("working", "full", True, "needs_you"),
    ("interrupted", "full", False, "stopped"),
    ("failed", "full", False, "stopped"),
    ("starting", "full", False, "no_input_state"),
    ("limit_reached", "full", False, "no_input_state"),
    ("idle", "agent_list", False, "no_input_state"),
    ("idle", "none", False, "no_input_state"),
])
def test_a_writer_that_takes_no_input_yet_queues_the_send_with_its_message(
    *, factory_home, library_api, page, writer, state, watch_level, blocking, reason,
):
    set_state(db_uri=factory_home.db_uri, state=state, watch_level=watch_level, blocking=blocking)
    note = add_note(client=library_api, page_id=page)
    answer = send(client=library_api, page_id=page, notes=[note]).json()
    send_id = answer["send_id"]
    assert {key: answer[key] for key in ("delivered", "reason", "writer_state", "asked_since_prompt",
                                         "recent_prompts")} == {
        "delivered": "queued", "reason": reason, "writer_state": None, "asked_since_prompt": False,
        "recent_prompts": [],
    }
    assert [part["kind"] for part in answer["parts"]] == ["typed", "pasted", "typed"]
    assert answer["parts"][0]["text"].startswith(f"{send_id}: notes from the Library tray on ")
    # The note waits in desktop main's queue with the send, out of the tray.
    assert tray_notes(client=library_api, page_id=page) == []
    [row] = sends(client=library_api, page_id=page)
    assert (row["send_id"], row["state"], row["reason"], row["closed"]) == (send_id, "queued", reason, False)
    assert [(listed["note_id"], listed["note"], listed["line"]) for listed in row["notes"]] == [
        (note["note_id"], note["note"], 3),
    ]
    assert tray_events(db_uri=factory_home.db_uri) == [(send_id, "queued", reason, "window")]
    stored = _stored(factory_home=factory_home, send_id=send_id)
    assert (stored.delivery_result, stored.writer_state, stored.parts != []) == (None, None, True)
    # Only a release moves it to typing, so a written report before one is refused.
    delivery = library_api.post(_delivery(send_id=send_id), json=written(), headers=MAIN)
    assert (delivery.status_code, delivery.json()["detail"]) == (409, "delivery_conflict")
    resolve = library_api.post(_resolve(send_id=send_id), headers=WINDOW)
    assert (resolve.status_code, resolve.json()["detail"]) == (409, "send_queued")
    assert tray_events(db_uri=factory_home.db_uri) == [(send_id, "queued", reason, "window")]


def test_a_writer_the_users_stop_left_at_its_prompt_takes_the_send_as_an_idle_one(
    *, factory_home, library_api, page, writer,
):
    set_state(db_uri=factory_home.db_uri, state="stopped")
    answer = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    assert (answer["delivered"], answer["writer_state"], answer["reason"]) == ("to_type", "idle", None)
    report = library_api.post(_delivery(send_id=answer["send_id"]), json=written(), headers=MAIN)
    assert report.json()["state"] == "typed"


def test_a_writer_whose_terminal_exited_holds_the_send_as_tab_gone(*, factory_home, library_api, page, writer):
    """Exit 0 is the agent's end."""
    exit_writer(db_uri=factory_home.db_uri, seq=writer, exit_code=0)
    note = add_note(client=library_api, page_id=page)
    answer = send(client=library_api, page_id=page, notes=[note]).json()
    assert (answer["delivered"], answer["reason"]) == ("held", "tab_gone")


@pytest.mark.parametrize("exit_code", [1, None])
def test_a_writer_whose_terminal_exited_for_resume_queues_the_send_until_it_resumes(
    *, factory_home, library_api, page, writer, exit_code,
):
    """A Claude Code process that ends alone with a code other than 0, or
    with none, leaves the writer Failed with Resume offered, though its tab
    closed and its launch is no longer open."""
    exit_writer(db_uri=factory_home.db_uri, seq=writer, exit_code=exit_code)
    note = add_note(client=library_api, page_id=page)
    answer = send(client=library_api, page_id=page, notes=[note]).json()
    assert (answer["delivered"], answer["reason"], answer["writer_state"]) == ("queued", "stopped", None)
    assert answer["parts"] != []
    assert tray_notes(client=library_api, page_id=page) == []


def test_a_writer_that_exited_before_any_hook_offers_no_resume_so_the_send_comes_back(
    *, factory_home, library_api, page,
):
    """The writer's tab closed and its row is Failed, but the row offers Open
    terminal, not Resume, so nothing would ever release a queued send."""
    spawn(db_uri=factory_home.db_uri, expected_seq=launch(db_uri=factory_home.db_uri))
    exit_before_any_hook(db_uri=factory_home.db_uri)
    note = add_note(client=library_api, page_id=page)
    answer = send(client=library_api, page_id=page, notes=[note]).json()
    assert (answer["delivered"], answer["reason"]) == ("held", "tab_gone")
    assert tray_notes(client=library_api, page_id=page) == [note["note_id"]]


def test_a_writer_with_no_tab_for_its_open_launch_holds_the_send(*, factory_home, library_api, page):
    launch(db_uri=factory_home.db_uri)
    spawn(db_uri=factory_home.db_uri)
    set_state(db_uri=factory_home.db_uri, state="idle")
    # A relaunch the desktop hasn't registered a tab for yet.
    launch(db_uri=factory_home.db_uri)
    set_state(db_uri=factory_home.db_uri, state="idle")
    note = add_note(client=library_api, page_id=page)
    answer = send(client=library_api, page_id=page, notes=[note]).json()
    assert (answer["delivered"], answer["reason"]) == ("queued", "no_input_state")


def test_resolve_closes_an_open_send_once(*, factory_home, library_api, page, writer):
    note = add_note(client=library_api, page_id=page)
    send_id = send(client=library_api, page_id=page, notes=[note]).json()["send_id"]
    library_api.post(_delivery(send_id=send_id), json=written(), headers=MAIN)
    resolved = library_api.post(_resolve(send_id=send_id), headers=WINDOW)
    assert resolved.status_code == 200
    row = resolved.json()
    assert (row["state"], row["note_count"]) == ("resolved", 1) and row["resolved_at"] is not None
    assert library_api.post(_resolve(send_id=send_id), headers=WINDOW).json() == row
    assert sends(client=library_api, page_id=page) == []
    assert [listed["send_id"] for listed in sends(client=library_api, page_id=page, open=False)] == [send_id]
    assert tray_events(db_uri=factory_home.db_uri) == [
        (send_id, "sending", None, "window"), (send_id, "typed", None, "window"),
        (send_id, "resolved", None, "window"),
    ]
    # A resolved send keeps its notes out of the tray.
    assert tray_notes(client=library_api, page_id=page) == []
    # Only a send refused before it is made names a reason the window words.
    missing = library_api.post(_resolve(send_id="snd_missing"), headers=WINDOW)
    assert (missing.status_code, missing.headers.get("X-Cowork-Reason")) == (404, None)


def test_the_open_list_counts_every_open_state_newest_first(*, factory_home, library_api, page, writer):
    made = []
    for _ in range(3):
        note = add_note(client=library_api, page_id=page)
        made.append(send(client=library_api, page_id=page, notes=[note]).json()["send_id"])
    for send_id in made[1:]:
        library_api.post(_delivery(send_id=send_id), json=written(), headers=MAIN)
    assert library_api.post(_resolve(send_id=made[2]), headers=WINDOW).status_code == 200
    assert [(row["send_id"], row["state"]) for row in sends(client=library_api, page_id=page)] == [
        (made[1], "typed"), (made[0], "sending"),
    ]
    assert [row["send_id"] for row in sends(client=library_api, page_id=page, open=False)] == made[::-1]


def test_a_note_an_open_or_resolved_send_carries_cannot_be_removed(*, factory_home, library_api, page, writer):
    note = add_note(client=library_api, page_id=page)
    send_id = send(client=library_api, page_id=page, notes=[note]).json()["send_id"]
    refused = library_api.delete(_note_path(note_id=note["note_id"]), headers=WINDOW)
    assert (refused.status_code, refused.json()["detail"]) == (409, "note_not_in_tray")
    again = send(client=library_api, page_id=page, notes=[note])
    assert (again.status_code, again.json()["detail"]) == (409, "note_not_in_tray")
    library_api.post(_delivery(send_id=send_id), json={"result": "tab_gone"}, headers=MAIN)
    assert library_api.delete(_note_path(note_id=note["note_id"]), headers=WINDOW).status_code == 204


def test_a_send_takes_each_note_of_its_page_once(*, factory_home, library_api, page, writer):
    other_page = write(db_uri=factory_home.db_uri, title="Another page").page_id
    note = add_note(client=library_api, page_id=page)
    elsewhere = add_note(client=library_api, page_id=other_page)
    twice = send(client=library_api, page_id=page, notes=[note, note])
    assert (twice.status_code, twice.json()["detail"]) == (422, "invalid_argument")
    foreign = send(client=library_api, page_id=page, notes=[note, elsewhere])
    assert (foreign.status_code, foreign.json()["detail"]) == (409, "note_not_in_tray")
    missing = send(client=library_api, page_id="pg_missing", notes=[note])
    assert missing.status_code == 404
    assert tray_notes(client=library_api, page_id=page) == [note["note_id"]]


def test_cowork_projects_and_owners_keep_their_trays_apart(*, factory_home, library_api, page, writer):
    beta = write(db_uri=factory_home.db_uri, project="beta", title="Beta page").page_id
    stranger = write(db_uri=factory_home.db_uri, owner="someone-else", title="Not yours").page_id
    alpha_note = add_note(client=library_api, page_id=page)
    beta_note = add_note(client=library_api, page_id=beta)
    assert beta_note["project_id"] == "beta"
    assert tray_notes(client=library_api, page_id=page) == [alpha_note["note_id"]]
    assert tray_notes(client=library_api, page_id=beta) == [beta_note["note_id"]]
    # The writer's launch is in alpha, so beta's page has no writer of its own there.
    beta_send = send(client=library_api, page_id=beta, notes=[beta_note])
    assert (beta_send.status_code, beta_send.headers["X-Cowork-Reason"]) == (422, "no_writer")
    alpha_send = send(client=library_api, page_id=page, notes=[alpha_note]).json()["send_id"]
    assert sends(client=library_api, page_id=beta, open=False) == []
    assert [row["send_id"] for row in sends(client=library_api, page_id=page)] == [alpha_send]
    for path in (FACTORY_TRAY_NOTES_PATH, FACTORY_TRAY_SENDS_PATH):
        assert library_api.get(path, params={"page_id": stranger}).status_code == 404
    with read_transaction(db_uri=factory_home.db_uri) as session:
        stored = session.exec(select(LibraryTraySendRow)).one()
    assert (stored.owner_user_id, stored.project_id) == (OWNER, "alpha")


def _projection(*, state: SessionState, watch_level: str = "full", blocking: bool = False) -> SessionProjection:
    base = SessionProjection.model_validate({
        "session_id": WRITER, "project_id": "alpha", "work_item_id": None, "name": WRITER_NAME,
        "harness": "claude_code", "flow_agent": "build", "pick": {"harness": "claude_code", "mode": "manual"},
        "state": state, "state_since": "2026-12-05T12:00:00Z", "last_signal_at": "2026-12-05T12:00:00Z",
        "launched_at": "2026-12-05T12:00:00Z",
        "watch_level": watch_level, "line_code": "idle",
    })
    return base.model_copy(update={"blocking_asks": {1: {"ask_id": "a", "from_agent_list": False}}} if blocking else {})


EXPECTED_ANSWERS: dict[str, str] = {
    "starting": "no_input_state", "waiting_on_trust": "needs_you", "waiting_on_approval": "needs_you",
    "working": "working", "needs_you": "needs_you", "waiting_outside": "no_input_state",
    "limit_reached": "no_input_state", "idle": "idle", "stopping": "no_input_state", "stopped": "idle",
    "interrupted": "stopped", "failed": "stopped", "done": "tab_gone",
}


@pytest.mark.parametrize("state", get_args(SessionState))
def test_every_agents_state_has_its_own_answer(*, state):
    assert set(tray.STATE_ANSWERS) == set(get_args(SessionState)) == set(EXPECTED_ANSWERS)
    projection = _projection(state=state)
    answer = tray.writer_answer(projection=projection, terminal_running=False)
    assert answer == EXPECTED_ANSWERS[state]
    if projection.group == "needs_you":
        assert answer == "needs_you"
    # The user's Stop leaves the writer at its prompt; an exit waits for Resume.
    if projection.group == "stopped":
        assert answer == ("idle" if state == "stopped" else "stopped")
    # A writer whose hooks don't all reach the sidecar never takes typed
    # input, while a dialog and a wait for Resume answer as they do at full watch.
    degraded = answer if answer in ("needs_you", "stopped") else "no_input_state"
    for level in ("agent_list", "none"):
        assert tray.writer_answer(projection=_projection(state=state, watch_level=level), terminal_running=True) == (
            degraded
        )


def test_an_open_ask_holds_a_working_writer_and_a_running_terminal_holds_an_ended_one():
    assert tray.writer_answer(projection=_projection(state="working", blocking=True), terminal_running=True) == (
        "needs_you"
    )
    # An ask the writer waits on holds it at every watch level, even with an idle screen after a restart.
    for state in ("working", "idle", "waiting_outside"):
        for level in ("agent_list", "none"):
            projection = _projection(state=state, watch_level=level, blocking=True).model_copy(
                update={"watch_cause": "sidecar_restarted"},
            )
            assert tray.writer_answer(projection=projection, terminal_running=True, screen="idle") == "needs_you"
    assert tray.writer_answer(projection=_projection(state="done"), terminal_running=True) == "no_input_state"
    assert tray.writer_answer(projection=_projection(state="done"), terminal_running=False) == "tab_gone"


def test_a_writers_row_in_another_project_is_not_its_state(*, factory_home, library_api, page, writer):
    from cowork.factory.write_path import write_transaction

    with write_transaction(db_uri=factory_home.db_uri) as session:
        row = session.get(FactorySessionRow, WRITER)
        row.project_id = "beta"
        session.add(row)
    note = add_note(client=library_api, page_id=page)
    answer = send(client=library_api, page_id=page, notes=[note]).json()
    assert (answer["delivered"], answer["reason"]) == ("queued", "no_input_state")


def test_every_refusal_code_has_its_status_and_the_tray_raises_no_other():
    send_refusals = set(get_args(tray.TraySendRefusal))
    # A send refused before it is made answers with one of the reasons the window words.
    assert send_refusals <= set(get_args(TrayReason))
    allowed = set(get_args(TrayRefusal)) | send_refusals
    assert set(tray_routes.REFUSAL_STATUS) == allowed
    assert {tray_routes.REFUSAL_STATUS[refusal] for refusal in send_refusals} == {422}
    source = Path(tray.__file__).read_text(encoding="utf-8")
    raised = {
        keyword.value.value for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "TrayError"
        for keyword in node.keywords if keyword.arg == "code"
    }
    assert raised and raised <= allowed, raised - allowed


@pytest.mark.parametrize("refusal", ["no-assertion", "signed-out", "tenant-scope"])
def test_every_tray_write_needs_the_signed_in_assertion_and_no_tenant_scope(
    *, factory_home, library_api, page, writer, monkeypatch, refusal,
):
    removable = add_note(client=library_api, page_id=page)
    unsent = add_note(client=library_api, page_id=page)
    sending = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    typed = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    library_api.post(_delivery(send_id=typed["send_id"]), json=written(), headers=MAIN)
    window, main = dict(WINDOW), dict(MAIN)
    if refusal == "tenant-scope":
        monkeypatch.setattr("cowork.factory.library_routes.tenant_scope_required", lambda: True)
    for headers in (window, main):
        if refusal == "no-assertion":
            del headers[FACTORY_SIGNED_IN_HEADER]
        elif refusal == "signed-out":
            headers[FACTORY_SIGNED_IN_HEADER] = "0"
    writes = [
        ("POST", FACTORY_TRAY_NOTES_PATH, note_body(page_id=page), window),
        ("DELETE", _note_path(note_id=removable["note_id"]), None, window),
        ("POST", FACTORY_TRAY_SEND_PATH,
         {"page_id": page, "to": "writer", "notes": [{"note_id": unsent["note_id"], "resolved_version": 1, "line": 3}]},
         main),
        ("POST", _delivery(send_id=sending["send_id"]), written(), main),
        ("POST", _delivery(send_id=sending["send_id"]), _taken_back(), main),
        ("POST", _resolve(send_id=typed["send_id"]), None, window),
        ("POST", _back_to_tray(send_id=typed["send_id"]), None, window),
    ]
    events = tray_events(db_uri=factory_home.db_uri)
    for method, path, body, headers in writes:
        response = library_api.request(method, path, json=body, headers=headers)
        assert (response.status_code, response.json()) == (401, {"detail": "signed_in_account_required"}), path
    assert tray_notes(client=library_api, page_id=page) == [removable["note_id"], unsent["note_id"]]
    assert [(row["send_id"], row["state"]) for row in sends(client=library_api, page_id=page)] == [
        (typed["send_id"], "typed"), (sending["send_id"], "sending"),
    ]
    assert tray_events(db_uri=factory_home.db_uri) == events


@pytest.mark.parametrize("trigger", ["notes-list", "sends-list", "send"])
def test_a_send_left_sending_past_its_timeout_comes_back_as_not_delivered(
    *, factory_home, library_api, page, writer, trigger,
):
    lost_note = add_note(client=library_api, page_id=page)
    lost = send(client=library_api, page_id=page, notes=[lost_note]).json()["send_id"]
    fresh = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()["send_id"]
    _age(factory_home=factory_home, send_id=lost, seconds=121)
    _age(factory_home=factory_home, send_id=fresh, seconds=90)
    if trigger == "notes-list":
        assert tray_notes(client=library_api, page_id=page) == [lost_note["note_id"]]
    elif trigger == "sends-list":
        assert [row["send_id"] for row in sends(client=library_api, page_id=page)] == [fresh]
    else:
        # The lost send's note goes out again in the new send.
        again = send(client=library_api, page_id=page, notes=[lost_note])
        assert (again.status_code, again.json()["delivered"]) == (200, "to_type")
    stored = _stored(factory_home=factory_home, send_id=lost)
    assert (stored.state, stored.reason, stored.delivery_result) == ("returned", "not_delivered", None)
    assert _stored(factory_home=factory_home, send_id=fresh).state == "sending"
    assert (lost, "returned", "not_delivered", "sidecar") in tray_events(db_uri=factory_home.db_uri)
    # Listing again finds nothing more to return.
    events = tray_events(db_uri=factory_home.db_uri)
    tray_notes(client=library_api, page_id=page)
    assert tray_events(db_uri=factory_home.db_uri) == events


def test_a_busy_writer_leaves_a_lost_send_out_and_the_lists_still_answer(
    *, factory_home, library_api, page, writer, monkeypatch, caplog,
):
    note = add_note(client=library_api, page_id=page)
    lost = send(client=library_api, page_id=page, notes=[note]).json()["send_id"]
    _age(factory_home=factory_home, send_id=lost, seconds=121)
    monkeypatch.setattr(tray, "write_transaction", _busy_writer)
    with caplog.at_level(logging.WARNING, logger="cowork.factory.tray"):
        assert tray_notes(client=library_api, page_id=page) == []
        assert [row["send_id"] for row in sends(client=library_api, page_id=page)] == [lost]
    assert [(record.event, record.error_class) for record in caplog.records if record.name == "cowork.factory.tray"] == [
        ("factory_tray_return_lost_failed", "OperationalError"),
    ] * 2
    assert _stored(factory_home=factory_home, send_id=lost).state == "sending"
    monkeypatch.setattr(tray, "write_transaction", write_transaction)
    assert tray_notes(client=library_api, page_id=page) == [note["note_id"]]


@pytest.mark.parametrize("delivery", [
    {"result": "written"},
    {"result": "queued", "reason": "unsent_text"},
    {"result": "queued", "reason": "not_delivered"},
    {"result": "tab_gone"},
    {"result": "taken_back", "evidence": "restored"},
], ids=["written", "unsent-text", "not-delivered", "tab-gone", "restored"])
def test_a_report_on_a_send_the_tray_took_for_lost_answers_it_as_it_stands(
    *, factory_home, library_api, page, writer, delivery,
):
    """The sweep closes a lost send for good: a late report of any kind,
    a late written one included, changes nothing and says the send is
    closed, so desktop main stops retrying and ends its watch. The notes
    stay in the tray, and a writer that got the message may get them twice."""
    note = add_note(client=library_api, page_id=page)
    send_id = send(client=library_api, page_id=page, notes=[note]).json()["send_id"]
    _age(factory_home=factory_home, send_id=send_id, seconds=121)
    assert tray_notes(client=library_api, page_id=page) == [note["note_id"]]

    if delivery["result"] == "written":
        delivery = written()
    elif delivery["result"] == "taken_back":
        delivery = {**delivery, "at": datetime.now(UTC).isoformat()}
    for _ in range(2):
        late = library_api.post(_delivery(send_id=send_id), json=delivery, headers=MAIN)
        assert (late.status_code, late.json()["state"], late.json()["reason"], late.json()["closed"]) == (
            200, "returned", "not_delivered", True,
        )
    assert tray_notes(client=library_api, page_id=page) == [note["note_id"]]
    assert sends(client=library_api, page_id=page) == []
    assert _stored(factory_home=factory_home, send_id=send_id).delivery_result is None
    changes = [event for event in tray_events(db_uri=factory_home.db_uri) if event[0] == send_id]
    assert changes == [(send_id, "sending", None, "window"), (send_id, "returned", "not_delivered", "sidecar")]


def test_a_repeated_written_report_holds_a_typed_send_a_hookless_dialog_still_shows(
    *, factory_home, library_api, page, writer,
):
    """Desktop main repeats ``written`` while a dialog that fires no hook
    holds Cowork's message after its Enter; each repeat restarts the sweep's
    clock with no change event, and the send returns once the repeats stop."""
    note = add_note(client=library_api, page_id=page)
    send_id = send(client=library_api, page_id=page, notes=[note]).json()["send_id"]
    report = written()
    first = library_api.post(_delivery(send_id=send_id), json=report, headers=MAIN)
    assert (first.status_code, first.json()["state"]) == (200, "typed")
    events = tray_events(db_uri=factory_home.db_uri)
    _age(factory_home=factory_home, send_id=send_id, seconds=121)
    repeated = library_api.post(_delivery(send_id=send_id), json=report, headers=MAIN)
    answer = repeated.json()
    assert (repeated.status_code, answer | {"updated_at": None}) == (200, first.json() | {"updated_at": None})
    assert answer["updated_at"] > first.json()["updated_at"]
    assert tray_events(db_uri=factory_home.db_uri) == events
    assert tray_notes(client=library_api, page_id=page) == []
    assert [(row["send_id"], row["state"]) for row in sends(client=library_api, page_id=page)] == [(send_id, "typed")]

    # The dialog is gone and no prompt read the send: the repeats stop.
    _age(factory_home=factory_home, send_id=send_id, seconds=121)
    assert tray_notes(client=library_api, page_id=page) == [note["note_id"]]
    stored = _stored(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reason) == ("returned", "not_delivered")
    # A repeat after the return leaves the send returned and its notes in the tray.
    late = library_api.post(_delivery(send_id=send_id), json=report, headers=MAIN)
    assert (late.status_code, late.json()["state"]) == (200, "returned")
    assert tray_notes(client=library_api, page_id=page) == [note["note_id"]]


def test_a_page_in_the_trash_still_lists_its_tray_and_its_open_sends(*, factory_home, library_api, page, writer):
    """The window still sees, resolves and gets back a trashed page's sends,
    while the page takes no new note or send until Restore."""
    kept = add_note(client=library_api, page_id=page)
    typed = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()["send_id"]
    assert library_api.post(_delivery(send_id=typed), json=written(), headers=MAIN).status_code == 200
    lost_note = add_note(client=library_api, page_id=page)
    lost = send(client=library_api, page_id=page, notes=[lost_note]).json()["send_id"]
    library.trash_page(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=page)

    assert [row["send_id"] for row in sends(client=library_api, page_id=page)] == [lost, typed]
    _age(factory_home=factory_home, send_id=lost, seconds=121)
    assert [row["send_id"] for row in sends(client=library_api, page_id=page)] == [typed]
    assert tray_notes(client=library_api, page_id=page) == [kept["note_id"], lost_note["note_id"]]
    resolved = library_api.post(_resolve(send_id=typed), headers=WINDOW)
    assert (resolved.status_code, resolved.json()["state"]) == (200, "resolved")
    assert sends(client=library_api, page_id=page) == []

    refused = send(client=library_api, page_id=page, notes=[kept])
    assert (refused.status_code, refused.json()) == (404, {"detail": "not_found"})
    added = library_api.post(FACTORY_TRAY_NOTES_PATH, json=note_body(page_id=page), headers=WINDOW)
    assert added.status_code == 404
    other = library_api.get(FACTORY_TRAY_SENDS_PATH, params={"page_id": "pg_missing", "open": True})
    assert other.status_code == 404


def test_resolve_waits_for_the_delivery_report_and_never_loses_notes(*, factory_home, library_api, page, writer):
    note = add_note(client=library_api, page_id=page)
    send_id = send(client=library_api, page_id=page, notes=[note]).json()["send_id"]
    # The user clicks Resolve while desktop main still types.
    early = library_api.post(_resolve(send_id=send_id), headers=WINDOW)
    assert (early.status_code, early.json()) == (409, {"detail": "delivery_pending"})
    returned = library_api.post(_delivery(send_id=send_id), json={"result": "queued", "reason": "not_delivered"},
                                headers=MAIN)
    assert (returned.status_code, returned.json()["state"]) == (200, "returned")
    assert tray_notes(client=library_api, page_id=page) == [note["note_id"]]
    closed = library_api.post(_resolve(send_id=send_id), headers=WINDOW)
    assert (closed.status_code, closed.json()) == (409, {"detail": "send_not_open"})
    assert [event[1] for event in tray_events(db_uri=factory_home.db_uri)] == ["sending", "returned"]


def test_resolve_closes_a_send_typed_at_the_writers_next_step(*, factory_home, library_api, page):
    ready_writer(db_uri=factory_home.db_uri, state="working")
    note = add_note(client=library_api, page_id=page)
    send_id = send(client=library_api, page_id=page, notes=[note]).json()["send_id"]
    library_api.post(_delivery(send_id=send_id), json=written(), headers=MAIN)
    resolved = library_api.post(_resolve(send_id=send_id), headers=WINDOW)
    assert (resolved.status_code, resolved.json()["state"]) == (200, "resolved")


def test_a_writer_whose_tab_the_user_closed_takes_the_send_until_its_terminal_exits(
    *, factory_home, library_api, page, writer,
):
    set_visibility(db_uri=factory_home.db_uri, session_id=WRITER, tab_open=False)
    note = add_note(client=library_api, page_id=page)
    answer = send(client=library_api, page_id=page, notes=[note]).json()
    assert (answer["delivered"], answer["writer_state"], answer["reason"]) == ("to_type", "idle", None)
    report = library_api.post(_delivery(send_id=answer["send_id"]), json=written(), headers=MAIN)
    assert report.json()["state"] == "typed"

    exit_writer(db_uri=factory_home.db_uri, seq=writer, exit_code=0)
    later = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    assert (later["delivered"], later["reason"]) == ("held", "tab_gone")


def test_the_notes_list_names_the_writer_and_the_pages_latest_return(*, factory_home, library_api, page):
    def listed() -> dict:
        response = library_api.get(FACTORY_TRAY_NOTES_PATH, params={"page_id": page})
        assert response.status_code == 200, response.text
        return response.json()

    assert (listed()["writer"], listed()["returned"]) == (None, None)
    ready_writer(db_uri=factory_home.db_uri, state="needs_you")
    assert listed()["writer"] == {"session_id": WRITER, "agent_name": WRITER_NAME, "harness": "claude_code"}

    note = add_note(client=library_api, page_id=page)
    held = send(client=library_api, page_id=page, notes=[note]).json()
    # A queued send carries its note, so nothing reads as returned until desktop main removes it.
    assert (held["delivered"], listed()["returned"]) == ("queued", None)
    removed = library_api.post(_delivery(send_id=held["send_id"]), headers=MAIN,
                               json={"result": "removed", "reason": "removed_by_user"})
    assert removed.status_code == 200, removed.text
    returned = listed()["returned"]
    stored = _stored(factory_home=factory_home, send_id=held["send_id"])
    assert returned == {
        "send_id": held["send_id"], "agent_name": WRITER_NAME, "reason": "removed_by_user",
        "returned_at": stored.updated_at.isoformat().replace("+00:00", "Z"),
    }
    # A later send that went out is the latest, so nothing reads as returned.
    set_state(db_uri=factory_home.db_uri, state="idle")
    send(client=library_api, page_id=page, notes=[note])
    assert listed()["returned"] is None


def test_the_notes_list_names_an_older_send_returned_after_a_newer_one_went_out(*, factory_home, library_api, page, writer):
    def returned() -> dict | None:
        response = library_api.get(FACTORY_TRAY_NOTES_PATH, params={"page_id": page})
        assert response.status_code == 200, response.text
        return response.json()["returned"]

    first = add_note(client=library_api, page_id=page)
    older = send(client=library_api, page_id=page, notes=[first]).json()["send_id"]
    newer = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()["send_id"]
    library_api.post(_delivery(send_id=newer), json=written(), headers=MAIN)
    _age(factory_home=factory_home, send_id=older, seconds=121)
    named = returned()
    assert (named["send_id"], named["reason"]) == (older, "not_delivered")
    assert tray_notes(client=library_api, page_id=page) == [first["note_id"]]
    # Once its note goes out again, the return says nothing, though the tray holds another note.
    again = send(client=library_api, page_id=page, notes=[first]).json()["send_id"]
    added = add_note(client=library_api, page_id=page)
    assert tray_notes(client=library_api, page_id=page) == [added["note_id"]]
    assert returned() is None
    library_api.post(_delivery(send_id=again), json={"result": "queued", "reason": "not_delivered"}, headers=MAIN)
    named = returned()
    assert (named["send_id"], named["reason"]) == (again, "not_delivered")
    # Nor once its note is removed.
    assert library_api.delete(_note_path(note_id=first["note_id"]), headers=WINDOW).status_code == 204
    assert tray_notes(client=library_api, page_id=page) == [added["note_id"]]
    assert returned() is None


def test_the_notes_list_names_the_send_that_came_back_last_not_the_one_made_last(
    *, factory_home, library_api, page, writer,
):
    older_note = add_note(client=library_api, page_id=page)
    older = send(client=library_api, page_id=page, notes=[older_note]).json()["send_id"]
    newer = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()["send_id"]
    # The newer send comes back first, and the tray takes the older one for lost after it.
    library_api.post(_delivery(send_id=newer), json={"result": "queued", "reason": "not_delivered"}, headers=MAIN)
    _age(factory_home=factory_home, send_id=older, seconds=121)
    response = library_api.get(FACTORY_TRAY_NOTES_PATH, params={"page_id": page})
    assert len(response.json()["notes"]) == 2
    named = response.json()["returned"]
    assert (named["send_id"], named["reason"]) == (older, "not_delivered")
    older_row, newer_row = (_stored(factory_home=factory_home, send_id=send_id) for send_id in (older, newer))
    assert older_row.created_at < newer_row.created_at and older_row.updated_at > newer_row.updated_at


@pytest.mark.parametrize("harness", get_args(TrayWriterHarness))
def test_the_notes_list_names_the_writers_harness(*, factory_home, library_api, page, harness):
    launch(db_uri=factory_home.db_uri, harness=harness)
    writer = library_api.get(FACTORY_TRAY_NOTES_PATH, params={"page_id": page}).json()["writer"]
    assert writer == {"session_id": WRITER, "agent_name": WRITER_NAME, "harness": harness}


def test_a_writer_in_another_project_is_no_writer_in_the_notes_list(*, factory_home, library_api, page):
    launch(db_uri=factory_home.db_uri, project="beta")
    assert library_api.get(FACTORY_TRAY_NOTES_PATH, params={"page_id": page}).json()["writer"] is None


def _locked(**_):
    """The error SQLite raises when another process holds the writer lock."""
    busy = sqlite3.OperationalError("database is locked")
    busy.sqlite_errorcode = sqlite3.SQLITE_BUSY
    raise OperationalError("BEGIN IMMEDIATE", {}, busy)


@contextmanager
def _busy_writer(**_):
    _locked()
    yield


def _denied(**_):
    raise PermissionError(errno.EACCES, "Permission denied")


@pytest.mark.parametrize(("failure", "error_class"), [
    ("unreadable-file", "PermissionError"),
    ("busy-writer", "OperationalError"),
    ("pending-write-busy-writer", "pending_write"),
    ("pending-write-unwritable-file", "pending_write"),
    ("file-too-large", "file_too_large"),
    ("file-link", "file_link"),
    ("file-not-text", "file_not_text"),
])
def test_a_send_whose_page_check_cannot_run_is_refused(
    *, factory_home, library_api, page, writer, monkeypatch, caplog, failure, error_class,
):
    note = add_note(client=library_api, page_id=page)
    detail = library_api.get(f"/api/v1/factory/library/pages/{page}").json()
    page_file = factory_home.home / "library" / detail["project_id"] / detail["path"]
    if failure == "unreadable-file":
        monkeypatch.setattr(library, "_read_page_file", _denied)
    elif failure == "busy-writer":
        # An outside edit takes the writer lock to keep it, and the lock stays busy.
        page_file.write_text("# Clock test\n\nEdited.\n")
        monkeypatch.setattr(library, "write_transaction", _busy_writer)
    elif failure == "file-too-large":
        page_file.write_bytes(b"x" * (LIBRARY_MAX_BODY_BYTES + 1))
    elif failure == "file-not-text":
        page_file.write_bytes(b"# Clock test\n\n\xff\xfe edited\n")
    elif failure == "file-link":
        # The link's target holds an edit the Library never reads through a link.
        elsewhere = factory_home.home / "elsewhere.md"
        elsewhere.write_text("# Clock test\n\nEdited elsewhere.\n")
        page_file.unlink()
        page_file.symlink_to(elsewhere)
    else:
        with write_transaction(db_uri=factory_home.db_uri) as session:
            row = session.get(LibraryPageRow, page)
            row.pending_version = row.head_version
            session.add(row)
        # The publish leaves its marker, so the check returns "pending".
        if failure == "pending-write-busy-writer":
            monkeypatch.setattr(library, "write_transaction", _busy_writer)
        else:
            monkeypatch.setattr(library, "_publish_file", _denied)
    with caplog.at_level(logging.WARNING, logger="cowork.factory.tray"):
        response = send(client=library_api, page_id=page, notes=[note])
    assert (response.status_code, response.json()) == (409, {"detail": "page_check_failed"})
    assert [(record.event, record.error_class) for record in caplog.records if record.name == "cowork.factory.tray"] == [
        ("factory_tray_page_check_failed", error_class),
    ]
    assert tray_notes(client=library_api, page_id=page) == [note["note_id"]]
    assert sends(client=library_api, page_id=page, open=False) == [] and tray_events(db_uri=factory_home.db_uri) == []


def test_a_note_list_or_send_body_the_route_cannot_read_answers_invalid_argument(*, factory_home, library_api, page):
    for response in (
        library_api.get(FACTORY_TRAY_NOTES_PATH),
        library_api.post(FACTORY_TRAY_NOTES_PATH, json={"page_id": page}, headers=WINDOW),
        library_api.post(FACTORY_TRAY_SEND_PATH, json={"page_id": page, "notes": [
            {"note_id": "tn_1", "resolved_version": 1, "line": 10_000_001},
        ]}, headers=MAIN),
    ):
        assert (response.status_code, response.json()) == (422, {"detail": "invalid_argument"})
