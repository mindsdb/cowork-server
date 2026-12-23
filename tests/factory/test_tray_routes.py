"""The Library tray's routes: notes, sends, deliveries and resolves, their guards, and the writer's state."""

import ast
import errno
import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from itertools import product
from pathlib import Path
from typing import get_args

import pytest
from sqlalchemy.exc import OperationalError
from sqlmodel import select

from cowork import app_secret
from cowork.factory import library, tray, tray_routes
from cowork.factory.claude_agent_view import record_sidecar_restart
from cowork.factory.contract import (
    FACTORY_SIGNED_IN_HEADER,
    FACTORY_TRAY_COORDINATOR_PATH,
    FACTORY_TRAY_PREVIEW_PATH,
    FACTORY_TRAY_DELIVERY_PATH,
    FACTORY_TRAY_NOTE_PATH,
    FACTORY_TRAY_NOTES_PATH,
    FACTORY_TRAY_RELEASE_PATH,
    FACTORY_TRAY_RESOLVE_PATH,
    FACTORY_TRAY_RETRY_PATH,
    FACTORY_TRAY_SEND_PATH,
    FACTORY_TRAY_SENDS_PATH,
    FACTORY_TRAY_TAKE_BACK_PATH,
    LIBRARY_MAX_BODY_BYTES,
    TRAY_SUBMIT_CHECK_SECONDS,
)
from cowork.factory.hosted_tabs import set_visibility
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import (
    FactoryEventRow, FactoryHostedTab, FactorySessionRow, LibraryPageRow, LibraryTrayNoteRow, LibraryTraySendRow,
)
from cowork.factory.session_state import LineArguments, SessionProjection, SessionState, WatchCause, WatchLevel
from cowork.factory.session_stops import StopAttempt
from cowork.factory.tray_checks import settle_due_sends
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
    hook,
    hook_capability,
    launch,
    note_body,
    ready_writer,
    release,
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


def test_a_repeated_save_while_a_send_waits_proposed_answers_the_note_it_carries(
    *, factory_home, library_api, page, writer,
):
    exit_writer(db_uri=factory_home.db_uri, seq=writer, exit_code=0)
    first = add_note(client=library_api, page_id=page, request_id=REQUEST)
    sent = send(client=library_api, page_id=page, notes=[first]).json()
    assert sent["delivered"] == "proposed"
    assert add_note(client=library_api, page_id=page, request_id=REQUEST) == first
    assert tray_notes(client=library_api, page_id=page) == []
    returned = library_api.post(_back_to_tray(send_id=sent["send_id"]), headers=WINDOW)
    assert returned.status_code == 200, returned.text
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
        ("POST", FACTORY_TRAY_PREVIEW_PATH, {"page_id": page_id, "notes": []}),
        ("POST", FACTORY_TRAY_COORDINATOR_PATH.replace("{send_id}", "snd_1"), {}),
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
])
def test_a_queued_delivery_returns_the_notes_to_the_tray(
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


def test_a_tab_gone_report_on_a_sending_send_needs_attention_and_keeps_its_notes_out(
    *, factory_home, library_api, page, writer,
):
    """The writer's terminal went away while desktop main typed the send: it
    reads Needs attention, and its notes stay out of the tray for Retry."""
    note = add_note(client=library_api, page_id=page)
    send_id = send(client=library_api, page_id=page, notes=[note]).json()["send_id"]
    gone = library_api.post(_delivery(send_id=send_id), json={"result": "tab_gone"}, headers=MAIN)
    assert (gone.status_code, gone.json()["state"], gone.json()["reason"], gone.json()["closed"]) == (
        200, "needs_attention", "tab_gone", False,
    )
    assert tray_notes(client=library_api, page_id=page) == []
    assert [(row["send_id"], row["state"]) for row in sends(client=library_api, page_id=page)] == [
        (send_id, "needs_attention"),
    ]
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (send_id, "needs_attention", "tab_gone", "window")
    # The same report again answers it as it stands, and another one is refused.
    again = library_api.post(_delivery(send_id=send_id), json={"result": "tab_gone"}, headers=MAIN)
    assert (again.status_code, again.json()["state"]) == (200, "needs_attention")
    assert library_api.post(_delivery(send_id=send_id), json=written(), headers=MAIN).status_code == 409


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
        {"note_id": old["note_id"], "resolved_version": 1, "line": 3, "number": 1},
        {"note_id": fresh["note_id"], "resolved_version": 2, "line": 3, "number": 2},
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


@pytest.mark.parametrize(("harness", "delivered"), [("codex_tab", "to_type"), ("codex_engine", "started"), ("anton", "queued")])
def test_a_send_delivers_to_the_page_writers_harness(*, factory_home, library_api, page, harness, delivered, monkeypatch):
    if harness == "codex_tab":
        ready_writer(db_uri=factory_home.db_uri, harness=harness)
    else:
        launch(db_uri=factory_home.db_uri, harness=harness)
    if harness == "codex_engine":
        monkeypatch.setattr(tray, "_deliver_native", lambda **_: "started")
    note = add_note(client=library_api, page_id=page)
    response = send(client=library_api, page_id=page, notes=[note])
    assert response.status_code == 200, response.text
    result = response.json()
    assert (result["session_id"], result["harness"], result["delivered"]) == (WRITER, harness, delivered)
    assert tray_notes(client=library_api, page_id=page) == []
    if harness == "anton":
        assert (result["conversation_id"], result["project_id"]) == (WRITER, "alpha")
        assert result["parts"] and result["anton_attempt_id"]
        library_api.post(_delivery(send_id=result["send_id"]), headers=MAIN,
                         json={**written(), "recipient_session_id": WRITER,
                               "anton_attempt_id": result["anton_attempt_id"]}).raise_for_status()
        assert _stored(factory_home=factory_home, send_id=result["send_id"]).state == "next_step"


def _send_body(*, page, note, **options):
    return {"page_id": page, "notes": [{"note_id": note["note_id"], "resolved_version": 1, "number": 1, "line": 3}],
            **options}


@pytest.mark.parametrize(("intent", "reply"), [
    ("discuss", "The timer now agrees with the wall clock."),
    ("start_line", "Correct the timer drift and add a regression test."),
])
def test_hosted_codex_joins_the_submitted_notes_and_their_answer(factory_home, library_api, page, intent, reply):
    from cowork.capability_tokens import CapabilityRecord, SessionScope
    from cowork.factory.codex_hook_adapter import store_hook
    from cowork.factory.codex_hook_inputs import CODEX_HOOK_INPUT
    from cowork.factory.hooks import ReceivedHook
    from cowork.factory.models import FactoryEventRow

    uri = factory_home.db_uri
    seq = ready_writer(db_uri=uri, harness="codex_tab")
    scope = SessionScope(db_uri=uri, user_id=OWNER, project_id="alpha", work_item_id="wi_12",
                         harness="codex_tab", flow_agent="build", launch_mode=None, launch_seq=seq)
    capability = CapabilityRecord(purpose="hooks", session_id=WRITER, scope=scope)
    note = add_note(client=library_api, page_id=page, note="Why did it drift?")
    answer = library_api.post(FACTORY_TRAY_SEND_PATH, headers=MAIN, json=_send_body(page=page, note=note, intent=intent))
    assert answer.status_code == 200, answer.text
    sent = answer.json()
    send_id = sent["send_id"]
    library_api.post(_delivery(send_id=send_id), headers=MAIN, json=written()).raise_for_status()
    prompt = "".join(part["text"] for part in sent["parts"])
    for fields in ({"hook_event_name": "UserPromptSubmit", "prompt": prompt},
                   {"hook_event_name": "Stop", "last_assistant_message": reply}):
        payload = CODEX_HOOK_INPUT.validate_python({
            "session_id": "01a23649-2cef-75f0-9efd-87639cef119f", "turn_id": "codex-turn", **fields,
        })
        hook = ReceivedHook(capability=capability, payload=payload, received_at=datetime.now(UTC))
        assert store_hook(hook=hook)
        assert not store_hook(hook=hook)
    stored = _stored(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reply, stored.reading_prompt_id) == ("answered", reply, "codex-turn")
    with read_transaction(db_uri=uri) as db:
        started = db.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "turn.started",
                                                       FactoryEventRow.session_id == WRITER)).one()
    assert {span["origin"] for span in started.data["spans"]} == {"typed", "tray_fence"}


@pytest.mark.parametrize("state", ["stopping", "stopped", "interrupted", "failed"])
def test_stopped_engine_keeps_notes_until_a_person_resumes(factory_home, library_api, page, state, monkeypatch):
    launch(db_uri=factory_home.db_uri, harness="codex_engine")
    set_state(db_uri=factory_home.db_uri, state=state)
    monkeypatch.setattr(tray, "_deliver_native", lambda **_: pytest.fail("resumed a stopped agent"))
    note = add_note(client=library_api, page_id=page)
    preview = library_api.post(FACTORY_TRAY_PREVIEW_PATH, headers=WINDOW, json=_send_body(page=page, note=note))
    assert preview.status_code == 200 and 0 < preview.json()["length"] <= preview.json()["limit"]
    result = send(client=library_api, page_id=page, notes=[note])
    assert (result.status_code, result.headers["X-Cowork-Reason"]) == (422, "engine_unavailable")
    assert tray_notes(client=library_api, page_id=page) == [note["note_id"]]
    assert sends(client=library_api, page_id=page) == []


def _coordinator(*, db_uri, harness="claude_code", state="idle"):
    from cowork.factory.event_stream import append_event
    from cowork.factory.events import SessionLaunching, SessionLaunchingData

    coord = "a3161e32-e525-4a49-8238-dcf69aa321c6"
    launch_event = SessionLaunching(
        user_id=OWNER, project_id="alpha", session_id=coord, harness=harness, source="launcher",
        data=SessionLaunchingData(name="coord-alpha", mode="manual", flow_agent="coordinator",
                                  launch_mode="own_login" if harness == "claude_code" else None),
    )
    seq = append_event(db_uri=db_uri, event=launch_event).row.seq
    if harness in {"claude_code", "codex_tab"}:
        spawn(db_uri=db_uri, session_id=coord, expected_seq=seq)
    set_state(db_uri=db_uri, state=state, session_id=coord)
    return coord


def _send_for_native_transfer(*, factory_home, library_api, page, harness):
    coord = _coordinator(db_uri=factory_home.db_uri, harness=harness)
    note = add_note(client=library_api, page_id=page)
    sent = send(client=library_api, page_id=page, notes=[note]).json()
    send_id = sent["send_id"]
    lost = library_api.post(_delivery(send_id=send_id), headers=MAIN, json={"result": "tab_gone"})
    assert lost.json()["state"] == "needs_attention"
    return send_id, coord


def _assert_dispatched_without_payload(response):
    assert response.status_code == 200, response.text
    answer = response.json()
    assert (answer["delivered"], answer["parts"], answer["reason"]) == ("already_dispatched", [], None)
    assert {"conversation_id", "project_id", "anton_attempt_id"}.isdisjoint(answer)


def test_anton_replays_only_the_unclaimed_transfer_or_retry_to_its_original_recipient(
    factory_home, library_api, page, writer, monkeypatch,
):
    from cowork.factory import tray_anton
    from cowork.factory.input_contracts import TrayInput

    db_uri = factory_home.db_uri
    send_id, coord = _send_for_native_transfer(factory_home=factory_home, library_api=library_api, page=page, harness="anton")
    transfer = FACTORY_TRAY_COORDINATOR_PATH.format(send_id=send_id)
    retry = FACTORY_TRAY_RETRY_PATH.format(send_id=send_id)
    first, second = {"attempt_id": "ra_" + "c" * 32}, {"attempt_id": "ra_" + "d" * 32}

    def post(path, attempt):
        response = library_api.post(path, json=attempt, headers=MAIN)
        assert response.status_code == 200, response.text
        return response

    def claim(handoff):
        text = "".join(part["text"] for part in handoff["parts"])
        attempt = handoff["anton_attempt_id"]
        admission = tray_anton.AntonTrayAdmission(db_uri=db_uri, owner=OWNER, session_id=coord, project_id="alpha",
                                                  attempt_id=attempt, key=TrayInput.from_text(text=text, attempt_id=attempt))
        admission.claim()
        return admission

    monkeypatch.setattr(tray_anton, "has_branch_authority", lambda **_: True)
    original = post(transfer, first).json()
    assert (original["delivered"], original["conversation_id"], original["project_id"], original["anton_attempt_id"]) == (
        "queued", coord, "alpha", first["attempt_id"],
    )
    assert original["parts"] and post(transfer, first).json() == original
    _assert_dispatched_without_payload(post(retry, first))
    admitted = claim(original)
    _assert_dispatched_without_payload(post(transfer, first))

    admitted.release(busy=True)
    deadline = _stored(factory_home=factory_home, send_id=send_id).check_due_at
    assert deadline and settle_due_sends(db_uri=db_uri, now=deadline) == 1
    retried = post(retry, second).json()
    assert retried["anton_attempt_id"] == second["attempt_id"] and retried["conversation_id"] == coord
    assert post(retry, second).json() == retried
    _assert_dispatched_without_payload(post(transfer, first))
    admitted = claim(retried)
    _assert_dispatched_without_payload(post(retry, second))
    admitted.release(busy=False)
    _assert_dispatched_without_payload(post(retry, second))


def test_engine_transfer_and_retry_replays_never_type_or_dispatch_again(factory_home, library_api, page, writer, monkeypatch):
    send_id, _ = _send_for_native_transfer(factory_home=factory_home, library_api=library_api, page=page, harness="codex_engine")
    transfer = FACTORY_TRAY_COORDINATOR_PATH.format(send_id=send_id)
    retry = FACTORY_TRAY_RETRY_PATH.format(send_id=send_id)
    first, second = {"attempt_id": "ra_" + "e" * 32}, {"attempt_id": "ra_" + "f" * 32}
    calls = []

    def dispatch(**fields):
        calls.append(fields["send_id"])
        return "started"

    monkeypatch.setattr(tray, "_deliver_native", dispatch)
    original = library_api.post(transfer, json=first, headers=MAIN).json()
    assert (original["delivered"], original["parts"]) == ("started", [])
    # Leave the sidecar dispatch outstanding: duplicate requests can arrive before Code records its claim.
    _assert_dispatched_without_payload(library_api.post(transfer, json=first, headers=MAIN))
    _assert_dispatched_without_payload(library_api.post(retry, json=first, headers=MAIN))
    assert calls == [send_id]
    with write_transaction(db_uri=factory_home.db_uri) as db:
        row = db.get(LibraryTraySendRow, send_id)
        row.state, row.reason = "needs_attention", "turn_error"
    assert library_api.post(retry, json=second, headers=MAIN).json()["delivered"] == "started"
    _assert_dispatched_without_payload(library_api.post(retry, json=second, headers=MAIN))
    _assert_dispatched_without_payload(library_api.post(transfer, json=first, headers=MAIN))
    assert calls == [send_id, send_id]


def test_only_the_page_selects_the_writer_and_a_transfer_moves_its_read_access_once(
    *, factory_home, library_api, page, writer,
):
    db_uri = factory_home.db_uri
    coord = _coordinator(db_uri=db_uri, harness="codex_tab")
    note = add_note(client=library_api, page_id=page)
    body = _send_body(page=page, note=note, to="writer", session=coord, summary="What next?", intent="start_line")
    sent = library_api.post(FACTORY_TRAY_SEND_PATH, json=body, headers=MAIN)
    assert sent.status_code == 200, sent.text
    answer = sent.json()
    send_id = answer["send_id"]
    text = "".join(part["text"] for part in answer["parts"])
    assert text.startswith(f"{send_id}: What next?\n") and text.index("What next?") < text.index("Passage 1")
    assert "one start line" in text and answer["session_id"] == WRITER
    assert _stored(factory_home=factory_home, send_id=send_id).recipient_reason == "wrote_page"

    def read(recipient):
        return tray.read_send_notes(db_uri=db_uri, owner_user_id=OWNER, project_id="alpha", session_id=recipient,
                                    send_id=send_id, cursor=None)

    before = read(WRITER)
    assert (before.intent, before.summary, read(coord)) == ("start_line", "What next?", None)
    lost = library_api.post(_delivery(send_id=send_id), headers=MAIN, json={"result": "tab_gone"})
    assert lost.json()["state"] == "needs_attention"
    route = FACTORY_TRAY_COORDINATOR_PATH.replace("{send_id}", send_id)
    attempt = {"attempt_id": "ra_" + "a" * 32}
    refused = library_api.post(route, json=attempt, headers={FACTORY_SIGNED_IN_HEADER: "1"})
    assert (refused.status_code, refused.headers["X-Cowork-Reason"]) == (403, "window_proof_required")
    assert read(coord) is None and read(WRITER) == before
    moved = library_api.post(route, json=attempt, headers=MAIN)
    assert moved.status_code == 200, moved.text
    assert (moved.json()["send_id"], moved.json()["session_id"], moved.json()["delivered"]) == (send_id, coord, "to_type")
    assert read(coord) == before and read(WRITER) is None
    stored = _stored(factory_home=factory_home, send_id=send_id)
    assert (stored.recipient_kind, stored.recipient_reason, stored.harness) == ("coordinator", "moved_to_coordinator", "codex_tab")
    replay = library_api.post(route, json=attempt, headers=MAIN)
    assert replay.json() == moved.json()  # The original payload may never have reached main.
    release_path = FACTORY_TRAY_RELEASE_PATH.replace("{send_id}", send_id)
    stale_release = library_api.post(release_path, json={"recipient_session_id": WRITER}, headers=MAIN)
    assert (stale_release.status_code, stale_release.json()["detail"]) == (409, "delivery_conflict")
    assert library_api.post(_delivery(send_id=send_id), headers=MAIN, json=written()).status_code == 409
    assert library_api.post(_delivery(send_id=send_id), headers=MAIN, json={
        **written(), "recipient_session_id": WRITER,
    }).status_code == 409
    stalled = library_api.post(_delivery(send_id=send_id), headers=MAIN, json={
        "result": "tab_gone", "recipient_session_id": coord,
    })
    assert stalled.json()["state"] == "needs_attention"
    retry_path = FACTORY_TRAY_RETRY_PATH.replace("{send_id}", send_id)
    assert library_api.post(retry_path, json=attempt, headers=MAIN).json()["delivered"] == "already_dispatched"
    retried = library_api.post(retry_path, headers=MAIN, json={"attempt_id": "ra_" + "b" * 32})
    assert (retried.json()["delivered"], retried.json()["session_id"]) == ("to_type", coord)
    replay = library_api.post(route, json=attempt, headers=MAIN)
    assert (replay.json()["delivered"], replay.json()["parts"]) == ("already_dispatched", [])
    assert library_api.post(_delivery(send_id=send_id), headers=MAIN, json={
        **written(), "recipient_session_id": coord,
    }).json()["state"] == "typed"
    acknowledged = library_api.post(route, json=attempt, headers=MAIN).json()
    assert (acknowledged["delivered"], acknowledged["parts"]) == ("already_dispatched", [])
    assert read(coord) == before and read(WRITER) is None


def test_a_source_page_can_send_only_to_the_project_coordinator(*, factory_home, library_api, page):
    db_uri = factory_home.db_uri
    with write_transaction(db_uri=db_uri) as session:
        row = session.get(LibraryPageRow, page)
        row.writer_session_id = None
        session.add(row)
    note = add_note(client=library_api, page_id=page)
    body = _send_body(page=page, note=note, to="coordinator")
    no_coordinator = library_api.post(FACTORY_TRAY_SEND_PATH, headers=MAIN, json=body)
    assert (no_coordinator.status_code, no_coordinator.headers["X-Cowork-Reason"]) == (422, "no_coordinator")
    coord = _coordinator(db_uri=db_uri, harness="codex_tab", state="needs_you")
    options = library_api.get(FACTORY_TRAY_NOTES_PATH, params={"page_id": page}).json()
    assert options["writer"] is None and options["coordinator"]["session_id"] == coord
    assert options["coordinator"]["state"] == "needs_you"
    no_writer = library_api.post(FACTORY_TRAY_SEND_PATH, headers=MAIN, json={**body, "to": "writer"})
    assert no_writer.headers["X-Cowork-Reason"] == "no_writer"
    send_to_coord = library_api.post(FACTORY_TRAY_SEND_PATH, headers=MAIN, json=body)
    assert (send_to_coord.json()["session_id"], send_to_coord.json()["delivered"]) == (coord, "queued")


def test_the_page_and_each_send_take_the_writers_context_at_read_time(*, factory_home, library_api, page, writer):
    from cowork.factory.event_stream import append_event
    from cowork.factory.events import Compacted, CompactedData

    db_uri = factory_home.db_uri
    path = f"/api/v1/factory/library/pages/{page}"
    assert library_api.get(path).json()["writer_context"] == "same"
    first = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    append_event(db_uri=db_uri, event=Compacted(user_id=OWNER, project_id="alpha", session_id=WRITER,
                 harness="claude_code", source="hook", data=CompactedData(trigger="manual")))
    assert library_api.get(path).json()["writer_context"] == "restarted"
    second = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    assert _stored(factory_home=factory_home, send_id=first["send_id"]).writer_context == "same"
    assert _stored(factory_home=factory_home, send_id=second["send_id"]).writer_context == "restarted"
    set_state(db_uri=db_uri, state="idle", watch_level="none")
    assert library_api.get(path).json()["writer_context"] == "unknown"
    set_state(db_uri=db_uri, state="done")
    assert library_api.get(path).json()["writer_context"] == "ended"


def test_a_failed_context_read_leaves_the_writer_send_available(*, factory_home, library_api, page, writer, monkeypatch):
    def unavailable(**_):
        raise OperationalError("read context", {}, sqlite3.OperationalError("unavailable"))

    monkeypatch.setattr(tray, "_observed_context", unavailable)
    assert library_api.get(f"/api/v1/factory/library/pages/{page}").json()["writer_context"] == "unknown"
    note = add_note(client=library_api, page_id=page)
    answer = send(client=library_api, page_id=page, notes=[note]).json()
    assert (answer["delivered"], answer["session_id"]) == ("to_type", WRITER)
    assert _stored(factory_home=factory_home, send_id=answer["send_id"]).writer_context == "unknown"


def test_deleted_records_keep_an_ended_page_writers_context(factory_home, library_api, page, writer):
    from cowork.factory.records_delete import delete_agent_records

    exit_writer(db_uri=factory_home.db_uri, seq=writer, exit_code=0)
    set_state(db_uri=factory_home.db_uri, state="done")
    delete_agent_records(db_uri=factory_home.db_uri, user_id=OWNER, session_id=WRITER)
    detail = library_api.get(f"/api/v1/factory/library/pages/{page}").json()
    assert (detail["writer_session_id"], detail["writer_context"]) == (WRITER, "ended")


@pytest.mark.parametrize(("harness", "expected_limit"), [("codex_engine", 200_000), ("codex_tab", 1_048_576)])
def test_preview_measures_the_complete_message_and_send_rechecks_the_limit(*, factory_home, library_api, page,
                                                                          harness, expected_limit, monkeypatch):
    launch(db_uri=factory_home.db_uri, harness=harness)
    note = add_note(client=library_api, page_id=page, note="a note with an emoji 🐱")
    body = _send_body(page=page, note=note, summary="what changed?")
    preview = library_api.post(FACTORY_TRAY_PREVIEW_PATH, headers=WINDOW, json=body)
    assert preview.status_code == 200, preview.text
    measured = preview.json()
    assert measured["limit"] == expected_limit and measured["length"] > len(body["summary"])
    assert tray_notes(client=library_api, page_id=page) == [note["note_id"]]
    limit_name = "TRAY_CODEX_ENGINE_MAX_CHARS" if harness == "codex_engine" else "TRAY_CODEX_TAB_MAX_CHARS"
    monkeypatch.setattr(tray, limit_name, measured["length"] - 1)
    refusal = library_api.post(FACTORY_TRAY_SEND_PATH, headers=MAIN, json=body)
    assert (refusal.status_code, refusal.headers["X-Cowork-Reason"]) == (422, "message_too_long")
    assert tray_notes(client=library_api, page_id=page) == [note["note_id"]]
    assert sends(client=library_api, page_id=page) == []


def test_a_truncated_launch_snapshot_still_identifies_the_pages_writer(*, factory_home, library_api, page, writer):
    """Older launches kept the writer's role even when the nested picks were truncated."""
    exit_writer(db_uri=factory_home.db_uri, seq=writer, exit_code=0)
    with write_transaction(db_uri=factory_home.db_uri) as session:
        event = session.get(FactoryEventRow, writer)
        event.data = {**event.data, "launch": "[truncated]"}
    listed = library_api.get(FACTORY_TRAY_NOTES_PATH, params={"page_id": page}, headers=WINDOW)
    assert listed.status_code == 200, listed.text
    assert listed.json()["writer"]["session_id"] == WRITER
    note = add_note(client=library_api, page_id=page)
    answer = send(client=library_api, page_id=page, notes=[note]).json()
    assert (answer["delivered"], answer["session_id"]) == ("proposed", WRITER)


def test_a_writer_whose_terminal_exited_on_its_end_takes_the_send_proposed(*, factory_home, library_api, page, writer):
    """Exit 0 is the agent's end, so the send waits for the user's go to reopen it (``test_tray_reopen``)."""
    exit_writer(db_uri=factory_home.db_uri, seq=writer, exit_code=0)
    note = add_note(client=library_api, page_id=page)
    answer = send(client=library_api, page_id=page, notes=[note]).json()
    assert (answer["delivered"], answer["reason"], answer["reopen"]["go"]) == ("proposed", None, "open")
    assert tray_notes(client=library_api, page_id=page) == []


@pytest.mark.parametrize("harness", ["codex_tab", "codex_engine", "anton"])
def test_an_ended_writer_of_every_harness_takes_the_send_proposed(*, factory_home, library_api, page, harness):
    db_uri = factory_home.db_uri
    seq = launch(db_uri=db_uri, harness=harness)
    if harness == "codex_tab":
        spawn(db_uri=db_uri, expected_seq=seq)
        with write_transaction(db_uri=db_uri) as session:
            # End agent closed the tab, so its launch is no longer open.
            tab = session.get(FactoryHostedTab, WRITER)
            tab.pid, tab.closed_at = None, datetime.now(UTC)
            session.add(tab)
    set_state(db_uri=db_uri, state="done")
    note = add_note(client=library_api, page_id=page)
    answer = send(client=library_api, page_id=page, notes=[note]).json()
    assert (answer["delivered"], answer["harness"], answer["reopen"]["go"]) == ("proposed", harness, "open")
    assert tray_notes(client=library_api, page_id=page) == []
    (row,) = sends(client=library_api, page_id=page)
    assert (row["state"], row["reopen"]) == ("proposed", answer["reopen"])


def test_an_ended_row_whose_terminal_still_runs_still_holds_the_send(*, factory_home, library_api, page, writer):
    """The row reads Ended before the terminal's exit reaches Cowork, so the send waits in desktop main's queue."""
    set_state(db_uri=factory_home.db_uri, state="done")
    note = add_note(client=library_api, page_id=page)
    answer = send(client=library_api, page_id=page, notes=[note]).json()
    assert (answer["delivered"], answer["reason"], answer.get("reopen")) == ("queued", "no_input_state", None)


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


def test_a_writer_with_no_tab_for_its_open_launch_takes_the_send_its_screen_reads_clear(
    *, factory_home, library_api, page,
):
    launch(db_uri=factory_home.db_uri)
    spawn(db_uri=factory_home.db_uri)
    set_state(db_uri=factory_home.db_uri, state="idle")
    # A relaunch the desktop hasn't registered a tab for yet, though its mirror reads the tab's screen.
    launch(db_uri=factory_home.db_uri)
    set_state(db_uri=factory_home.db_uri, state="idle")
    answer = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)],
                  screen_box="clear").json()
    assert (answer["delivered"], answer["writer_state"]) == ("to_type", "idle")


def test_a_claude_code_writer_with_no_tab_for_its_open_launch_holds_the_send_while_its_screen_reads_a_running_turn(
    *, factory_home, library_api, page,
):
    launch(db_uri=factory_home.db_uri)
    spawn(db_uri=factory_home.db_uri)
    # A relaunch the desktop hasn't registered a tab for yet, though its mirror reads the tab's screen.
    launch(db_uri=factory_home.db_uri)
    set_state(db_uri=factory_home.db_uri, state="idle")
    answer = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)],
                  screen_turn="working", screen_box="clear").json()
    assert (answer["delivered"], answer["reason"]) == ("queued", "no_input_state")
    # The turn ends, and the send types.
    released = release(client=library_api, send_id=answer["send_id"], screen_turn="idle", screen_box="clear").json()
    assert (released["delivered"], released["writer_state"]) == ("to_type", "idle")


@pytest.mark.parametrize(("state", "reason"), [
    # A Resume's launch, so the send waits behind its prompt.
    ("stopped", "stopped"), ("waiting_on_trust", "no_input_state"), ("limit_reached", "no_input_state"),
])
@pytest.mark.parametrize("box", ["clear", "text"])
def test_a_writer_with_no_tab_for_its_open_launch_holds_the_send_in_a_held_state(
    *, factory_home, library_api, page, state, reason, box,
):
    launch(db_uri=factory_home.db_uri)
    spawn(db_uri=factory_home.db_uri)
    set_state(db_uri=factory_home.db_uri, state="idle")
    # A relaunch the desktop hasn't registered a tab for yet.
    launch(db_uri=factory_home.db_uri)
    set_state(db_uri=factory_home.db_uri, state=state)
    answer = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)],
                  screen_turn="idle", screen_box=box).json()
    assert (answer["delivered"], answer["reason"]) == ("queued", reason)


@pytest.mark.parametrize(("row", "held", "writer_state"), [
    pytest.param({"state": "needs_you", "blocking": True}, "needs_you", "working", id="open-ask"),
    pytest.param({"state": "waiting_outside"}, "no_input_state", "idle", id="background-task"),
    pytest.param({"state": "starting", "watch_level": "none"}, "no_input_state", "idle", id="starting"),
    pytest.param({"state": "idle", "watch_level": "agent_list", "watch_cause": "no_hooks"}, "no_input_state", "idle",
                 id="no-hooks"),
])
def test_a_draft_leaves_the_send_to_desktop_mains_own_check_and_send_anyway_types_it(
    *, factory_home, library_api, page, writer, row, held, writer_state,
):
    """The user's draft fills the writer's box while the writer's row alone would hold the send. The sidecar answers
    ``to_type`` for that read, so the item waits as ``unsent_text``, desktop main's own reason, and never goes back
    to the row's reason. Send anyway posts the same read and types."""
    set_state(db_uri=factory_home.db_uri, **row)
    answer = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    assert (answer["delivered"], answer["reason"]) == ("queued", held)
    send_id = answer["send_id"]
    for _ in range(2):
        released = release(client=library_api, send_id=send_id, screen_box="text").json()
        assert (released["delivered"], released["writer_state"]) == ("to_type", writer_state)
        library_api.post(_delivery(send_id=send_id), headers=MAIN,
                         json={"result": "queued", "reason": "unsent_text"}).raise_for_status()
        stored = _stored(factory_home=factory_home, send_id=send_id)
        assert (stored.state, stored.reason) == ("queued", "unsent_text")
    assert release(client=library_api, send_id=send_id, screen_box="text").json()["delivered"] == "to_type"
    library_api.post(_delivery(send_id=send_id), headers=MAIN, json=written()).raise_for_status()
    assert _stored(factory_home=factory_home, send_id=send_id).state == (
        "next_step" if writer_state == "working" else "typed"
    )
    # A new send meets the same draft with the same answer.
    fresh = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)],
                 screen_box="text").json()
    assert (fresh["delivered"], fresh["writer_state"]) == ("to_type", writer_state)


@pytest.mark.parametrize(("resets_in", "delivered", "reason"), [
    (timedelta(minutes=-1), "to_type", None),
    (timedelta(minutes=5), "queued", "no_input_state"),
    (None, "queued", "no_input_state"),
])
def test_a_send_to_a_limited_writer_types_once_the_stored_reset_time_has_passed(
    *, factory_home, library_api, page, writer, resets_in, delivered, reason,
):
    until = None if resets_in is None else datetime.now(UTC) + resets_in
    set_state(db_uri=factory_home.db_uri, state="limit_reached", until=until)
    answer = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)],
                  screen_box="clear").json()
    assert (answer["delivered"], answer["reason"]) == (delivered, reason)


@pytest.mark.parametrize(("screen_session", "delivered", "reason", "writer_state"), [
    (WRITER, "to_type", None, "working"),
    # A clear box read of another session's tab changes nothing.
    ("someone-else", "queued", "needs_you", None),
])
def test_a_send_whose_writers_screen_reads_a_clear_box_types_into_a_needs_you_writer(
    *, factory_home, library_api, page, writer, screen_session, delivered, reason, writer_state,
):
    set_state(db_uri=factory_home.db_uri, state="needs_you", blocking=True)
    answer = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)],
                  screen_box="clear", screen_session=screen_session).json()
    assert (answer["delivered"], answer["reason"], answer["writer_state"]) == (delivered, reason, writer_state)


@pytest.mark.parametrize(("screen_session", "delivered", "writer_state"), [
    (WRITER, "to_type", "idle"),
    ("someone-else", "queued", None),
])
def test_a_release_whose_writers_screen_reads_a_clear_box_types_into_a_needs_you_writer(
    *, factory_home, library_api, page, writer, screen_session, delivered, writer_state,
):
    set_state(db_uri=factory_home.db_uri, state="needs_you", blocking=True)
    held = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    assert (held["delivered"], held["reason"]) == ("queued", "needs_you")
    # The screen reads the box clear and the turn idle, as under the ask's dialog once the user dismissed it.
    answer = release(client=library_api, send_id=held["send_id"], screen_turn="idle", screen_box="clear",
                     screen_session=screen_session).json()
    assert (answer["delivered"], answer["writer_state"]) == (delivered, writer_state)
    assert _stored(factory_home=factory_home, send_id=held["send_id"]).state == (
        "sending" if delivered == "to_type" else "queued"
    )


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
    library_api.post(_delivery(send_id=send_id), json={"result": "queued", "reason": "not_delivered"}, headers=MAIN)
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


#: The clock each ``writer_answer`` case reads.
NOW = datetime(2026, 12, 5, 13, tzinfo=UTC)


def _projection(
    *, state: SessionState, watch_level: str = "full", blocking: bool = False, harness: str = "claude_code",
    watch_cause: str | None = None,
) -> SessionProjection:
    base = SessionProjection.model_validate({
        "session_id": WRITER, "project_id": "alpha", "work_item_id": None, "name": WRITER_NAME,
        "harness": harness, "flow_agent": "build", "pick": {"harness": harness, "mode": "manual"},
        "state": state, "state_since": "2026-12-05T12:00:00Z", "last_signal_at": "2026-12-05T12:00:00Z",
        "launched_at": "2026-12-05T12:00:00Z",
        "watch_level": watch_level, "watch_cause": watch_cause, "line_code": "idle",
        "hook_before_restart": watch_cause == "sidecar_restarted",
    })
    return base.model_copy(update={"blocking_asks": {1: {"ask_id": "a", "from_agent_list": False}}} if blocking else {})


EXPECTED_ANSWERS: dict[str, str] = {
    "starting": "no_input_state", "waiting_on_trust": "needs_you", "waiting_on_setup": "needs_you",
    "waiting_on_approval": "needs_you", "working": "working", "needs_you": "needs_you", "waiting_outside": "no_input_state",
    "limit_reached": "no_input_state", "idle": "idle", "stopping": "no_input_state", "stopped": "stopped",
    "interrupted": "stopped", "failed": "stopped", "done": "tab_gone",
}


@pytest.mark.parametrize("state", get_args(SessionState))
def test_every_agents_state_has_its_own_answer(*, state):
    assert set(tray.STATE_ANSWERS) == set(get_args(SessionState)) == set(EXPECTED_ANSWERS)
    projection = _projection(state=state)
    answer = tray.writer_answer(projection=projection, terminal_running=False, now=NOW)
    assert answer == EXPECTED_ANSWERS[state]
    if projection.group == "needs_you":
        assert answer == "needs_you"
    if projection.group == "stopped":
        assert answer == "stopped"
    # A writer whose hooks don't all reach the sidecar never takes typed
    # input, while a dialog and a wait for Resume answer as they do at full watch.
    degraded = answer if answer in ("needs_you", "stopped") else "no_input_state"
    for level in ("agent_list", "none"):
        projection = _projection(state=state, watch_level=level)
        assert tray.writer_answer(projection=projection, terminal_running=True, now=NOW) == degraded


def test_an_open_ask_holds_a_working_writer_and_a_running_terminal_holds_an_ended_one():
    working = _projection(state="working", blocking=True)
    assert tray.writer_answer(projection=working, terminal_running=True, now=NOW) == "needs_you"
    # An ask the writer waits on holds it at every watch level, even with an idle screen after a restart.
    for state in ("working", "idle", "waiting_outside"):
        for level in ("agent_list", "none"):
            projection = _projection(state=state, watch_level=level, blocking=True).model_copy(
                update={"watch_cause": "sidecar_restarted"},
            )
            answer = tray.writer_answer(projection=projection, terminal_running=True, screen="idle", now=NOW)
            assert answer == "needs_you"
    done = _projection(state="done")
    assert tray.writer_answer(projection=done, terminal_running=True, now=NOW) == "no_input_state"
    assert tray.writer_answer(projection=done, terminal_running=False, now=NOW) == "tab_gone"


@pytest.mark.parametrize(("state", "level", "cause", "blocking", "screen", "expected"), [
    # Must take the screen: Codex fired no Stop after a failed turn, and it waits for input.
    pytest.param("working", "full", None, False, "idle", "idle", id="failed-turn-reads-idle"),
    # Must take the screen: Codex runs a turn the row missed.
    pytest.param("idle", "full", None, False, "working", "working", id="missed-turn-reads-working"),
    # Must take the screen: a tab ``codex resume`` restored runs no hook before the user's first prompt.
    pytest.param("idle", "none", None, False, "idle", "idle", id="restored-reads-idle"),
    pytest.param("idle", "none", None, False, "working", "working", id="restored-reads-working"),
    pytest.param("idle", "none", "sidecar_restarted", False, "working", "working", id="restart-reads-working"),
    pytest.param("working", "none", "sidecar_restarted", False, "idle", "idle", id="restart-reads-idle"),
    # Must stay as before: no screen read.
    pytest.param("working", "full", None, False, None, "working", id="no-read-working"),
    pytest.param("idle", "none", None, False, None, "no_input_state", id="no-read-restored"),
    # Must stay held: hooks that never reach the sidecar can't confirm the send.
    pytest.param("idle", "telemetry", "no_hooks", False, "idle", "no_input_state", id="no-hooks-idle"),
    pytest.param("working", "telemetry", "no_hooks", False, "working", "no_input_state", id="no-hooks-working"),
    *(pytest.param("idle", level, cause, False, "idle", "no_input_state", id=f"{cause}-{level}")
      for cause in ("trust_declined", "managed_hooks_only", "all_hooks_off", "agent_view_disabled")
      for level in ("agent_list", "none")),
    # Must stay held: an open ask, a dialog, a wait for Resume, a start, a limit, and a stop under way.
    pytest.param("working", "full", None, True, "idle", "needs_you", id="open-ask"),
    pytest.param("idle", "none", "sidecar_restarted", True, "working", "needs_you", id="open-ask-after-restart"),
    pytest.param("waiting_on_trust", "none", None, False, "idle", "needs_you", id="trust-prompt"),
    pytest.param("stopped", "full", None, False, "idle", "stopped", id="stopped"),
    pytest.param("failed", "full", None, False, "idle", "stopped", id="failed"),
    pytest.param("starting", "none", None, False, "idle", "no_input_state", id="starting"),
    pytest.param("limit_reached", "full", None, False, "idle", "no_input_state", id="limit"),
    pytest.param("stopping", "full", None, False, "idle", "no_input_state", id="stopping"),
])
def test_a_codex_tabs_screen_decides_its_turn_while_a_prompt_hook_can_confirm_the_send(
    *, state, level, cause, blocking, screen, expected,
):
    projection = _projection(state=state, watch_level=level, blocking=blocking, harness="codex_tab", watch_cause=cause)
    assert tray.writer_answer(projection=projection, terminal_running=True, screen=screen, now=NOW) == expected


def test_only_a_codex_tabs_screen_decides_and_only_an_idle_or_working_row_whose_hooks_can_confirm():
    """Both ways over every row. A Claude Code row answers as every row answered before a Codex tab's screen
    decided its turn, since ``writer_answer`` read no harness then. A Codex tab answers as that row, except a row
    that reads idle or working, waits on no ask, and has full watch or a restore's or a sidecar restart's cause:
    that one answers its screen."""
    taken = 0
    for state, level, cause, blocking, screen, terminal in product(
        get_args(SessionState), get_args(WatchLevel), (None, *get_args(WatchCause)), (False, True),
        (None, "idle", "working"), (True, False),
    ):
        before, codex = (
            tray.writer_answer(
                projection=_projection(state=state, watch_level=level, blocking=blocking, harness=harness,
                                       watch_cause=cause),
                terminal_running=terminal, screen=screen, now=NOW,
            )
            for harness in ("claude_code", "codex_tab")
        )
        takes_screen = (
            screen is not None and not blocking and tray.STATE_ANSWERS[state] in ("idle", "working")
            and (level == "full" or cause in (None, "sidecar_restarted"))
        )
        assert codex == (screen if takes_screen else before), (state, level, cause, blocking, screen, terminal)
        taken += codex != before
    # The read changes cells both ways: a stuck working row reads idle, and an idle or held row reads working.
    assert taken > 0


@pytest.mark.parametrize("box", ["clear", "text"])
@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
@pytest.mark.parametrize(("state", "level", "cause", "blocking", "idle_under_ask", "screen", "expected"), [
    # Must type: a needs_you row whose turn ended under the ask, and one whose turn still runs.
    pytest.param("needs_you", "full", None, True, True, None, "idle", id="needs-you-idle-under-ask"),
    pytest.param("needs_you", "full", None, True, False, None, "working", id="needs-you-turn-open"),
    pytest.param("needs_you", "full", None, True, True, "working", "working", id="needs-you-screen-working"),
    # Must type: an open ask on a row that reads idle or working.
    pytest.param("idle", "full", None, True, False, None, "idle", id="open-ask-idle"),
    pytest.param("working", "full", None, True, False, None, "working", id="open-ask-working"),
    # Must type: a start and a wait outside.
    pytest.param("starting", "full", None, False, False, None, "idle", id="starting"),
    pytest.param("waiting_outside", "full", None, False, False, None, "idle", id="waiting-outside"),
    # Must type: an idle turn at a watch level below full, for a cause other than a restart.
    pytest.param("idle", "telemetry", "no_hooks", False, False, None, "idle", id="no-hooks"),
    pytest.param("working", "agent_list", "all_hooks_off", False, False, "idle", "idle", id="all-hooks-off"),
    pytest.param("idle", "none", "trust_declined", False, False, "idle", "idle", id="trust-declined"),
    # Must take the screen's turn over the row's.
    pytest.param("idle", "full", None, False, False, "working", "working", id="screen-working-over-idle"),
    pytest.param("working", "full", None, False, False, "idle", "idle", id="screen-idle-over-working"),
])
def test_an_uncovered_input_box_takes_the_send_whatever_the_ask_state_or_watch_level(
    *, harness, box, state, level, cause, blocking, idle_under_ask, screen, expected,
):
    """A box that holds text takes it too: desktop main's own check of the box then holds the item, or types after
    the text for the user's Send anyway."""
    projection = _projection(
        state=state, watch_level=level, blocking=blocking, harness=harness, watch_cause=cause,
    ).model_copy(update={"idle_under_ask": idle_under_ask})
    answer = tray.writer_answer(projection=projection, terminal_running=True, screen=screen, box=box, now=NOW)
    assert answer == expected


@pytest.mark.parametrize("box", ["clear", "text"])
@pytest.mark.parametrize(("harness", "state", "level", "cause", "idle_under_ask", "screen", "expected"), [
    # Must hold: a running turn of a Claude Code tab with no hook to hold Cowork's Enter off a permission dialog.
    pytest.param("claude_code", "working", "agent_list", "no_hooks", False, None, "no_input_state", id="row"),
    pytest.param("claude_code", "idle", "agent_list", "no_hooks", False, "working", "no_input_state", id="screen"),
    pytest.param("claude_code", "waiting_outside", "none", "trust_declined", False, "working", "no_input_state",
                 id="background-task"),
    pytest.param("claude_code", "needs_you", "agent_list", "all_hooks_off", False, None, "no_input_state", id="ask"),
    # Must type: the same tab once its turn is idle.
    pytest.param("claude_code", "idle", "agent_list", "no_hooks", False, None, "idle", id="idle-row"),
    pytest.param("claude_code", "working", "agent_list", "no_hooks", False, "idle", "idle", id="idle-screen"),
    pytest.param("claude_code", "needs_you", "agent_list", "all_hooks_off", True, None, "idle", id="idle-under-ask"),
    # Must type: a running turn whose hooks reach the sidecar, or will once the tab's next hook comes.
    pytest.param("claude_code", "working", "full", None, False, None, "working", id="full-watch"),
    pytest.param("claude_code", "working", "agent_list", "sidecar_restarted", False, None, "working", id="restarted"),
    # Must type: a running turn of a Codex tab at any watch level.
    pytest.param("codex_tab", "working", "telemetry", "no_hooks", False, None, "working", id="codex-telemetry"),
    pytest.param("codex_tab", "idle", "none", "trust_declined", False, "working", "working", id="codex-screen"),
])
def test_a_claude_code_tab_whose_hooks_cant_confirm_a_prompt_takes_no_send_while_its_turn_runs(
    *, box, harness, state, level, cause, idle_under_ask, screen, expected,
):
    """The user's Send now still types there, as at every ``no_input_state``."""
    projection = _projection(
        state=state, watch_level=level, harness=harness, watch_cause=cause,
    ).model_copy(update={"idle_under_ask": idle_under_ask})
    answer = tray.writer_answer(projection=projection, terminal_running=True, screen=screen, box=box, now=NOW)
    assert answer == expected
    assert tray.queue_outcome(answer=answer, send_now=True).delivered == "to_type"


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
@pytest.mark.parametrize(("state", "terminal", "expected"), [
    ("stopped", True, "stopped"), ("interrupted", True, "stopped"), ("failed", True, "stopped"),
    ("stopping", True, "no_input_state"), ("limit_reached", True, "no_input_state"),
    ("waiting_on_trust", True, "needs_you"), ("waiting_on_approval", True, "needs_you"),
    ("waiting_on_setup", True, "needs_you"), ("done", False, "tab_gone"), ("done", True, "no_input_state"),
])
@pytest.mark.parametrize("screen", [None, "idle", "working"])
@pytest.mark.parametrize("box", ["clear", "text"])
def test_an_uncovered_input_box_never_types_into_a_stopped_limited_waiting_or_ended_writer(
    *, harness, state, terminal, expected, screen, box,
):
    assert state in tray.BOX_HELD_STATES
    projection = _projection(state=state, harness=harness)
    answer = tray.writer_answer(projection=projection, terminal_running=terminal, screen=screen, box=box, now=NOW)
    assert answer == expected


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
@pytest.mark.parametrize(("until", "box", "screen", "expected"), [
    # Must type: the reset time has passed, and nothing covers the box.
    (NOW - timedelta(minutes=1), "clear", None, "idle"), (NOW - timedelta(minutes=1), "text", None, "idle"),
    (NOW - timedelta(minutes=1), "clear", "working", "working"), (NOW, "clear", "idle", "idle"),
    # Must stay held: the box doesn't show, or something covers it.
    (NOW - timedelta(minutes=1), None, "idle", "no_input_state"),
    # Must stay held: the reset is still ahead, or Claude Code named no reset time.
    (NOW + timedelta(minutes=1), "clear", "idle", "no_input_state"),
    (NOW + timedelta(minutes=1), "text", "idle", "no_input_state"),
    (NOW + timedelta(minutes=1), None, "idle", "no_input_state"),
    (None, "clear", "idle", "no_input_state"), (None, "text", "idle", "no_input_state"),
    (None, None, "idle", "no_input_state"),
])
def test_a_usage_limit_lets_an_uncovered_box_take_the_send_once_its_reset_time_has_passed(
    *, harness, until, box, screen, expected,
):
    projection = _projection(state="limit_reached", harness=harness).model_copy(
        update={"line_args": LineArguments(until=until)},
    )
    assert tray.writer_answer(projection=projection, terminal_running=True, screen=screen, box=box, now=NOW) == expected


_STOP = StopAttempt(id="stop-1", phase="pending_limit", requested_at=NOW, turn_index=1, deferred=False)


@pytest.mark.parametrize("box", ["clear", "text"])
@pytest.mark.parametrize(("state", "stop", "held"), [
    ("limit_reached", {"stop_pending": "now", "stop_attempt": _STOP}, "no_input_state"),
    ("limit_reached", {"stop_pending": "wrap_up", "stop_attempt": _STOP}, "no_input_state"),
    # The limit came after a Stop that was already under way.
    ("limit_reached", {"stop_attempt": _STOP.model_copy(update={"phase": "authorized"})}, "no_input_state"),
    ("needs_you", {"stop_pending": "now", "stop_attempt": _STOP.model_copy(update={"phase": "pending_ask"})}, "needs_you"),
])
def test_a_stop_that_waits_on_the_row_holds_the_send_over_an_uncovered_box(*, state, stop, held, box):
    """The user asked to stop the agent once its ask or its usage limit clears, so no message starts it on more."""
    row = _projection(state=state, harness="codex_tab").model_copy(
        update={"line_args": LineArguments(until=NOW - timedelta(minutes=1)), "idle_under_ask": True},
    )
    answers = [tray.writer_answer(projection=projection, terminal_running=True, screen="idle", box=box, now=NOW)
               for projection in (row, row.model_copy(update=stop))]
    assert answers == ["idle", held]


@pytest.mark.parametrize("box", [None, "clear", "text"])
@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
@pytest.mark.parametrize(("state", "held"), [("working", "no_input_state"), ("idle", "idle")])
def test_a_stop_that_waits_on_the_allowed_tool_holds_the_send_and_one_left_on_an_idle_row_does_not(
    *, state, held, harness, box,
):
    """Claude Code submits its queue at Cowork's Esc, which waits for the tool. Only the next turn ends a Stop that an
    idle row kept, so a hold there would never end."""
    row = _projection(state=state, harness=harness)
    stopping = row.model_copy(update={
        "stop_pending": "now",
        "stop_attempt": _STOP.model_copy(update={"phase": "pending_tool" if state == "working" else "pending_ask"}),
    })
    answers = [tray.writer_answer(projection=projection, terminal_running=True, screen=state, box=box, now=NOW)
               for projection in (row, stopping)]
    assert answers == [state, held]


@pytest.mark.parametrize("box", [None, "clear"])
def test_a_stop_left_on_a_codex_turn_that_failed_holds_nothing(*, box):
    """Codex runs no hook at that turn's end, so the row stays working while its screen reads idle."""
    row = _projection(state="working", harness="codex_tab").model_copy(update={"stop_pending": "now", "stop_attempt": _STOP})
    assert tray.writer_answer(projection=row, terminal_running=True, screen="idle", box=box, now=NOW) == "idle"


@pytest.mark.parametrize("watch_cause", ["no_hooks", "all_hooks_off", "sidecar_restarted"])
@pytest.mark.parametrize("screen", ["idle", None])
def test_a_stop_left_on_an_idle_row_below_full_watch_types_over_a_clear_box(*, screen, watch_cause):
    row = _projection(state="idle", watch_level="agent_list", watch_cause=watch_cause)
    stopping = row.model_copy(update={"stop_pending": "now", "stop_attempt": _STOP})
    answers = [tray.writer_answer(projection=projection, terminal_running=True, screen=screen, box="clear", now=NOW)
               for projection in (row, stopping)]
    assert answers == ["idle", "idle"]


@pytest.mark.parametrize(("hook_seen", "answer"), [(True, "working"), (False, "no_input_state")])
def test_a_sidecar_restart_says_a_tabs_hooks_run_only_when_one_came_before_it(
    *, factory_home, library_api, handoff_held, hook_seen, answer,
):
    db_uri = factory_home.db_uri
    run_factory_migrations(db_uri=db_uri)
    seq = launch(db_uri=db_uri)
    spawn(db_uri=db_uri, expected_seq=seq)
    if hook_seen:
        hook(capability=hook_capability(db_uri=db_uri, seq=seq), kind="SessionStart", source="startup")
    # The second restart comes before any hook of the first one's sidecar.
    for _ in range(2):
        record_sidecar_restart(db_uri=db_uri, now=datetime.now(UTC))
        with read_transaction(db_uri=db_uri) as session:
            row = SessionProjection.model_validate(session.get(FactorySessionRow, WRITER).projection)
        assert row.watch_cause == "sidecar_restarted"
        assert tray.writer_answer(projection=row, terminal_running=True, screen="working", box="clear", now=NOW) == answer


def test_an_uncovered_box_types_every_row_outside_the_held_states_and_changes_nothing_inside_them():
    """Both ways over every row: a clear box, and one that holds text, answers a row in ``BOX_HELD_STATES`` as no
    box does, and every other row ``idle`` or ``working``, the screen's turn when it reads one. A Claude Code row
    whose hooks aren't known to reach the sidecar answers ``no_input_state`` in place of ``working``."""
    typed = 0
    for state, level, cause, blocking, idle_under_ask, screen, terminal, harness in product(
        get_args(SessionState), get_args(WatchLevel), (None, *get_args(WatchCause)), (False, True), (False, True),
        (None, "idle", "working"), (True, False), ("claude_code", "codex_tab"),
    ):
        projection = _projection(
            state=state, watch_level=level, blocking=blocking, harness=harness, watch_cause=cause,
        ).model_copy(update={"idle_under_ask": idle_under_ask})
        before, clear, text = (
            tray.writer_answer(projection=projection, terminal_running=terminal, screen=screen, box=box, now=NOW)
            for box in (None, "clear", "text")
        )
        cell = (state, level, cause, blocking, idle_under_ask, screen, terminal, harness)
        assert text == clear, cell
        if state in tray.BOX_HELD_STATES:
            assert clear == before, cell
        else:
            running = "working" if projection.hooks_reach_sidecar or harness == "codex_tab" else "no_input_state"
            assert clear in {None: ("idle", running), "idle": ("idle",), "working": (running,)}[screen], cell
        typed += clear != before
    assert typed > 0


_CODEX_CONVERSATION = "01a23649-2cef-75f0-9efd-87639cef119f"


def _codex_capability(*, db_uri: str, seq: int):
    from cowork.capability_tokens import CapabilityRecord, SessionScope

    scope = SessionScope(db_uri=db_uri, user_id=OWNER, project_id="alpha", work_item_id="wi_12",
                         harness="codex_tab", flow_agent="build", launch_mode=None, launch_seq=seq)
    return CapabilityRecord(purpose="hooks", session_id=WRITER, scope=scope)


def _codex_hook(*, capability, **fields) -> bool:
    """Store one Codex hook of the writer's conversation as the hook socket does; whether it stored a new one."""
    from cowork.factory.codex_hook_adapter import store_hook
    from cowork.factory.codex_hook_inputs import CODEX_HOOK_INPUT
    from cowork.factory.hooks import ReceivedHook

    payload = CODEX_HOOK_INPUT.validate_python({"session_id": _CODEX_CONVERSATION, **fields})
    return store_hook(hook=ReceivedHook(capability=capability, payload=payload, received_at=datetime.now(UTC)))


def _writer_row(*, factory_home) -> SessionProjection:
    with read_transaction(db_uri=factory_home.db_uri) as session:
        return SessionProjection.model_validate(session.get(FactorySessionRow, WRITER).projection)


def test_a_codex_tab_left_working_by_a_failed_turn_takes_a_send_its_screen_reads_idle(
    factory_home, library_api, page,
):
    """Codex fires no Stop after a failed turn, so the row stays working while Codex waits for input. The send's
    screen read decides the turn, and a read of another session's tab doesn't. The idle read ends no turn: a Codex
    tab has no drained turn or orphan for ``tray_phantoms`` to end."""
    uri = factory_home.db_uri
    capability = _codex_capability(db_uri=uri, seq=ready_writer(db_uri=uri, harness="codex_tab"))
    request = {"turn_id": "codex-turn", "request_id": "request", "attempt_number": 1, "thread_id": _CODEX_CONVERSATION,
               "kind": "sampling"}
    assert _codex_hook(capability=capability, hook_event_name="UserPromptSubmit", turn_id="codex-turn", prompt="Fix it")
    assert _codex_hook(capability=capability, hook_event_name="PreModelRequest", **request)
    assert _codex_hook(capability=capability, hook_event_name="PostModelRequest", **request, status="failed",
                       error="stream disconnected before completion")
    row = _writer_row(factory_home=factory_home)
    assert (row.state, row.line_code, row.watch_level) == ("working", "model_request_failed", "full")
    answers = []
    for screen_turn, screen_session in (("idle", "someone-else"), ("idle", WRITER), ("working", WRITER)):
        note = add_note(client=library_api, page_id=page)
        answer = send(client=library_api, page_id=page, notes=[note], screen_turn=screen_turn,
                      screen_session=screen_session).json()
        answers.append((answer["delivered"], answer["writer_state"]))
    assert answers == [("to_type", "working"), ("to_type", "idle"), ("to_type", "working")]
    with read_transaction(db_uri=uri) as session:
        ends = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.session_id == WRITER, FactoryEventRow.kind == "turn.ended",
        )).all()
    assert ends == []


@pytest.mark.parametrize(("screen_turn", "delivered", "writer_state"), [
    ("idle", "to_type", "idle"), ("working", "to_type", "working"), (None, "queued", None),
])
def test_a_restored_codex_tab_releases_a_queued_send_by_its_screen(
    factory_home, library_api, page, screen_turn, delivered, writer_state,
):
    """A tab ``codex resume`` restored reads idle at watch level ``none``, with no hook until the user's first
    prompt, so a send to it waits queued. Desktop main's release check reads the tab's screen, which decides."""
    ready_writer(db_uri=factory_home.db_uri, harness="codex_tab")
    set_state(db_uri=factory_home.db_uri, state="idle", watch_level="none")
    held = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    assert (held["delivered"], held["reason"]) == ("queued", "no_input_state")
    answer = release(client=library_api, send_id=held["send_id"], screen_turn=screen_turn).json()
    assert (answer["delivered"], answer["writer_state"]) == (delivered, writer_state)


def _recorded_codex_writer(*, db_uri: str) -> int:
    """Launch a Codex tab writer with its start's picks, so it has a session record, with its tab and an idle row
    at full watch; the launch's seq."""
    from cowork.factory.event_stream import append_event
    from cowork.factory.events import HarnessPick, SessionLaunching, SessionLaunchingData
    from cowork.factory.records import launch_pick

    seq = append_event(db_uri=db_uri, event=SessionLaunching(
        user_id=OWNER, project_id="alpha", work_item_id="wi_12", session_id=WRITER, harness="codex_tab",
        source="launcher", data=SessionLaunchingData(
            name=WRITER_NAME, mode="manual", flow_agent="build", started_by="user",
            launch=launch_pick(launched=HarnessPick(harness="codex_tab", mode="manual")),
        ),
    )).row.seq
    spawn(db_uri=db_uri, expected_seq=seq)
    set_state(db_uri=db_uri, state="idle")
    return seq


def test_a_message_typed_into_a_running_codex_turn_is_read_in_that_turn(factory_home, library_api, page):
    """Codex runs a message entered while a turn runs in that turn, and fires UserPromptSubmit for it under the
    running turn's id. The relay marks each invocation, so that prompt stores as a hook of its own while a retry
    of it doesn't, and it reads the send it holds. It keeps the running turn's index: the row's turn, the turn's
    clock and the conversation's turn count stay as the first prompt left them, and the turn's Stop answers the
    send."""
    from cowork.factory.models import FactoryClaudeHookState, MeasurementClock
    from cowork.factory.records import read_conversations
    from cowork.factory.tray_message import prompt_digest
    from cowork.factory.tray_turns import LaunchTurns, typing_reads

    uri = factory_home.db_uri
    seq = _recorded_codex_writer(db_uri=uri)
    capability = _codex_capability(db_uri=uri, seq=seq)
    start = datetime.now(UTC)
    assert _codex_hook(capability=capability, hook_event_name="UserPromptSubmit", turn_id="codex-turn",
                       prompt="Fix the drift.", started_at=start.isoformat())
    running = _writer_row(factory_home=factory_home)
    assert (running.state, running.turn_index) == ("working", 1)
    sent = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)],
                screen_turn="working").json()
    assert (sent["delivered"], sent["writer_state"]) == ("to_type", "working")
    library_api.post(_delivery(send_id=sent["send_id"]), headers=MAIN, json=written()).raise_for_status()
    assert _stored(factory_home=factory_home, send_id=sent["send_id"]).state == "next_step"
    message = "".join(part["text"] for part in sent["parts"])
    steer = {"hook_event_name": "UserPromptSubmit", "turn_id": "codex-turn", "prompt": message,
             "started_at": (start + timedelta(seconds=5)).isoformat()}
    assert _codex_hook(capability=capability, **steer)
    # A retry of the same invocation carries the same mark.
    assert not _codex_hook(capability=capability, **steer)

    read = _stored(factory_home=factory_home, send_id=sent["send_id"])
    assert (read.state, read.reading_turn_index, read.reading_prompt_id) == ("read", 1, "codex-turn")
    steered = _writer_row(factory_home=factory_home)
    assert (steered.state, steered.turn_index, steered.state_since) == ("working", 1, running.state_since)
    with read_transaction(db_uri=uri) as session:
        starts = session.exec(select(FactoryEventRow.data).where(
            FactoryEventRow.session_id == WRITER, FactoryEventRow.kind == "turn.started",
        ).order_by(FactoryEventRow.seq)).all()
        launch_row = session.get(FactoryEventRow, seq)
        turns = LaunchTurns(session=session, launch=launch_row)
        placed = (turns.is_open(turn_index=1), turns.place(turn_index=1).queued, turns.is_open(turn_index=2))
        reads = typing_reads(session=session, launch=launch_row)
        clocks = session.exec(select(MeasurementClock.turn_index).where(MeasurementClock.session_id == WRITER)).all()
        hook_turn = session.get(FactoryClaudeHookState, WRITER).turn_index
    assert [data["turn_index"] for data in starts] == [1, 1]
    assert placed == (True, False, False)
    # Desktop main confirms the typed send by its digest among the tab's latest prompts.
    assert [(prompt.digest, prompt.queued) for prompt in reads.recent_prompts] == [
        (prompt_digest(text=message), False), (prompt_digest(text="Fix the drift."), False),
    ]
    assert (clocks, hook_turn) == ([1], 1)
    assert [conversation.turns for conversation in read_conversations(db_uri=uri, session_id=WRITER)] == [1]

    assert _codex_hook(capability=capability, hook_event_name="Stop", turn_id="codex-turn",
                       last_assistant_message="The poll runs hourly now.",
                       started_at=(start + timedelta(seconds=9)).isoformat())
    answered = _stored(factory_home=factory_home, send_id=sent["send_id"])
    assert (answered.state, answered.reply) == ("answered", "The poll runs hourly now.")
    ended = _writer_row(factory_home=factory_home)
    assert (ended.state, ended.turn_index) == ("idle", 1)
    # The next prompt opens the next turn.
    assert _codex_hook(capability=capability, hook_event_name="UserPromptSubmit", turn_id="codex-next",
                       prompt="Add a test.", started_at=(start + timedelta(seconds=12)).isoformat())
    assert _writer_row(factory_home=factory_home).turn_index == 2
    assert [conversation.turns for conversation in read_conversations(db_uri=uri, session_id=WRITER)] == [2]


def test_a_message_typed_into_a_running_codex_turn_reads_at_its_own_prompt(factory_home, library_api, page):
    """A Codex turn that took a message while it ran holds two prompts under one index and one id. The send's
    reading prompt, which places its take-back and its put-back turn end, is the prompt that names the send, not the
    turn's first prompt."""
    from cowork.factory.tray_joins import reading_prompt

    uri = factory_home.db_uri
    seq = _recorded_codex_writer(db_uri=uri)
    capability = _codex_capability(db_uri=uri, seq=seq)
    start = datetime.now(UTC)
    assert _codex_hook(capability=capability, hook_event_name="UserPromptSubmit", turn_id="codex-turn",
                       prompt="Fix the drift.", started_at=start.isoformat())
    sent = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)],
                screen_turn="working").json()
    library_api.post(_delivery(send_id=sent["send_id"]), headers=MAIN, json=written()).raise_for_status()
    message = "".join(part["text"] for part in sent["parts"])
    assert _codex_hook(capability=capability, hook_event_name="UserPromptSubmit", turn_id="codex-turn",
                       prompt=message, started_at=(start + timedelta(seconds=5)).isoformat())

    with read_transaction(db_uri=uri) as session:
        starts = session.exec(select(FactoryEventRow.seq).where(
            FactoryEventRow.session_id == WRITER, FactoryEventRow.kind == "turn.started",
        ).order_by(FactoryEventRow.seq)).all()
        stored = session.get(LibraryTraySendRow, sent["send_id"])
        reading = reading_prompt(session=session, send=stored)
    assert (stored.state, stored.reading_turn_index) == ("read", 1)
    assert len(starts) == 2
    assert reading is not None and reading.place.seq == starts[1]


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
    from cowork.factory.tray_reopen import ReopenRefusal

    raised = set()
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "TrayError"):
            continue
        code, = [keyword.value for keyword in node.keywords if keyword.arg == "code"]
        if isinstance(code, ast.Constant):
            raised.add(code.value)
        else:
            # Reopen passes through the typed refusal at the page check, take-back and claim.
            assert ast.unparse(code) in ("refusal", "refused.code")
            raised.update(get_args(ReopenRefusal))
    assert {tray_routes.REFUSAL_STATUS[code] for code in get_args(ReopenRefusal)} == {409}
    assert raised and raised <= allowed, raised - allowed


@pytest.mark.parametrize("refusal", ["no-assertion", "wrong-assertion", "tenant-scope"])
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
        elif refusal == "wrong-assertion":
            headers[FACTORY_SIGNED_IN_HEADER] = "0"
    writes = [
        ("POST", FACTORY_TRAY_NOTES_PATH, note_body(page_id=page), window),
        ("DELETE", _note_path(note_id=removable["note_id"]), None, window),
        ("POST", FACTORY_TRAY_SEND_PATH,
         {"page_id": page, "to": "writer", "notes": [{"note_id": unsent["note_id"], "resolved_version": 1, "line": 3}]},
         main),
        ("POST", FACTORY_TRAY_PREVIEW_PATH, _send_body(page=page, note=unsent), window),
        ("POST", FACTORY_TRAY_COORDINATOR_PATH.replace("{send_id}", typed["send_id"]),
         {"attempt_id": "ra_" + "1" * 32}, main),
        ("POST", _delivery(send_id=sending["send_id"]), written(), main),
        ("POST", _delivery(send_id=sending["send_id"]), _taken_back(), main),
        ("POST", _resolve(send_id=typed["send_id"]), None, window),
        ("POST", _back_to_tray(send_id=typed["send_id"]), None, window),
    ]
    events = tray_events(db_uri=factory_home.db_uri)
    # The sidecar holds an owner, so only a tenant scope reads as signed out.
    detail = "signed_in_account_required" if refusal == "tenant-scope" else "factory_assertion_required"
    for method, path, body, headers in writes:
        response = library_api.request(method, path, json=body, headers=headers)
        assert (response.status_code, response.json()) == (401, {"detail": detail}), path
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


def test_a_repeated_written_report_moves_the_submit_check_of_a_typed_send_a_hookless_dialog_still_shows(
    *, factory_home, library_api, page, writer,
):
    """Desktop main repeats ``written`` while a dialog that fires no hook
    holds Cowork's message after its Enter; each repeat moves the send's
    submit check to TRAY_SUBMIT_CHECK_SECONDS after it, with no change
    event, and the send reads Needs attention only once the repeats stop. A
    repeat after that says the dialog still holds the message, so the send
    is typed again."""
    check = timedelta(seconds=TRAY_SUBMIT_CHECK_SECONDS)
    note = add_note(client=library_api, page_id=page)
    send_id = send(client=library_api, page_id=page, notes=[note]).json()["send_id"]
    entered = datetime.now(UTC) - timedelta(seconds=25)
    report = written(entered_at=entered)
    first = library_api.post(_delivery(send_id=send_id), json=report, headers=MAIN)
    assert (first.status_code, first.json()["state"]) == (200, "typed")
    assert _stored(factory_home=factory_home, send_id=send_id).check_due_at == entered + check
    events = tray_events(db_uri=factory_home.db_uri)
    before = datetime.now(UTC)
    repeated = library_api.post(_delivery(send_id=send_id), json=report, headers=MAIN)
    after = datetime.now(UTC)
    assert (repeated.status_code, repeated.json()) == (200, first.json())
    due = _stored(factory_home=factory_home, send_id=send_id).check_due_at
    assert before + check <= due <= after + check
    assert settle_due_sends(db_uri=factory_home.db_uri, now=entered + check + timedelta(seconds=1)) == 0
    assert tray_events(db_uri=factory_home.db_uri) == events
    assert tray_notes(client=library_api, page_id=page) == []

    # The dialog is gone and no prompt read the send: the repeats stop.
    assert settle_due_sends(db_uri=factory_home.db_uri, now=due) == 1
    stored = _stored(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reason, stored.check_due_at) == ("needs_attention", "typed_not_sent", None)
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (send_id, "needs_attention", "typed_not_sent", "sidecar")
    assert tray_notes(client=library_api, page_id=page) == []
    # A late repeat: the dialog still holds the message.
    late = library_api.post(_delivery(send_id=send_id), json=report, headers=MAIN)
    assert (late.status_code, late.json()["state"], late.json()["reason"]) == (200, "typed", None)
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (send_id, "typed", None, "window")
    assert _stored(factory_home=factory_home, send_id=send_id).check_due_at > due


def test_the_notes_list_names_the_writer_and_the_pages_latest_return(*, factory_home, library_api, page):
    def listed() -> dict:
        response = library_api.get(FACTORY_TRAY_NOTES_PATH, params={"page_id": page})
        assert response.status_code == 200, response.text
        return response.json()

    assert (listed()["writer"], listed()["returned"]) == (None, None)
    ready_writer(db_uri=factory_home.db_uri, state="needs_you")
    assert listed()["writer"] == {"session_id": WRITER, "agent_name": WRITER_NAME, "harness": "claude_code",
                                  "state": "needs_you", "closed_item_reopen": False}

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
        "returned_at": stored.updated_at.isoformat().replace("+00:00", "Z"), "note_count": 1,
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
    assert writer == {"session_id": WRITER, "agent_name": WRITER_NAME, "harness": harness, "state": "starting",
                      "closed_item_reopen": False}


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
        monkeypatch.setattr(library, "_page_snapshot", _denied)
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


@pytest.mark.parametrize(("state", "watch_level", "blocking", "reason"), [
    ("needs_you", "full", False, "needs_you"),
    ("waiting_on_approval", "full", False, "needs_you"),
    ("waiting_on_setup", "agent_list", False, "needs_you"),
    ("working", "full", True, "needs_you"),
    ("stopped", "full", False, "stopped"),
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
