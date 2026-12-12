"""The Sent tab's rows for returned sends: which returns of a message Cowork entered it lists, and how
long each row stays. A row stays while one of its notes is in the tray and no newer send that typed its
message carries that note, and it counts the notes its send carried when it was made."""

from datetime import UTC, datetime, timedelta

import pytest

from cowork.factory.contract import (
    FACTORY_TRAY_DELIVERY_PATH,
    FACTORY_TRAY_NOTE_PATH,
    FACTORY_TRAY_RESOLVE_PATH,
    FACTORY_TRAY_TAKE_BACK_PATH,
)
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import LibraryTraySendRow
from cowork.factory.write_path import dispose_engines_for, write_transaction
from tests.factory.tray_setup import (
    FIRST,
    MAIN,
    WINDOW,
    add_note,
    ready_writer,
    send,
    sends,
    set_state,
    tray_notes,
    write,
    written,
)


@pytest.fixture
def page(*, factory_home, library_api, handoff_held):
    """The writer's page at version 1."""
    run_factory_migrations(db_uri=factory_home.db_uri)
    return write(db_uri=factory_home.db_uri).page_id


@pytest.fixture
def writer(*, factory_home, page):
    """The page's writer, launched, with its tab open and its row idle."""
    return ready_writer(db_uri=factory_home.db_uri)


def _report(*, library_api, send_id: str, body: dict) -> dict:
    response = library_api.post(FACTORY_TRAY_DELIVERY_PATH.replace("{send_id}", send_id), json=body, headers=MAIN)
    assert response.status_code == 200, response.text
    return response.json()


def _typed(*, library_api, page_id: str, notes: list[dict]) -> str:
    """A send of ``notes`` that desktop main typed and entered; its id."""
    answer = send(client=library_api, page_id=page_id, notes=notes).json()
    assert answer["delivered"] == "to_type", answer
    assert _report(library_api=library_api, send_id=answer["send_id"], body=written())["state"] == "typed"
    return answer["send_id"]


def _drawn(*, evidence: str, at: datetime) -> dict:
    """Desktop main's report that its mirror drew Cowork's message back in the input box (``restored``)
    or drew the stop row the user's hook made for it (``stopped``) at ``at``."""
    return {"result": "taken_back", "at": at.isoformat(), "evidence": evidence}


def _back(*, library_api, send_id: str) -> dict:
    response = library_api.post(FACTORY_TRAY_TAKE_BACK_PATH.replace("{send_id}", send_id), headers=WINDOW)
    assert response.status_code == 200, response.text
    return response.json()


def _remove(*, library_api, note: dict) -> None:
    response = library_api.delete(FACTORY_TRAY_NOTE_PATH.replace("{note_id}", note["note_id"]), headers=WINDOW)
    assert response.status_code == 204, response.text


def _sent_tab(*, library_api, page_id: str) -> list[tuple[str, str, str | None, int]]:
    """Each row the Sent tab lists, newest first: its send, state, reason and note count."""
    return [
        (row["send_id"], row["state"], row["reason"], row["note_count"])
        for row in sends(client=library_api, page_id=page_id, open=False)
    ]


def test_the_page_lists_original_anchors_in_send_order_with_their_send_time_locations(
    *, factory_home, library_api, page, writer,
):
    first = add_note(client=library_api, page_id=page, note="Why does it drift?")
    second = add_note(client=library_api, page_id=page, note="How far?")
    write(db_uri=factory_home.db_uri, markdown="An introduction.\n\n" + FIRST, base_version=1)
    answer = send(client=library_api, page_id=page, notes=[second, first], version=2, line=5).json()
    send_id = answer["send_id"]
    _report(library_api=library_api, send_id=send_id, body=written())
    expected = [
        {"note_id": note["note_id"], "anchor": note["anchor"], "resolved_version": 2, "line": 5}
        for note in (second, first)
    ]
    listed, = sends(client=library_api, page_id=page, open=False)
    assert (listed["send_id"], listed["passages"]) == (send_id, expected)
    watched, = sends(client=library_api, page_id=page)
    assert "passages" not in watched

    resolved = library_api.post(FACTORY_TRAY_RESOLVE_PATH.replace("{send_id}", send_id), headers=WINDOW)
    assert resolved.status_code == 200, resolved.text
    dispose_engines_for(db_uri=factory_home.db_uri)
    reopened, = sends(client=library_api, page_id=page, open=False)
    assert (reopened["send_id"], reopened["state"], reopened["passages"]) == (send_id, "resolved", expected)


def test_two_open_sends_that_return_for_different_reasons_each_keep_their_row(*, library_api, page, writer):
    """Send A carries notes 1 and 2, and send B carries note 3, and both are typed and open at once.
    The user's hook stops A, and then B's message comes back into the writer's input. Each send keeps its
    own row with its own reason, so A's row still says the writer may already hold notes 1 and 2."""
    one = add_note(client=library_api, page_id=page)
    two = add_note(client=library_api, page_id=page, quote="The cause is the NTP poll.")
    first = _typed(library_api=library_api, page_id=page, notes=[one, two])
    three = add_note(client=library_api, page_id=page, note="A third thought.")
    second = _typed(library_api=library_api, page_id=page, notes=[three])
    at = datetime.now(UTC) + timedelta(seconds=1)

    stopped = _report(library_api=library_api, send_id=first, body=_drawn(evidence="stopped", at=at))
    assert (stopped["state"], stopped["reason"]) == ("returned", "stopped_by_hook")
    restored = _report(
        library_api=library_api, send_id=second, body=_drawn(evidence="restored", at=at + timedelta(seconds=1)),
    )
    assert (restored["state"], restored["reason"]) == ("returned", "taken_back")

    assert sorted(tray_notes(client=library_api, page_id=page)) == sorted(
        note["note_id"] for note in (one, two, three)
    )
    assert _sent_tab(library_api=library_api, page_id=page) == [
        (second, "returned", "taken_back", 1),
        (first, "returned", "stopped_by_hook", 2),
    ]
    # Desktop main's watch still holds only the send whose message the user can submit again.
    assert [row["send_id"] for row in sends(client=library_api, page_id=page)] == [second]


@pytest.mark.parametrize("newer", ["typed", "taken_back"])
def test_a_newer_send_that_carries_a_returned_send_s_notes_drops_its_row(*, library_api, page, writer, newer):
    """Back to tray returns send A's notes. Once a newer send types its message with those notes, A's
    row leaves the Sent tab, whether the newer send is still open or came back itself: the newer send's
    row now speaks for those notes."""
    note = add_note(client=library_api, page_id=page)
    older = _typed(library_api=library_api, page_id=page, notes=[note])
    _back(library_api=library_api, send_id=older)
    assert _sent_tab(library_api=library_api, page_id=page) == [(older, "returned", "taken_back_by_user", 1)]

    newest = _typed(library_api=library_api, page_id=page, notes=[note])
    if newer == "taken_back":
        at = datetime.now(UTC) + timedelta(seconds=1)
        _report(library_api=library_api, send_id=newest, body=_drawn(evidence="restored", at=at))
    expected = ("returned", "taken_back") if newer == "taken_back" else ("typed", None)
    assert _sent_tab(library_api=library_api, page_id=page) == [(newest, *expected, 1)]


def test_a_returned_send_keeps_its_row_until_newer_sends_carry_each_of_its_notes(*, library_api, page, writer):
    """A row stays while any one of its notes is still in the tray with no newer typed send carrying it."""
    one = add_note(client=library_api, page_id=page)
    two = add_note(client=library_api, page_id=page, quote="The cause is the NTP poll.")
    older = _typed(library_api=library_api, page_id=page, notes=[one, two])
    _back(library_api=library_api, send_id=older)

    carries_one = _typed(library_api=library_api, page_id=page, notes=[one])
    assert _sent_tab(library_api=library_api, page_id=page) == [
        (carries_one, "typed", None, 1),
        (older, "returned", "taken_back_by_user", 2),
    ]
    carries_two = _typed(library_api=library_api, page_id=page, notes=[two])
    assert _sent_tab(library_api=library_api, page_id=page) == [
        (carries_two, "typed", None, 1),
        (carries_one, "typed", None, 1),
    ]


def test_a_newer_send_held_before_any_typing_leaves_the_returned_row(*, factory_home, library_api, page, writer):
    """A send the writer's state held waits in desktop main's queue with the note, so the older return's
    row leaves the Sent tab while it waits. Removed from the queue, it typed nothing, so it gives the
    writer no notes and lists no row of its own. The older return's row comes back, and still says the
    writer may already hold the notes."""
    note = add_note(client=library_api, page_id=page)
    at = datetime.now(UTC) + timedelta(seconds=1)
    older = _typed(library_api=library_api, page_id=page, notes=[note])
    _report(library_api=library_api, send_id=older, body=_drawn(evidence="stopped", at=at))

    set_state(db_uri=factory_home.db_uri, state="needs_you")
    held = send(client=library_api, page_id=page, notes=[note]).json()
    assert (held["delivered"], held["reason"]) == ("queued", "needs_you")
    assert _sent_tab(library_api=library_api, page_id=page) == [(held["send_id"], "queued", "needs_you", 1)]
    _report(library_api=library_api, send_id=held["send_id"], body={"result": "removed", "reason": "removed_by_user"})
    assert _sent_tab(library_api=library_api, page_id=page) == [(older, "returned", "stopped_by_hook", 1)]


def test_a_returned_row_leaves_while_a_newer_send_of_its_note_is_open_and_comes_back_when_it_is_removed(
    *, library_api, page, writer,
):
    """A newer send carries the note from its ``sending`` on, so the note leaves the tray and the older
    return's row leaves the Sent tab. Desktop main then holds that send in its queue before any typing,
    and the send keeps the note. Its removal from the queue gives the note back to the tray and the
    writer nothing, so the older row comes back."""
    note = add_note(client=library_api, page_id=page)
    older = _typed(library_api=library_api, page_id=page, notes=[note])
    _back(library_api=library_api, send_id=older)
    newer = send(client=library_api, page_id=page, notes=[note]).json()
    assert newer["delivered"] == "to_type"
    assert _sent_tab(library_api=library_api, page_id=page) == [(newer["send_id"], "sending", None, 1)]

    _report(library_api=library_api, send_id=newer["send_id"], body={"result": "queued", "reason": "input_not_clear"})
    assert _sent_tab(library_api=library_api, page_id=page) == [(newer["send_id"], "queued", "input_not_clear", 1)]
    _report(library_api=library_api, send_id=newer["send_id"], body={"result": "removed", "reason": "removed_by_user"})
    assert _sent_tab(library_api=library_api, page_id=page) == [(older, "returned", "taken_back_by_user", 1)]


def test_removing_a_returned_send_s_notes_keeps_its_count_and_then_drops_its_row(*, library_api, page, writer):
    """The row counts the notes its send carried, so removing one of them from the tray leaves the count
    at two. Once the user removed every note it gave back, the row leaves the Sent tab."""
    one = add_note(client=library_api, page_id=page)
    two = add_note(client=library_api, page_id=page, quote="The cause is the NTP poll.")
    older = _typed(library_api=library_api, page_id=page, notes=[one, two])
    assert _back(library_api=library_api, send_id=older)["note_count"] == 2

    _remove(library_api=library_api, note=one)
    assert _sent_tab(library_api=library_api, page_id=page) == [(older, "returned", "taken_back_by_user", 2)]
    # A second Back to tray answers the send as it stands, with the same count.
    assert _back(library_api=library_api, send_id=older)["note_count"] == 2

    _remove(library_api=library_api, note=two)
    assert _sent_tab(library_api=library_api, page_id=page) == []


def test_a_send_lost_after_cowork_typed_it_keeps_its_row_and_one_never_typed_lists_none(
    *, factory_home, library_api, page, writer,
):
    """A ``not_delivered`` return lists only when Cowork entered its message: desktop main reported it
    written, so the writer may hold it. A send desktop main typed nothing of comes back without a row."""
    lost_note = add_note(client=library_api, page_id=page)
    lost = _typed(library_api=library_api, page_id=page, notes=[lost_note])
    with write_transaction(db_uri=factory_home.db_uri) as session:
        row = session.get(LibraryTraySendRow, lost)
        row.updated_at = datetime.now(UTC) - timedelta(seconds=600)
        session.add(row)
    untyped_note = add_note(client=library_api, page_id=page, note="Never typed.")
    untyped = send(client=library_api, page_id=page, notes=[untyped_note]).json()["send_id"]
    held = _report(library_api=library_api, send_id=untyped, body={"result": "queued", "reason": "not_delivered"})
    assert (held["state"], held["reason"]) == ("returned", "not_delivered")

    assert _sent_tab(library_api=library_api, page_id=page) == [(lost, "returned", "not_delivered", 1)]
    assert sorted(tray_notes(client=library_api, page_id=page)) == sorted(
        (lost_note["note_id"], untyped_note["note_id"]),
    )


def test_resolved_sends_still_list_whatever_became_of_a_returned_row(*, library_api, page, writer):
    """A resolved send stays in the Sent tab beside the open sends, while a returned row drops off once a
    newer send carries its notes."""
    first = add_note(client=library_api, page_id=page)
    resolved = _typed(library_api=library_api, page_id=page, notes=[first])
    response = library_api.post(FACTORY_TRAY_RESOLVE_PATH.replace("{send_id}", resolved), headers=WINDOW)
    assert response.json()["state"] == "resolved"
    second = add_note(client=library_api, page_id=page, quote="The cause is the NTP poll.")
    returned = _typed(library_api=library_api, page_id=page, notes=[second])
    _back(library_api=library_api, send_id=returned)
    assert _sent_tab(library_api=library_api, page_id=page) == [
        (returned, "returned", "taken_back_by_user", 1),
        (resolved, "resolved", None, 1),
    ]

    again = _typed(library_api=library_api, page_id=page, notes=[second])
    assert _sent_tab(library_api=library_api, page_id=page) == [
        (again, "typed", None, 1),
        (resolved, "resolved", None, 1),
    ]
