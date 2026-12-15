"""A work item's tray sends across its pages (``GET`` the tray's sends with
``work_item_id``), and the notes each send carried in every state."""

from uuid import uuid4

import pytest

from cowork.factory import library, tray
from cowork.factory.contract import (
    ERROR_CODE_HEADER,
    FACTORY_TRAY_DELIVERY_PATH,
    FACTORY_TRAY_NOTE_PATH,
    FACTORY_TRAY_RESOLVE_PATH,
    FACTORY_TRAY_SEND_NOTES_PATH,
    FACTORY_TRAY_SENDS_PATH,
    FACTORY_TRAY_TAKE_BACK_PATH,
)
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item
from tests.factory.tray_setup import (
    FIRST,
    MAIN,
    OWNER,
    PROJECT,
    WINDOW,
    WRITER,
    add_note,
    ready_writer,
    release,
    send,
    sends,
    set_state,
    written,
)


def _page(*, db_uri: str, work_item_id: str | None, title: str) -> str:
    """A findings page the writer saved for ``work_item_id``."""
    return library.write_page(
        db_uri=db_uri, owner_user_id=OWNER, project_id=PROJECT, session_id=WRITER, flow_agent="build",
        harness="claude_code", work_item_id=work_item_id, kind="findings", title=title, markdown=FIRST,
    ).page_id


def _item_sends(*, client, work_item_id: str, open: bool = False) -> list[dict]:
    response = client.get(FACTORY_TRAY_SENDS_PATH, params={"work_item_id": work_item_id, "open": open})
    assert response.status_code == 200, response.text
    return response.json()["sends"]


def _typed(*, client, page_id: str, notes: list[dict]) -> str:
    """A send of ``notes`` that desktop main typed into the idle writer; its id."""
    answer = send(client=client, page_id=page_id, notes=notes).json()
    assert answer["delivered"] == "to_type", answer
    delivery = client.post(FACTORY_TRAY_DELIVERY_PATH.replace("{send_id}", answer["send_id"]), json=written(),
                           headers=MAIN)
    assert delivery.json()["state"] == "typed", delivery.text
    return answer["send_id"]


def _carried(note: dict) -> dict:
    """``note`` as a send row lists it, resolved on the line ``tray_setup.send`` gives."""
    return {"note_id": note["note_id"], "anchor": note["anchor"], "note": note["note"], "line": 3}


@pytest.fixture
def item(*, factory_home, factory_work_item_project, library_api, handoff_held) -> dict[str, str]:
    """The owner's work item with two findings pages, a page of the owner's
    other work item, and the writer of all three, launched and idle."""
    run_factory_migrations(db_uri=factory_home.db_uri)
    db_uri = factory_home.db_uri

    def create(*, owner: str, title: str) -> str:
        return create_work_item(
            db_uri=db_uri, owner_user_id=owner, project_id=factory_work_item_project,
            item=WorkItemCreate(title=title),
        ).id

    mine, other = create(owner=OWNER, title="Fix the clock"), create(owner=OWNER, title="Another item")
    pages = {
        "id": mine, "other": other, "foreign": create(owner="owner-2", title="Someone else's"),
        "first": _page(db_uri=db_uri, work_item_id=mine, title="Clock test"),
        "second": _page(db_uri=db_uri, work_item_id=mine, title="Clock follow-up"),
        "elsewhere": _page(db_uri=db_uri, work_item_id=other, title="Other findings"),
    }
    ready_writer(db_uri=db_uri)
    return pages


def test_a_work_items_sends_across_its_pages_list_newest_first_with_the_notes_they_carried(library_api, item):
    first_note = add_note(client=library_api, page_id=item["first"])
    second_note = add_note(client=library_api, page_id=item["second"], note="Does this hold for the hourly job too?")
    first = _typed(client=library_api, page_id=item["first"], notes=[first_note])
    second = _typed(client=library_api, page_id=item["second"], notes=[second_note])
    elsewhere = add_note(client=library_api, page_id=item["elsewhere"])
    _typed(client=library_api, page_id=item["elsewhere"], notes=[elsewhere])

    listed = _item_sends(client=library_api, work_item_id=item["id"])

    assert [(row["send_id"], row["page_id"], row["work_item_id"]) for row in listed] == [
        (second, item["second"], item["id"]), (first, item["first"], item["id"]),
    ]
    # A typed send has left the queue, so ``notes`` is empty, and ``sent_notes`` still holds what it carried.
    assert [(row["state"], row["notes"], row["sent_notes"], row["sent_message"]) for row in listed] == [
        ("typed", [], [_carried(second_note)], None), ("typed", [], [_carried(first_note)], None),
    ]
    assert [[passage["note_id"] for passage in row["passages"]] for row in listed] == [
        [second_note["note_id"]], [first_note["note_id"]],
    ]
    # Desktop main's watch of open sends reads the same sends by work item.
    assert [row["send_id"] for row in _item_sends(client=library_api, work_item_id=item["id"], open=True)] == [
        second, first,
    ]


def test_the_page_read_lists_the_page_s_own_sends_as_the_work_item_read_lists_them(library_api, item):
    note = add_note(client=library_api, page_id=item["first"])
    first = _typed(client=library_api, page_id=item["first"], notes=[note])
    other = add_note(client=library_api, page_id=item["second"])
    _typed(client=library_api, page_id=item["second"], notes=[other])

    by_page = sends(client=library_api, page_id=item["first"], open=False)
    by_item = _item_sends(client=library_api, work_item_id=item["id"])

    assert [row["send_id"] for row in by_page] == [first]
    assert by_page == [row for row in by_item if row["send_id"] == first]


def test_a_send_keeps_its_notes_after_it_leaves_the_queue(factory_home, library_api, item):
    set_state(db_uri=factory_home.db_uri, state="needs_you")
    note = add_note(client=library_api, page_id=item["first"])
    held = send(client=library_api, page_id=item["first"], notes=[note]).json()
    assert held["delivered"] == "queued", held
    queued, = _item_sends(client=library_api, work_item_id=item["id"])
    assert (queued["state"], queued["notes"], queued["sent_notes"]) == ("queued", [_carried(note)], [_carried(note)])

    set_state(db_uri=factory_home.db_uri, state="idle")
    assert release(client=library_api, send_id=held["send_id"]).json()["delivered"] == "to_type"
    library_api.post(FACTORY_TRAY_DELIVERY_PATH.replace("{send_id}", held["send_id"]), json=written(), headers=MAIN)

    typed, = _item_sends(client=library_api, work_item_id=item["id"])
    assert (typed["state"], typed["notes"], typed["sent_notes"]) == ("typed", [], [_carried(note)])


def test_a_note_removed_after_back_to_tray_leaves_the_typed_text_in_its_place(library_api, item):
    """Back to tray puts a send's notes back in the tray, where the user can
    remove one. Its link to the send goes with it, so the send lists the
    message it typed instead."""
    kept = add_note(client=library_api, page_id=item["first"], note="Why only on Mondays?")
    removed = add_note(client=library_api, page_id=item["first"], quote="The cause is the NTP poll.",
                       note="Does this hold for the hourly job too?")
    send_id = _typed(client=library_api, page_id=item["first"], notes=[kept, removed])
    back = library_api.post(FACTORY_TRAY_TAKE_BACK_PATH.replace("{send_id}", send_id), headers=WINDOW)
    assert back.json()["sent_message"] is None
    deleted = library_api.delete(FACTORY_TRAY_NOTE_PATH.replace("{note_id}", removed["note_id"]), headers=WINDOW)
    assert deleted.status_code == 204, deleted.text

    row, = _item_sends(client=library_api, work_item_id=item["id"])

    assert (row["state"], row["reason"], row["note_count"]) == ("returned", "taken_back_by_user", 2)
    assert row["sent_notes"] == [_carried(kept)]
    assert row["sent_message"].startswith(f"{send_id}: notes from the Library tray on ")
    assert "Why only on Mondays?" in row["sent_message"]
    assert "Does this hold for the hourly job too?" in row["sent_message"]


def test_a_resolved_send_keeps_the_notes_it_carried(library_api, item):
    note = add_note(client=library_api, page_id=item["first"])
    send_id = _typed(client=library_api, page_id=item["first"], notes=[note])
    resolved = library_api.post(FACTORY_TRAY_RESOLVE_PATH.replace("{send_id}", send_id), headers=WINDOW)
    assert resolved.status_code == 200, resolved.text

    row, = _item_sends(client=library_api, work_item_id=item["id"])

    assert (row["send_id"], row["state"], row["notes"]) == (send_id, "resolved", [])
    assert (row["sent_notes"], row["sent_message"]) == ([_carried(note)], None)


def test_an_earlier_send_keeps_the_words_it_carried_when_a_later_send_edits_them(factory_home, library_api, item):
    """Back to tray puts a typed send's notes back in the tray, where a later
    send carries one again, queued, and desktop main's Edit changes its words.
    The earlier send carried the first words, which its row and ``tray_read``
    still give. Read from the note's tray row, both would give the edited
    words, with no ``sent_message`` to say otherwise."""
    first = add_note(client=library_api, page_id=item["first"], note="Original words")
    second = add_note(client=library_api, page_id=item["first"], quote="The cause is the NTP poll.", note="Second")
    older = _typed(client=library_api, page_id=item["first"], notes=[first, second])
    back = library_api.post(FACTORY_TRAY_TAKE_BACK_PATH.replace("{send_id}", older), headers=WINDOW)
    assert back.status_code == 200, back.text
    set_state(db_uri=factory_home.db_uri, state="needs_you")
    newer = send(client=library_api, page_id=item["first"], notes=[first]).json()
    assert newer["delivered"] == "queued", newer
    edited = library_api.post(
        FACTORY_TRAY_SEND_NOTES_PATH.replace("{send_id}", newer["send_id"]),
        json={"notes": [{"note_id": first["note_id"], "note": "Edited later"}]}, headers=MAIN,
    )
    assert edited.status_code == 200, edited.text
    assert [note["note"] for note in edited.json()["sent_notes"]] == ["Edited later"]

    rows = {row["send_id"]: row for row in _item_sends(client=library_api, work_item_id=item["id"])}

    assert [note["note"] for note in rows[older]["sent_notes"]] == ["Original words", "Second"]
    assert rows[older]["sent_message"] is None
    assert [note["note"] for note in rows[newer["send_id"]]["notes"]] == ["Edited later"]
    assert [note["note"] for note in rows[newer["send_id"]]["sent_notes"]] == ["Edited later"]
    # The note's tray row keeps the new words, should the queued send come back.
    assert factory_home.rows(sql="SELECT note FROM library_tray_notes WHERE note_id = ?",
                             parameters=(first["note_id"],)) == [("Edited later",)]
    read = tray.read_send_notes(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=PROJECT,
                                session_id=WRITER, send_id=older, cursor=None)
    assert [note.note for note in read.notes] == ["Original words", "Second"]
    read = tray.read_send_notes(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=PROJECT,
                                session_id=WRITER, send_id=newer["send_id"], cursor=None)
    assert [note.note for note in read.notes] == ["Edited later"]


@pytest.mark.parametrize("params", [{"open": "false"}, "both"], ids=["neither_for_the_sent_tab", "both"])
def test_a_read_names_at_most_one_of_a_page_and_a_work_item(library_api, item, params):
    """Neither lists every page's open sends, so only the Sent tab's read of neither is refused."""
    if params == "both":
        params = {"page_id": item["first"], "work_item_id": item["id"]}

    response = library_api.get(FACTORY_TRAY_SENDS_PATH, params=params)

    assert (response.status_code, response.json()) == (422, {"detail": "invalid_argument"})
    assert response.headers[ERROR_CODE_HEADER] == "invalid_argument"


@pytest.mark.parametrize("which", ["foreign", "unknown"])
def test_another_accounts_or_an_unknown_work_item_is_not_found(library_api, item, which):
    work_item_id = item["foreign"] if which == "foreign" else str(uuid4())

    response = library_api.get(FACTORY_TRAY_SENDS_PATH, params={"work_item_id": work_item_id})

    assert (response.status_code, response.json()) == (404, {"detail": "work_item_not_found"})
    assert response.headers[ERROR_CODE_HEADER] == "work_item_not_found"
