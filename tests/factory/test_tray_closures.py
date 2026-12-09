"""When a returned send closes for good (C19), and what desktop main's reports on a closed send's
prompt still do (C21): a returned send that may still read closes once a newer send to the same
writer carries any of its notes, or once the writer holds more than ``TRAY_REOPENABLE_KEPT`` of
them, oldest first. Desktop main's reports on the prompt of a send closed for good only end that
prompt's turn, and a returned send that reads again drops the reply it had."""

from datetime import UTC, datetime, timedelta

import pytest

from cowork.factory import tray
from cowork.factory.models import LibraryTraySendRow
from cowork.factory.tray_contracts import TRAY_REOPENABLE_KEPT
from cowork.factory.write_path import write_transaction
from tests.factory.test_tray_back_to_tray import _back
from tests.factory.test_tray_joins import (
    _delivery,
    _projection,
    _prompt,
    _resolve,
    _send,
    writer,  # noqa: F401
)
from tests.factory.test_tray_restores import _historical_sidecar_ends
from tests.factory.test_tray_screen_evidence import _sent_and_entered, _take_back, _turn_index
from tests.factory.tray_setup import MAIN, WINDOW, add_note, hook, send, sends, set_state, tray_notes, written


def _returned(*, library_api, page_id: str, note: dict, entered: datetime) -> dict:
    """A send of ``note`` typed for the idle writer at ``entered`` that the
    user's Esc took back 50 ms later, before its prompt ran."""
    answer = send(client=library_api, page_id=page_id, notes=[note]).json()
    assert answer["delivered"] == "to_type", answer
    report = library_api.post(_delivery(send_id=answer["send_id"]), json=written(entered_at=entered), headers=MAIN)
    assert report.json()["state"] == "typed"
    row = _take_back(library_api=library_api, send_id=answer["send_id"], at=entered + timedelta(milliseconds=50),
                     evidence="fresh").json()
    assert (row["state"], row["reason"], row["closed"]) == ("returned", "taken_back", False)
    return answer


def _open_ids(*, library_api, page_id: str) -> list[str]:
    return [row["send_id"] for row in sends(client=library_api, page_id=page_id)]


@pytest.mark.parametrize("result", ["written", "queued"])
def test_a_newer_send_that_carries_a_returned_sends_note_closes_it_for_good(
    *, factory_home, library_api, writer, result,
):
    """The user's Esc took send A back, so its note came back to the tray,
    and the user sent that note again in send B. Once B is typed, A closes
    for good: the open list drops it, which ends desktop main's watch, and
    the user's later resubmit of A's message from the box's history reads
    nothing, so B alone carries the note. A send desktop main held instead
    carries nothing, and A stays open."""
    page_id, capability = writer
    start = datetime.now(UTC)
    note = add_note(client=library_api, page_id=page_id)
    first = _returned(library_api=library_api, page_id=page_id, note=note, entered=start)
    assert _open_ids(library_api=library_api, page_id=page_id) == [first["send_id"]]
    second = send(client=library_api, page_id=page_id, notes=[note]).json()
    body = written(entered_at=start + timedelta(seconds=2)) if result == "written" else {
        "result": "queued", "reason": "unsent_text",
    }
    library_api.post(_delivery(send_id=second["send_id"]), json=body, headers=MAIN)
    closed = result == "written"
    assert (_send(factory_home=factory_home, send_id=first["send_id"]).closed_at is not None) is closed
    assert (first["send_id"] in _open_ids(library_api=library_api, page_id=page_id)) is not closed
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=first), prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    assert _send(factory_home=factory_home, send_id=first["send_id"]).state == ("returned" if closed else "read")


def test_a_newer_send_to_another_writer_leaves_the_returned_send_open(*, factory_home, library_api, writer):
    """A send closes only for a newer send to the same writer's tab: the
    same note sent to another writer leaves it open."""
    page_id, _capability = writer
    start = datetime.now(UTC)
    note = add_note(client=library_api, page_id=page_id)
    first = _returned(library_api=library_api, page_id=page_id, note=note, entered=start)
    with write_transaction(db_uri=factory_home.db_uri) as session:
        row = session.get(LibraryTraySendRow, first["send_id"])
        assert row is not None
        row.session_id = "another-writer"
        session.add(row)
    second = send(client=library_api, page_id=page_id, notes=[note]).json()
    library_api.post(_delivery(send_id=second["send_id"]), json=written(), headers=MAIN)
    assert _send(factory_home=factory_home, send_id=first["send_id"]).closed_at is None


def test_the_oldest_returned_send_closes_first_past_the_writers_ten(*, factory_home, library_api, writer):
    """Each of the user's Esc keys returned one more send that may still
    read. The writer keeps the newest ``TRAY_REOPENABLE_KEPT`` open: the
    eleventh return closes the first send for good, and the twelfth the
    second, so the open list holds the newest ten, newest first."""
    page_id, _capability = writer
    start = datetime.now(UTC)
    returned = [
        _returned(library_api=library_api, page_id=page_id, note=add_note(client=library_api, page_id=page_id),
                  entered=start + timedelta(seconds=index))["send_id"]
        for index in range(TRAY_REOPENABLE_KEPT)
    ]
    assert _open_ids(library_api=library_api, page_id=page_id) == returned[::-1]
    for index in (TRAY_REOPENABLE_KEPT, TRAY_REOPENABLE_KEPT + 1):
        returned.append(_returned(
            library_api=library_api, page_id=page_id, note=add_note(client=library_api, page_id=page_id),
            entered=start + timedelta(seconds=index),
        )["send_id"])
        kept = returned[-TRAY_REOPENABLE_KEPT:]
        assert _open_ids(library_api=library_api, page_id=page_id) == kept[::-1]
    closed = [_send(factory_home=factory_home, send_id=send_id).closed_at is not None for send_id in returned]
    assert closed == [True, True] + [False] * TRAY_REOPENABLE_KEPT


@pytest.mark.parametrize(("evidence", "began_ms", "drawn_ms"), [("restored", 94, 120), ("fresh", 30, 50)])
def test_a_report_on_a_closed_sends_resubmit_ends_its_turn_and_leaves_the_send(
    *, factory_home, library_api, writer, evidence, began_ms, drawn_ms, monkeypatch,
):
    """The user took a read send back with Back to tray, which closed it,
    and later submitted its message again from the box's history. That
    prompt reads nothing. The user's hook blocked it, so the box held it
    again 120 ms later, or the user's Esc put it back 50 ms after its Enter:
    desktop main still reports it, and the report ends that prompt's turn,
    publishes the end, and changes nothing of the send. A report from before
    that prompt's hook began ends nothing."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _sent_and_entered(factory_home=factory_home, library_api=library_api, page_id=page_id, entered=start)
    send_id = answer["send_id"]
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(milliseconds=96), started_at=start + timedelta(milliseconds=94))
    hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id="p-1",
         received_at=start + timedelta(seconds=2))
    row = _back(library_api=library_api, send_id=send_id).json()
    assert (row["state"], row["reason"], row["closed"]) == ("returned", "taken_back_by_user", True)
    again = start + timedelta(seconds=5)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2",
         received_at=again + timedelta(milliseconds=96), started_at=again + timedelta(milliseconds=began_ms))
    assert _projection(factory_home=factory_home).state == "working"
    early = _take_back(library_api=library_api, send_id=send_id, at=again, evidence=evidence)
    assert early.json() == row
    assert _historical_sidecar_ends(factory_home=factory_home) == []
    published: list[str] = []
    real = tray.notifier_for
    monkeypatch.setattr(tray, "notifier_for", lambda *, db_uri: published.append(db_uri) or real(db_uri=db_uri))
    report = _take_back(library_api=library_api, send_id=send_id, at=again + timedelta(milliseconds=drawn_ms),
                        evidence=evidence)
    assert report.json() == row
    assert published
    assert _historical_sidecar_ends(factory_home=factory_home) == [
        (_turn_index(factory_home=factory_home, prompt_id="p-2"), False),
    ]
    assert _projection(factory_home=factory_home).state == "idle"
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reason, stored.reply) == ("returned", "taken_back_by_user", "Done.")


def test_up_on_a_closed_sends_queued_resubmit_takes_it_out_of_the_queue(*, factory_home, library_api, writer):
    """The user resolved a read send, later submitted its message again
    while the writer ran another turn, so Claude Code queued it, and then
    took the queue back with Up. Desktop main's ``queued`` report takes that
    prompt out of the queue, so the running turn's Stop drains nothing and
    the writer reads idle; the resolved send stays resolved."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _sent_and_entered(factory_home=factory_home, library_api=library_api, page_id=page_id, entered=start)
    send_id = answer["send_id"]
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(milliseconds=96), started_at=start + timedelta(milliseconds=94))
    hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id="p-1",
         received_at=start + timedelta(seconds=2))
    resolved = library_api.post(_resolve(send_id=send_id), headers=WINDOW).json()
    assert (resolved["state"], resolved["closed"]) == ("resolved", True)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Write about rain.", prompt_id="p-3",
         received_at=start + timedelta(seconds=4))
    set_state(db_uri=factory_home.db_uri, state="working")
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-3",
         received_at=start + timedelta(seconds=5))
    report = _take_back(library_api=library_api, send_id=send_id, at=start + timedelta(seconds=6), evidence="queued")
    assert report.json() == resolved
    hook(capability=capability, kind="Stop", last_assistant_message="Rain falls.", prompt_id="p-3",
         received_at=start + timedelta(seconds=9))
    assert _projection(factory_home=factory_home).state == "idle"
    assert _send(factory_home=factory_home, send_id=send_id).state == "resolved"


def test_a_returned_send_read_again_takes_the_same_reply_as_a_new_answer(*, factory_home, library_api, writer):
    """A Stop answered the send with "Done.", and the box then held its
    message again (the restore's report returns an answered send), so the
    returned send drops that reply. The user submits the message again, and
    a Stop with the same text answers it as a new answer."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _sent_and_entered(factory_home=factory_home, library_api=library_api, page_id=page_id, entered=start)
    send_id = answer["send_id"]
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(milliseconds=96), started_at=start + timedelta(milliseconds=94))
    hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id="p-1",
         received_at=start + timedelta(milliseconds=110))
    first = _send(factory_home=factory_home, send_id=send_id)
    assert (first.state, first.reply) == ("answered", "Done.")
    row = _take_back(library_api=library_api, send_id=send_id, at=start + timedelta(milliseconds=140),
                     evidence="restored").json()
    assert (row["state"], row["closed"], row["reply"], row["answered_at"], row["answered_version"]) == (
        "returned", False, None, None, None,
    )
    assert tray_notes(client=library_api, page_id=page_id) != []
    again = start + timedelta(seconds=3)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2",
         received_at=again + timedelta(milliseconds=96), started_at=again + timedelta(milliseconds=94))
    assert _send(factory_home=factory_home, send_id=send_id).state == "read"
    hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id="p-2",
         received_at=again + timedelta(seconds=2))
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reply, stored.answered_at) == ("answered", "Done.", again + timedelta(seconds=2))
