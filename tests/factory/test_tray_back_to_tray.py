"""Back to tray: the window returns an open send's notes to the tray and
closes the send for good, so nothing that lands later changes it."""

from datetime import UTC, datetime, timedelta

import pytest
from sqlmodel import col, select

from cowork import app_secret
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER, FACTORY_TRAY_TAKE_BACK_PATH
from cowork.factory.models import FactoryEventRow
from cowork.factory.write_path import read_transaction
from tests.factory.test_tray_joins import (
    _delivery,
    _projection,
    _prompt,
    _read_at_a_fresh_prompt,
    _resolve,
    _send,
    _typed_send,
    _working_send,
    writer,  # noqa: F401
)
from tests.factory.tray_setup import MAIN, WINDOW, add_note, hook, send, sends, tray_events, tray_notes, written


def _back(*, library_api, send_id: str, headers: dict = WINDOW):
    return library_api.post(FACTORY_TRAY_TAKE_BACK_PATH.replace("{send_id}", send_id), headers=headers)


def _in(*, state: str, factory_home, library_api, page_id: str, capability, start: datetime) -> dict:
    """A send in ``state``, the writer's turn ``p-1`` started at ``start``."""
    if state == "typed":
        return _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    if state == "next_step":
        return _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                             capability=capability, at=start)
    answer = _read_at_a_fresh_prompt(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                     capability=capability, at=start)
    if state == "answered":
        hook(capability=capability, kind="Stop", last_assistant_message="Mondays run the poll late.", prompt_id="p-1",
             received_at=start + timedelta(seconds=2))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == state
    return answer


def _sidecar_ends(*, factory_home) -> list[tuple[int, bool | None, bool | None]]:
    """Each turn end the sidecar stored: its turn, ``restored`` and ``historical``."""
    with read_transaction(db_uri=factory_home.db_uri) as session:
        rows = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.kind == "turn.ended", FactoryEventRow.source == "sidecar",
        ).order_by(col(FactoryEventRow.seq))).all()
    return [(row.data["turn_index"], row.data.get("restored"), row.data.get("historical")) for row in rows]


@pytest.mark.parametrize("state", ["typed", "next_step", "read", "answered"])
def test_back_to_tray_returns_an_open_send_s_notes_and_closes_it_for_good(
    *, factory_home, library_api, writer, state,
):
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _in(state=state, factory_home=factory_home, library_api=library_api, page_id=page_id,
                 capability=capability, start=start)
    send_id = answer["send_id"]
    assert tray_notes(client=library_api, page_id=page_id) == []

    back = _back(library_api=library_api, send_id=send_id)
    assert back.status_code == 200, back.text
    row = back.json()
    assert (row["state"], row["reason"], row["closed"], row["note_count"]) == (
        "returned", "taken_back_by_user", True, 1,
    )
    if state == "answered":
        assert (row["reply"], row["answered_at"] is not None) == ("Mondays run the poll late.", True)
    assert len(tray_notes(client=library_api, page_id=page_id)) == 1
    # The Sent tab keeps it with its returned line; desktop main's watch drops it.
    listed, = sends(client=library_api, page_id=page_id, open=False)
    assert (listed["send_id"], listed["state"], listed["reason"], listed["closed"]) == (
        send_id, "returned", "taken_back_by_user", True,
    )
    assert listed["passages"] == []
    assert listed["reply"] == row["reply"]
    assert sends(client=library_api, page_id=page_id) == []
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (send_id, "returned", "taken_back_by_user", "window")
    events = tray_events(db_uri=factory_home.db_uri)

    # A second click answers it as it stands; Resolve refuses it.
    assert (_back(library_api=library_api, send_id=send_id).json()) == row
    resolve = library_api.post(_resolve(send_id=send_id), headers=WINDOW)
    assert (resolve.status_code, resolve.json()["detail"]) == (409, "send_not_open")
    assert tray_events(db_uri=factory_home.db_uri) == events


@pytest.mark.parametrize("late", [
    "written", "queued-key", "fresh-key", "restored", "stopped", "resubmit", "stop",
])
@pytest.mark.parametrize("state", ["typed", "next_step", "read", "answered"])
def test_nothing_that_lands_after_back_to_tray_changes_the_send(
    *, factory_home, library_api, writer, state, late,
):
    """A restore, a key report, Desktop main's typing report, the user's
    submit of the same message or the reading turn's Stop that lands after
    Back to tray answers the send as it stands, and its notes stay in the
    tray: the writer may get them twice."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _in(state=state, factory_home=factory_home, library_api=library_api, page_id=page_id,
                 capability=capability, start=start)
    send_id = answer["send_id"]
    row = _back(library_api=library_api, send_id=send_id).json()
    events = tray_events(db_uri=factory_home.db_uri)
    notes = tray_notes(client=library_api, page_id=page_id)
    later = start + timedelta(seconds=3)

    if late == "written":
        response = library_api.post(_delivery(send_id=send_id), json=written(), headers=MAIN)
        assert (response.status_code, response.json()) == (200, row)
    elif late == "resubmit":
        hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-9",
             received_at=later, started_at=later - timedelta(milliseconds=5))
    elif late == "stop":
        hook(capability=capability, kind="Stop", last_assistant_message="A late reply.", prompt_id="p-1",
             received_at=later)
    else:
        evidence = late.removesuffix("-key")
        response = library_api.post(_delivery(send_id=send_id), json={
            "result": "taken_back", "at": later.isoformat(), "evidence": evidence,
        }, headers=MAIN)
        assert (response.status_code, response.json()) == (200, row)

    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reason) == ("returned", "taken_back_by_user")
    if state != "answered":
        assert (stored.reply, stored.answered_at) == (None, None)
    assert tray_notes(client=library_api, page_id=page_id) == notes
    assert tray_events(db_uri=factory_home.db_uri) == events
    assert [listed["send_id"] for listed in sends(client=library_api, page_id=page_id, open=False)] == [send_id]


def test_back_to_tray_waits_for_the_typing_report_and_refuses_a_send_that_came_back(
    *, factory_home, library_api, writer,
):
    page_id, _capability = writer
    note = add_note(client=library_api, page_id=page_id)
    send_id = send(client=library_api, page_id=page_id, notes=[note]).json()["send_id"]
    # The user clicks Back to tray while desktop main still types.
    early = _back(library_api=library_api, send_id=send_id)
    assert (early.status_code, early.json()) == (409, {"detail": "delivery_pending"})
    assert early.headers.get("X-Cowork-Reason") is None
    held = library_api.post(_delivery(send_id=send_id), json={"result": "queued", "reason": "not_delivered"},
                            headers=MAIN)
    assert held.json()["state"] == "returned"
    refused = _back(library_api=library_api, send_id=send_id)
    assert (refused.status_code, refused.json()) == (409, {"detail": "send_not_open"})

    resolved_id = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)["send_id"]
    assert library_api.post(_resolve(send_id=resolved_id), headers=WINDOW).status_code == 200
    refused = _back(library_api=library_api, send_id=resolved_id)
    assert (refused.status_code, refused.json()) == (409, {"detail": "send_not_open"})
    missing = _back(library_api=library_api, send_id="snd_missing")
    assert missing.status_code == 404
    assert [event[1] for event in tray_events(db_uri=factory_home.db_uri)] == [
        "sending", "returned", "sending", "typed", "resolved",
    ]


def test_back_to_tray_on_a_send_a_take_back_returned_is_refused(*, factory_home, library_api, writer):
    """A send a key returned is no longer open: its notes are in the tray
    already, and the window has nothing to take back."""
    page_id, _capability = writer
    entered = datetime.now(UTC)
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    taken = library_api.post(_delivery(send_id=answer["send_id"]), json={
        "result": "taken_back", "at": (entered + timedelta(seconds=1)).isoformat(), "evidence": "fresh",
    }, headers=MAIN)
    assert (taken.json()["state"], taken.json()["closed"]) == ("returned", False)
    refused = _back(library_api=library_api, send_id=answer["send_id"])
    assert (refused.status_code, refused.json()) == (409, {"detail": "send_not_open"})


@pytest.mark.parametrize(("refusal", "status", "detail"), [
    ("no-proof", 403, "window_proof_required"),
    ("app-secret-only", 403, "window_proof_required"),
    ("no-assertion", 401, "factory_assertion_required"),
    ("wrong-assertion", 401, "factory_assertion_required"),
])
def test_back_to_tray_needs_the_window_proof_and_the_signed_in_assertion(
    *, factory_home, library_api, writer, refusal, status, detail,
):
    page_id, _capability = writer
    send_id = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)["send_id"]
    headers = dict(WINDOW)
    if refusal == "no-proof":
        del headers[app_secret.WINDOW_PROOF_HEADER]
    elif refusal == "app-secret-only":
        headers = {app_secret.HEADER: MAIN[app_secret.HEADER], FACTORY_SIGNED_IN_HEADER: "1"}
    elif refusal == "no-assertion":
        del headers[FACTORY_SIGNED_IN_HEADER]
    else:
        headers[FACTORY_SIGNED_IN_HEADER] = "0"
    events = tray_events(db_uri=factory_home.db_uri)
    refused = _back(library_api=library_api, send_id=send_id, headers=headers)
    assert (refused.status_code, refused.json()) == (status, {"detail": detail})
    assert tray_events(db_uri=factory_home.db_uri) == events
    assert _send(factory_home=factory_home, send_id=send_id).state == "typed"


def test_a_restore_drawn_before_back_to_tray_still_ends_the_reading_turn(*, factory_home, library_api, writer):
    """The user's hook blocked the prompt that read the send, so its message
    was drawn back in the input, and the user clicked Back to tray before
    desktop main's report of that restore landed. The send stays as Back to
    tray left it, and the turn that never ran ends, so the writer reads idle."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _read_at_a_fresh_prompt(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                     capability=capability, at=start)
    row = _back(library_api=library_api, send_id=answer["send_id"]).json()
    assert _projection(factory_home=factory_home).state == "working"
    drawn = start + timedelta(milliseconds=120)
    for _ in range(2):
        # Desktop main retries the report until it is answered.
        response = library_api.post(_delivery(send_id=answer["send_id"]), json={
            "result": "taken_back", "at": drawn.isoformat(), "evidence": "restored",
        }, headers=MAIN)
        assert (response.status_code, response.json()) == (200, row)
    assert _sidecar_ends(factory_home=factory_home) == [(2, True, None)]
    assert _projection(factory_home=factory_home).state == "idle"
