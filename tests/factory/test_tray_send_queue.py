"""The send queue's tray side: a send the writer can't take yet waits queued
with its message, and desktop main releases it, edits its notes, removes it
or reports its tab gone. Resolve and Back to tray refuse it, and every quit
returns it."""

import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlmodel import select

from cowork.factory import events, tray
from cowork.factory.contract import (
    ERROR_CODE_HEADER,
    FACTORY_TRAY_DELIVERY_PATH,
    FACTORY_TRAY_NOTES_PATH,
    FACTORY_TRAY_RELEASE_PATH,
    FACTORY_TRAY_RESOLVE_PATH,
    FACTORY_TRAY_SEND_NOTES_PATH,
    FACTORY_TRAY_TAKE_BACK_PATH,
    HostedTabExit,
)
from cowork.factory.event_stream import append_event
from cowork.factory.hosted_tabs import record_exit
from cowork.factory.library_contracts import Anchor
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import (
    AskRow,
    FactoryEventRow,
    FactoryHostedTab,
    FactorySessionRow,
    LibraryPageRow,
    LibraryTrayNoteRow,
    LibraryTraySendRow,
)
from cowork.factory.records import read_interventions
from cowork.factory.session_state import SessionProjection
from cowork.factory.tray_message import TrayMessageNote
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.tray_setup import (
    MAIN,
    OWNER,
    PROJECT,
    WINDOW,
    WRITER,
    WRITER_NAME,
    add_note,
    exit_before_any_hook,
    exit_writer,
    hook,
    hook_capability,
    launch,
    ready_writer,
    recorded_writer,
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


@pytest.fixture
def page(*, factory_home, library_api, handoff_held):
    run_factory_migrations(db_uri=factory_home.db_uri)
    return write(db_uri=factory_home.db_uri).page_id


@pytest.fixture
def writer(*, factory_home, page):
    return ready_writer(db_uri=factory_home.db_uri)


def _delivery(*, send_id: str) -> str:
    return FACTORY_TRAY_DELIVERY_PATH.replace("{send_id}", send_id)


def _report(*, client, send_id: str, body: dict):
    return client.post(_delivery(send_id=send_id), json=body, headers=MAIN)


def _edit(*, client, send_id: str, notes: list[dict], headers=MAIN):
    # json.dumps escapes a lone surrogate, which a client's UTF-8 encoder would refuse.
    return client.post(FACTORY_TRAY_SEND_NOTES_PATH.replace("{send_id}", send_id), content=json.dumps({"notes": notes}),
                       headers={**headers, "Content-Type": "application/json"})


def _stored(*, factory_home, send_id: str) -> LibraryTraySendRow:
    with read_transaction(db_uri=factory_home.db_uri) as session:
        return session.get(LibraryTraySendRow, send_id)


def _age(*, factory_home, send_id: str, seconds: int) -> None:
    """Make the send look as if nothing touched it for ``seconds``."""
    with write_transaction(db_uri=factory_home.db_uri) as session:
        row = session.get(LibraryTraySendRow, send_id)
        row.updated_at = datetime.now(UTC) - timedelta(seconds=seconds)
        session.add(row)


def _queued(*, factory_home, library_api, page_id: str, state: str = "needs_you", notes: int = 1) -> dict:
    """A send of ``notes`` new notes to a writer in ``state``, which queues it."""
    set_state(db_uri=factory_home.db_uri, state=state)
    added = [
        add_note(client=library_api, page_id=page_id, quote=quote, note=f"Note {index}")
        for index, quote in enumerate(("The clock drifts.", "The cause is the NTP poll.")[:notes])
    ]
    answer = send(client=library_api, page_id=page_id, notes=added).json()
    assert answer["delivered"] == "queued", answer
    return answer


def _tray_words(*, client, page_id: str) -> list[str | None]:
    response = client.get(FACTORY_TRAY_NOTES_PATH, params={"page_id": page_id})
    assert response.status_code == 200, response.text
    return [note["note"] for note in response.json()["notes"]]


def test_a_release_to_an_idle_writer_types_the_stored_message_and_starts_the_sending_clock(
    *, factory_home, library_api, page, writer,
):
    held = _queued(factory_home=factory_home, library_api=library_api, page_id=page)
    send_id = held["send_id"]
    # A queued send waits in desktop main's queue, which the tray's sweep never takes for lost.
    _age(factory_home=factory_home, send_id=send_id, seconds=600)
    assert [row["state"] for row in sends(client=library_api, page_id=page)] == ["queued"]

    set_state(db_uri=factory_home.db_uri, state="idle")
    released = release(client=library_api, send_id=send_id)
    assert released.status_code == 200, released.text
    answer = released.json()
    assert {key: answer[key] for key in ("send_id", "session_id", "agent_name", "delivered", "reason",
                                         "writer_state", "inline", "asked_since_prompt", "recent_prompts")} == {
        "send_id": send_id, "session_id": WRITER, "agent_name": WRITER_NAME, "delivered": "to_type",
        "reason": None, "writer_state": "idle", "inline": True, "asked_since_prompt": False, "recent_prompts": [],
    }
    assert answer["parts"] == held["parts"]
    stored = _stored(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reason, stored.writer_state) == ("sending", None, "idle")
    assert stored.updated_at > datetime.now(UTC) - timedelta(seconds=5)
    # The sending clock runs from the release, so the send is not lost yet.
    assert [row["state"] for row in sends(client=library_api, page_id=page)] == ["sending"]
    assert tray_events(db_uri=factory_home.db_uri) == [
        (send_id, "queued", "needs_you", "window"), (send_id, "sending", None, "window"),
    ]
    report = _report(client=library_api, send_id=send_id, body=written())
    assert (report.status_code, report.json()["state"]) == (200, "typed")
    assert tray_notes(client=library_api, page_id=page) == []


def test_a_released_send_left_sending_past_its_timeout_comes_back(*, factory_home, library_api, page, writer):
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page)["send_id"]
    set_state(db_uri=factory_home.db_uri, state="idle")
    assert release(client=library_api, send_id=send_id).json()["delivered"] == "to_type"
    _age(factory_home=factory_home, send_id=send_id, seconds=121)
    assert sends(client=library_api, page_id=page) == []
    stored = _stored(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reason) == ("returned", "not_delivered")
    assert len(tray_notes(client=library_api, page_id=page)) == 1


def test_a_release_to_a_working_writer_types_at_its_next_step(*, factory_home, library_api, page, writer):
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page)["send_id"]
    set_state(db_uri=factory_home.db_uri, state="working")
    answer = release(client=library_api, send_id=send_id).json()
    assert (answer["delivered"], answer["writer_state"]) == ("to_type", "working")
    report = _report(client=library_api, send_id=send_id, body=written())
    assert report.json()["state"] == "next_step"


def test_a_release_while_the_writer_still_takes_no_text_keeps_the_send_queued(
    *, factory_home, library_api, page, writer,
):
    held = _queued(factory_home=factory_home, library_api=library_api, page_id=page)
    send_id = held["send_id"]
    again = release(client=library_api, send_id=send_id).json()
    assert {key: again[key] for key in ("delivered", "reason", "writer_state", "parts", "recent_prompts")} == {
        "delivered": "queued", "reason": "needs_you", "writer_state": None, "parts": held["parts"],
        "recent_prompts": [],
    }
    # The same hold changes nothing, so no event goes out.
    assert tray_events(db_uri=factory_home.db_uri) == [(send_id, "queued", "needs_you", "window")]

    set_state(db_uri=factory_home.db_uri, state="starting")
    assert (release(client=library_api, send_id=send_id).json()["reason"]) == "no_input_state"
    assert release(client=library_api, send_id=send_id).json()["delivered"] == "queued"
    assert tray_events(db_uri=factory_home.db_uri) == [
        (send_id, "queued", "needs_you", "window"), (send_id, "queued", "no_input_state", "window"),
    ]
    assert _stored(factory_home=factory_home, send_id=send_id).reason == "no_input_state"


@pytest.mark.parametrize(("state", "delivered", "writer_state"), [
    ("starting", "to_type", "working"),
    ("idle", "to_type", "idle"),
    # Cowork never answers a dialog for the user, so Send now stays off.
    ("needs_you", "queued", None),
    # Nor does it type into a writer that waits for Resume.
    ("stopped", "queued", None),
    ("interrupted", "queued", None),
    ("failed", "queued", None),
])
def test_send_now_types_through_no_input_state_but_not_a_dialog_or_a_resume_wait(
    *, factory_home, library_api, page, writer, state, delivered, writer_state,
):
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page)["send_id"]
    set_state(db_uri=factory_home.db_uri, state=state)
    answer = release(client=library_api, send_id=send_id, send_now=True).json()
    assert (answer["delivered"], answer["writer_state"]) == (delivered, writer_state)
    assert _stored(factory_home=factory_home, send_id=send_id).state == (
        "sending" if delivered == "to_type" else "queued"
    )


@pytest.mark.parametrize("after_resume", ["working", "idle"])
def test_notes_for_a_stopped_writer_wait_until_the_writers_turn_resumes(
    *, factory_home, library_api, page, writer, after_resume,
):
    held = _queued(factory_home=factory_home, library_api=library_api, page_id=page, state="stopped")
    send_id = held["send_id"]
    for send_now in (False, True):
        answer = release(client=library_api, send_id=send_id, send_now=send_now).json()
        assert (answer["delivered"], answer["reason"]) == ("queued", "stopped")
    set_state(db_uri=factory_home.db_uri, state=after_resume)
    answer = release(client=library_api, send_id=send_id).json()
    assert (answer["delivered"], answer["writer_state"], answer["parts"]) == ("to_type", after_resume, held["parts"])


def test_a_send_waits_behind_the_prompt_of_a_confirmed_resume_after_a_restart(*, factory_home, library_api, page, writer):
    """The user sends to a Stopped writer whose process a restart ended, then presses Resume. Resume starts the
    process again and types its own prompt first, so the send waits through that start, before the process registers
    and at its first SessionStart, for Send now and an empty input box too. The prompt's turn releases it."""
    db_uri = factory_home.db_uri
    set_state(db_uri=db_uri, state="stopped")
    record_exit(db_uri=db_uri, session_id=WRITER, exited=HostedTabExit(quitting=True, pid=4242))
    answer = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    assert (answer["delivered"], answer["reason"]) == ("queued", "stopped")
    seq = launch(db_uri=db_uri, relaunch="resume", prompt_follows=True)
    capability = hook_capability(db_uri=db_uri, seq=seq)

    def waits() -> None:
        for send_now in (False, True):
            held = release(client=library_api, send_id=answer["send_id"], send_now=send_now,
                           screen_turn="idle", screen_box="clear").json()
            assert (held["delivered"], held["reason"]) == ("queued", "stopped"), send_now

    waits()
    spawn(db_uri=db_uri, expected_seq=seq)
    waits()
    hook(capability=capability, kind="SessionStart", source="resume")
    waits()
    hook(capability=capability, kind="UserPromptSubmit", prompt="continue", prompt_id="resume-prompt")
    released = release(client=library_api, send_id=answer["send_id"]).json()
    assert (released["delivered"], released["writer_state"]) == ("to_type", "working")


def test_without_send_now_a_writer_that_waits_for_resume_holds_the_send(*, factory_home, library_api, page, writer):
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page)["send_id"]
    set_state(db_uri=factory_home.db_uri, state="failed")
    answer = release(client=library_api, send_id=send_id).json()
    assert (answer["delivered"], answer["reason"]) == ("queued", "stopped")


def test_a_release_reads_only_the_writers_own_idle_screen(*, factory_home, library_api, page, writer):
    """The screen read counts only for the send's own writer's tab, as at the send."""
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page)["send_id"]
    set_state(db_uri=factory_home.db_uri, state="idle", watch_level="agent_list")
    other = release(client=library_api, send_id=send_id, screen_turn="idle", screen_session="other-tab").json()
    assert (other["delivered"], other["reason"]) == ("queued", "no_input_state")


@pytest.mark.parametrize("gone", ["exited", "relaunched-elsewhere"])
def test_a_release_once_the_writers_terminal_is_gone_moves_the_send_to_needs_attention(
    *, factory_home, library_api, page, writer, gone,
):
    """The notes stay with the send, out of the tray, until the user's Retry,
    Resolve or Back to tray."""
    held = _queued(factory_home=factory_home, library_api=library_api, page_id=page)
    send_id = held["send_id"]
    if gone == "exited":
        # Exit 0 is the agent's end.
        exit_writer(db_uri=factory_home.db_uri, seq=writer, exit_code=0)
    else:
        # The session's newest launch is in another Cowork project, so none is left for the send's.
        launch(db_uri=factory_home.db_uri, project="beta")
    answer = release(client=library_api, send_id=send_id).json()
    assert {key: answer[key] for key in ("delivered", "reason", "writer_state", "parts")} == {
        "delivered": "held", "reason": "writer_ended", "writer_state": None, "parts": [],
    }
    assert tray_notes(client=library_api, page_id=page) == []
    stored = _stored(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reason, stored.check_due_at) == ("needs_attention", "writer_ended", None)
    assert [(row["send_id"], row["state"]) for row in sends(client=library_api, page_id=page)] == [
        (send_id, "needs_attention"),
    ]
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (send_id, "needs_attention", "writer_ended", "window")
    again = release(client=library_api, send_id=send_id)
    assert (again.status_code, again.json()["detail"]) == (409, "send_not_queued")


def test_a_release_of_a_send_that_is_not_queued_is_refused(*, factory_home, library_api, page, writer):
    answer = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    assert answer["delivered"] == "to_type"
    refused = release(client=library_api, send_id=answer["send_id"])
    assert (refused.status_code, refused.json()) == (409, {"detail": "send_not_queued"})
    assert refused.headers[ERROR_CODE_HEADER] == "send_not_queued"
    missing = release(client=library_api, send_id="snd_missing")
    assert (missing.status_code, missing.headers[ERROR_CODE_HEADER]) == (404, "not_found")
    assert _stored(factory_home=factory_home, send_id=answer["send_id"]).state == "sending"


def test_the_queue_s_writes_need_the_launch_app_secret(*, factory_home, library_api, page, writer):
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page)["send_id"]
    for response in (
        release(client=library_api, send_id=send_id, headers=WINDOW),
        _edit(client=library_api, send_id=send_id, notes=[], headers=WINDOW),
    ):
        assert (response.status_code, response.json()) == (403, {"detail": "app_secret_required"})
    assert _stored(factory_home=factory_home, send_id=send_id).state == "queued"


def test_a_queued_report_s_hold_reason_changes_a_queued_sends_reason_and_another_reason_returns_it(
    *, factory_home, library_api, page, writer,
):
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page)["send_id"]
    changed = _report(client=library_api, send_id=send_id, body={"result": "queued", "reason": "unsent_text"})
    assert (changed.status_code, changed.json()["state"], changed.json()["reason"]) == (200, "queued", "unsent_text")
    same = _report(client=library_api, send_id=send_id, body={"result": "queued", "reason": "unsent_text"})
    assert same.json()["state"] == "queued"
    assert tray_events(db_uri=factory_home.db_uri)[1:] == [(send_id, "queued", "unsent_text", "window")]
    stored = _stored(factory_home=factory_home, send_id=send_id)
    assert (stored.delivery_result, stored.delivery_reason) == (None, None)

    returned = _report(client=library_api, send_id=send_id, body={"result": "queued", "reason": "open_sends_limit"})
    assert (returned.json()["state"], returned.json()["reason"], returned.json()["closed"]) == (
        "returned", "open_sends_limit", True,
    )
    assert len(tray_notes(client=library_api, page_id=page)) == 1


def test_a_queued_report_of_stopped_holds_a_sending_send_and_changes_a_queued_sends_reason(
    *, factory_home, library_api, page, writer,
):
    """Desktop main reports ``stopped`` for a new send that joins its queue
    behind a send the sidecar holds as ``stopped``: a hold, never a return."""
    sending = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    assert sending["delivered"] == "to_type"
    held = _report(client=library_api, send_id=sending["send_id"], body={"result": "queued", "reason": "stopped"})
    assert (held.status_code, held.json()["state"], held.json()["reason"]) == (200, "queued", "stopped")
    stored = _stored(factory_home=factory_home, send_id=sending["send_id"])
    assert (stored.delivery_result, stored.delivery_reason) == (None, None)
    assert tray_notes(client=library_api, page_id=page) == []

    queued_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page)["send_id"]
    assert _stored(factory_home=factory_home, send_id=queued_id).reason == "needs_you"
    changed = _report(client=library_api, send_id=queued_id, body={"result": "queued", "reason": "stopped"})
    assert (changed.status_code, changed.json()["state"], changed.json()["reason"]) == (200, "queued", "stopped")
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (queued_id, "queued", "stopped", "window")
    assert tray_notes(client=library_api, page_id=page) == []


@pytest.mark.parametrize("reason", ["input_not_clear", "unsent_text", "not_delivered"])
def test_a_queued_report_after_keys_returns_a_sending_send_with_its_reason(
    *, factory_home, library_api, page, writer, reason,
):
    """Cowork's typing stopped after its first key, so the writer's input may
    hold part of the message: the send comes back rather than wait."""
    answer = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    assert answer["delivered"] == "to_type"
    body = {"result": "queued", "reason": reason, "after_keys": True}
    report = _report(client=library_api, send_id=answer["send_id"], body=body)
    assert (report.status_code, report.json()["state"], report.json()["reason"]) == (200, "returned", reason)
    assert len(tray_notes(client=library_api, page_id=page)) == 1
    stored = _stored(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.delivery_result, stored.delivery_reason) == ("queued", reason)
    # The same report again answers the send as it stands.
    again = _report(client=library_api, send_id=answer["send_id"], body=body)
    assert (again.status_code, again.json()["state"], again.json()["reason"]) == (200, "returned", reason)


def test_a_queued_report_after_keys_returns_a_queued_send(*, factory_home, library_api, page, writer):
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page)["send_id"]
    body = {"result": "queued", "reason": "input_not_clear", "after_keys": True}
    report = _report(client=library_api, send_id=send_id, body=body)
    assert (report.json()["state"], report.json()["reason"], report.json()["closed"]) == (
        "returned", "input_not_clear", True,
    )
    assert len(tray_notes(client=library_api, page_id=page)) == 1


def test_after_keys_comes_only_with_a_queued_report(*, factory_home, library_api, page, writer):
    answer = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    for body in ({**written(), "after_keys": True}, {"result": "tab_gone", "after_keys": True}):
        refused = _report(client=library_api, send_id=answer["send_id"], body=body)
        assert (refused.status_code, refused.json()) == (422, {"detail": "invalid_argument"}), body
        assert refused.headers[ERROR_CODE_HEADER] == "invalid_argument"
    assert _stored(factory_home=factory_home, send_id=answer["send_id"]).state == "sending"


def test_a_send_desktop_main_held_waits_until_a_release_moves_it_to_typing(
    *, factory_home, library_api, page, writer,
):
    """A ``sending`` send desktop main held before its first key keeps no
    delivery result, so the written report after its release is taken."""
    send_id = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()[
        "send_id"
    ]
    _report(client=library_api, send_id=send_id, body={"result": "queued", "reason": "unsent_text"})
    assert release(client=library_api, send_id=send_id).json()["delivered"] == "to_type"
    report = _report(client=library_api, send_id=send_id, body=written())
    assert (report.status_code, report.json()["state"]) == (200, "typed")
    assert [event[1] for event in tray_events(db_uri=factory_home.db_uri)] == ["sending", "queued", "sending", "typed"]


def test_a_queued_report_on_a_send_a_prompt_already_holds_is_recorded_and_queues_nothing(
    *, factory_home, library_api, page,
):
    seq = ready_writer(db_uri=factory_home.db_uri)
    capability = hook_capability(db_uri=factory_home.db_uri, seq=seq)
    hook(capability=capability, kind="SessionStart", source="startup")
    answer = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    prompt = "".join(part["text"] for part in answer["parts"])
    hook(capability=capability, kind="UserPromptSubmit", prompt=prompt, prompt_id="p-1")
    assert _stored(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
    report = _report(client=library_api, send_id=answer["send_id"], body={"result": "queued", "reason": "unsent_text"})
    assert (report.status_code, report.json()["state"]) == (200, "read")
    assert _stored(factory_home=factory_home, send_id=answer["send_id"]).delivery_result == "queued"


def test_a_tab_gone_report_moves_a_queued_send_to_needs_attention(*, factory_home, library_api, page, writer):
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page)["send_id"]
    gone = _report(client=library_api, send_id=send_id, body={"result": "tab_gone"})
    assert (gone.json()["state"], gone.json()["reason"], gone.json()["closed"]) == (
        "needs_attention", "writer_ended", False,
    )
    assert tray_notes(client=library_api, page_id=page) == []


@pytest.mark.parametrize("reason", ["removed_by_user", "restarted", "switched_accounts"])
def test_removed_returns_a_queued_send_for_good_with_its_reason(*, factory_home, library_api, page, writer, reason):
    held = _queued(factory_home=factory_home, library_api=library_api, page_id=page, notes=2)
    send_id = held["send_id"]
    removed = _report(client=library_api, send_id=send_id, body={"result": "removed", "reason": reason})
    assert removed.status_code == 200, removed.text
    assert (removed.json()["state"], removed.json()["reason"], removed.json()["closed"], removed.json()["notes"]) == (
        "returned", reason, True, [],
    )
    assert len(tray_notes(client=library_api, page_id=page)) == 2
    events_after = tray_events(db_uri=factory_home.db_uri)
    assert events_after[-1] == (send_id, "returned", reason, "window")
    # The same report again, or any other, answers the closed send as it stands.
    for body in ({"result": "removed", "reason": reason}, {"result": "removed", "reason": "restarted"},
                 {"result": "tab_gone"}):
        again = _report(client=library_api, send_id=send_id, body=body)
        assert (again.status_code, again.json()["state"], again.json()["reason"]) == (200, "returned", reason)
    assert tray_events(db_uri=factory_home.db_uri) == events_after
    assert sends(client=library_api, page_id=page, open=False) == []


def test_removed_on_a_send_that_is_not_queued_is_refused(*, factory_home, library_api, page, writer):
    answer = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    refused = _report(client=library_api, send_id=answer["send_id"], body={"result": "removed",
                                                                          "reason": "removed_by_user"})
    assert (refused.status_code, refused.json()["detail"]) == (409, "delivery_conflict")
    assert refused.headers[ERROR_CODE_HEADER] == "delivery_conflict"
    assert _stored(factory_home=factory_home, send_id=answer["send_id"]).state == "sending"


@pytest.mark.parametrize("evidence", [None, "restored", "stopped", "fresh"])
def test_a_take_back_report_on_a_queued_send_answers_it_as_it_stands(
    *, factory_home, library_api, page, writer, evidence,
):
    """A queued send typed nothing, so no key or draw took its message back."""
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page)["send_id"]
    body = {"result": "taken_back", "at": datetime.now(UTC).isoformat()}
    if evidence is not None:
        body["evidence"] = evidence
    report = _report(client=library_api, send_id=send_id, body=body)
    assert (report.status_code, report.json()["state"], report.json()["reason"]) == (200, "queued", "needs_you")
    assert tray_events(db_uri=factory_home.db_uri) == [(send_id, "queued", "needs_you", "window")]


@pytest.mark.parametrize("result", ["hooks_running", "hooks_done"])
def test_a_hooks_row_report_on_a_queued_send_records_nothing(*, factory_home, library_api, page, writer, result):
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page)["send_id"]
    report = _report(client=library_api, send_id=send_id, body={"result": result, "at": datetime.now(UTC).isoformat()})
    assert (report.status_code, report.json()["state"]) == (200, "queued")
    stored = _stored(factory_home=factory_home, send_id=send_id)
    assert (stored.hooks_running_at, stored.hooks_done_at) == (None, None)


def test_the_notes_edit_rebuilds_a_queued_sends_message_and_the_tray_keeps_the_new_words(
    *, factory_home, library_api, page, writer,
):
    held = _queued(factory_home=factory_home, library_api=library_api, page_id=page, notes=2)
    send_id = held["send_id"]
    [first, second] = sends(client=library_api, page_id=page)[0]["notes"]
    edited = _edit(client=library_api, send_id=send_id, notes=[
        {"note_id": first["note_id"], "note": "Only on Mondays after the update?"},
        # Words of white space alone make a highlight, as a new note's do.
        {"note_id": second["note_id"], "note": "   "},
    ])
    assert edited.status_code == 200, edited.text
    row = edited.json()
    assert (row["state"], row["reason"]) == ("queued", "needs_you")
    assert [(note["note_id"], note["note"], note["line"]) for note in row["notes"]] == [
        (first["note_id"], "Only on Mondays after the update?", 3), (second["note_id"], None, 3),
    ]
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (send_id, "queued", "needs_you", "window")

    set_state(db_uri=factory_home.db_uri, state="idle")
    typed = release(client=library_api, send_id=send_id).json()
    text = "".join(part["text"] for part in typed["parts"])
    assert "Only on Mondays after the update?" in text and "Note 0" not in text and "Note 1" not in text
    # The passages stay as the reader resolved them.
    assert [part for part in typed["parts"] if part["kind"] == "pasted"] == [
        part for part in held["parts"] if part["kind"] == "pasted"
    ]
    stored = _stored(factory_home=factory_home, send_id=send_id)
    # The spans are the rebuilt message's, so each one still covers its own text.
    with read_transaction(db_uri=factory_home.db_uri) as session:
        page_row = session.get(LibraryPageRow, page)
        notes = {row.note_id: row for row in session.exec(select(LibraryTrayNoteRow)).all()}
    rebuilt = tray._message(send_id=send_id, page=page_row, notes=[
        TrayMessageNote(anchor=Anchor.model_validate(notes[note["note_id"]].anchor), note=words, line=3, number=number)
        for number, (note, words) in enumerate(((first, "Only on Mondays after the update?"), (second, None)), start=1)
    ])
    assert stored.spans == [span.model_dump() for span in rebuilt.spans]
    assert stored.parts == [part.model_dump() for part in rebuilt.parts]
    message = "".join(part["text"] for part in stored.parts)
    typed = [message[span["start"]:span["end"]] for span in stored.spans if span["origin"] == "typed"]
    assert typed == ["Only on Mondays after the update?"]
    assert [span["origin"] for span in stored.spans] == ["tray_fence", "typed", "tray_fence"]

    # The typing fails, so its notes come back to the tray.
    returned = _report(client=library_api, send_id=send_id, body={"result": "queued", "reason": "not_delivered"})
    assert (returned.status_code, returned.json()["state"]) == (200, "returned"), returned.text
    assert _tray_words(client=library_api, page_id=page) == ["Only on Mondays after the update?", None]


def test_a_notes_edit_that_changes_no_words_answers_the_send_as_it_stands(*, factory_home, library_api, page, writer):
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page)["send_id"]
    [note] = sends(client=library_api, page_id=page)[0]["notes"]
    parts = _stored(factory_home=factory_home, send_id=send_id).parts
    same = _edit(client=library_api, send_id=send_id, notes=[{"note_id": note["note_id"], "note": note["note"]}])
    assert (same.status_code, same.json()["notes"][0]["note"]) == (200, note["note"])
    assert _stored(factory_home=factory_home, send_id=send_id).parts == parts
    assert tray_events(db_uri=factory_home.db_uri) == [(send_id, "queued", "needs_you", "window")]


def test_the_notes_edit_refuses_a_send_that_is_not_queued_and_a_note_it_does_not_carry(
    *, factory_home, library_api, page, writer,
):
    held = _queued(factory_home=factory_home, library_api=library_api, page_id=page)
    [note] = sends(client=library_api, page_id=page)[0]["notes"]
    in_tray = add_note(client=library_api, page_id=page, quote="The cause is the NTP poll.")
    for notes in (
        [{"note_id": in_tray["note_id"], "note": "Mine"}],
        [{"note_id": "tn_missing", "note": "Mine"}],
        [{"note_id": note["note_id"], "note": "One"}, {"note_id": note["note_id"], "note": "Two"}],
        [{"note_id": note["note_id"], "note": "Mine", "anchor": {}}],
        # Words that aren't text can't be typed.
        [{"note_id": note["note_id"], "note": "\ud800"}],
    ):
        refused = _edit(client=library_api, send_id=held["send_id"], notes=notes)
        assert (refused.status_code, refused.json()) == (422, {"detail": "invalid_argument"}), notes
        assert refused.headers[ERROR_CODE_HEADER] == "invalid_argument"
    with read_transaction(db_uri=factory_home.db_uri) as session:
        assert session.get(LibraryTrayNoteRow, note["note_id"]).note == "Note 0"

    set_state(db_uri=factory_home.db_uri, state="idle")
    sending = send(client=library_api, page_id=page, notes=[in_tray]).json()
    refused = _edit(client=library_api, send_id=sending["send_id"], notes=[
        {"note_id": in_tray["note_id"], "note": "Mine"},
    ])
    assert (refused.status_code, refused.json()) == (409, {"detail": "send_not_queued"})
    missing = _edit(client=library_api, send_id="snd_missing", notes=[])
    assert missing.status_code == 404


@pytest.mark.parametrize("route", ["resolve", "take_back"])
def test_resolve_and_back_to_tray_refuse_a_queued_send(*, factory_home, library_api, page, writer, route):
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page)["send_id"]
    path = FACTORY_TRAY_RESOLVE_PATH if route == "resolve" else FACTORY_TRAY_TAKE_BACK_PATH
    refused = library_api.post(path.replace("{send_id}", send_id), headers=WINDOW)
    assert (refused.status_code, refused.json()) == (409, {"detail": "send_queued"})
    assert refused.headers[ERROR_CODE_HEADER] == "send_queued"
    assert _stored(factory_home=factory_home, send_id=send_id).state == "queued"


def _stop_tab(*, factory_home) -> None:
    """Cowork's Stop left the writer's tab stopped."""
    with write_transaction(db_uri=factory_home.db_uri) as session:
        tab = session.get(FactoryHostedTab, WRITER)
        tab.state = "stopped"
        session.add(tab)


@pytest.mark.parametrize("send_state", ["queued", "sending"])
@pytest.mark.parametrize("writer_at_quit", ["idle", "in_a_turn", "stopped"])
def test_every_quit_moves_a_queued_send_to_needs_attention_and_returns_an_unwritten_one_with_restarted(
    *, factory_home, library_api, page, writer_at_quit, send_state,
):
    """A queued send's writer ends with the quit, so it needs attention. One a
    release moved to ``sending`` when the quit came before desktop main
    reported its typing comes back at once."""
    seq = ready_writer(db_uri=factory_home.db_uri)
    if writer_at_quit == "in_a_turn":
        capability = hook_capability(db_uri=factory_home.db_uri, seq=seq)
        hook(capability=capability, kind="SessionStart", source="startup")
        hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    held = _queued(factory_home=factory_home, library_api=library_api, page_id=page)
    if send_state == "sending":
        set_state(db_uri=factory_home.db_uri, state="working" if writer_at_quit == "in_a_turn" else "idle")
        assert release(client=library_api, send_id=held["send_id"]).json()["delivered"] == "to_type"
        assert _stored(factory_home=factory_home, send_id=held["send_id"]).state == "sending"
    if writer_at_quit == "stopped":
        _stop_tab(factory_home=factory_home)
    record_exit(db_uri=factory_home.db_uri, session_id=WRITER, exited=HostedTabExit(quitting=True, pid=4242))
    stored = _stored(factory_home=factory_home, send_id=held["send_id"])
    if send_state == "queued":
        assert (stored.state, stored.reason) == ("needs_attention", "writer_ended")
        assert tray_notes(client=library_api, page_id=page) == []
        assert tray_events(db_uri=factory_home.db_uri)[-1] == (
            held["send_id"], "needs_attention", "writer_ended", "sidecar",
        )
        return
    assert (stored.state, stored.reason) == ("returned", "restarted")
    assert len(tray_notes(client=library_api, page_id=page)) == 1
    assert sends(client=library_api, page_id=page) == []
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (held["send_id"], "returned", "restarted", "sidecar")


def test_an_exit_resume_can_continue_keeps_the_queued_send(*, factory_home, library_api, page, writer):
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page)["send_id"]
    record_exit(db_uri=factory_home.db_uri, session_id=WRITER, exited=HostedTabExit(
        quitting=False, pid=4242, exit_code=1,
    ))
    assert _stored(factory_home=factory_home, send_id=send_id).state == "queued"
    assert tray_notes(client=library_api, page_id=page) == []


@pytest.mark.parametrize("opened_by", ["the launch", "desktop main in its place"])
@pytest.mark.parametrize("stopped_by", ["start", "the user"])
def test_a_codex_trust_steps_stop_keeps_the_queued_send_for_the_agent_its_start_runs(
    *, factory_home, library_api, page, opened_by, stopped_by,
):
    """Desktop main stops the trust step for its Start as it does at a quit, and the user may quit Codex there."""
    db_uri = factory_home.db_uri
    seq = launch(db_uri=db_uri, harness="codex_tab", trust_step=opened_by == "the launch")
    spawn(db_uri=db_uri, expected_seq=seq, trust_step=True)
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page, state="waiting_on_trust")["send_id"]
    assert release(client=library_api, send_id=send_id).json()["reason"] == "needs_you"
    record_exit(db_uri=db_uri, session_id=WRITER, exited=HostedTabExit(
        quitting=stopped_by == "start", pid=4242, exit_code=None if stopped_by == "start" else 0,
    ))
    assert _stored(factory_home=factory_home, send_id=send_id).state == "queued"
    if stopped_by == "the user":
        assert release(client=library_api, send_id=send_id).json()["reason"] == "stopped"
    seq = launch(db_uri=db_uri, harness="codex_tab", relaunch="start_again")
    spawn(db_uri=db_uri, expected_seq=seq)
    set_state(db_uri=db_uri, state="idle")
    assert release(client=library_api, send_id=send_id, screen_turn="idle", screen_box="clear").json()["delivered"] == "to_type"
    assert tray_notes(client=library_api, page_id=page) == []


@pytest.mark.parametrize("row", ["stopped", "plan_review"])
def test_a_trust_steps_stop_keeps_the_queued_send_of_a_stopped_agent_and_of_one_with_an_open_plan(
    *, factory_home, library_api, page, row,
):
    db_uri = factory_home.db_uri
    seq = launch(db_uri=db_uri, harness="codex_tab")
    spawn(db_uri=db_uri, expected_seq=seq)
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page, state="needs_you")["send_id"]
    seq = launch(db_uri=db_uri, harness="codex_tab", relaunch="restore", trust_step=True)
    spawn(db_uri=db_uri, expected_seq=seq, trust_step=True)
    if row == "stopped":
        set_state(db_uri=db_uri, state="stopped")
        with write_transaction(db_uri=db_uri) as session:
            tab = session.get(FactoryHostedTab, WRITER)
            tab.state = "stopped"
            session.add(tab)
    else:
        with write_transaction(db_uri=db_uri) as session:
            session.add(AskRow(
                ask_id="ask-1", kind="plan_review", harness="codex_tab", source="hook", session_id=WRITER,
                user_id=OWNER, project_id=PROJECT, summary="Plan", plan="Write the tests.",
                questions=[], parts=[], changes=[], files=[], answerable_in=["inbox"],
                rules=[], secret=False, messages_unchecked=False, state="open", opened_at=datetime.now(UTC),
            ))
    record_exit(db_uri=db_uri, session_id=WRITER, expected_seq=seq, exited=HostedTabExit(quitting=True, pid=4242))
    assert _stored(factory_home=factory_home, send_id=send_id).state == "queued"


@pytest.mark.parametrize("relaunching", [True, False])
@pytest.mark.parametrize("state", ["waiting_on_trust", "needs_you", "stopped"])
def test_the_end_of_a_process_for_a_relaunch_keeps_the_queued_send_and_a_quit_does_not(
    *, factory_home, library_api, page, writer, state, relaunching,
):
    """Start again at Claude Code's trust prompt and a plan's go both end the process and start another at once."""
    db_uri = factory_home.db_uri
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page, state=state)["send_id"]
    record_exit(db_uri=db_uri, session_id=WRITER, exited=HostedTabExit(quitting=True, relaunching=relaunching, pid=4242))
    stored = _stored(factory_home=factory_home, send_id=send_id)
    if not relaunching:
        assert (stored.state, stored.reason) == ("needs_attention", "writer_ended")
        return
    assert stored.state == "queued"
    seq = launch(db_uri=db_uri, relaunch="start_again")
    spawn(db_uri=db_uri, expected_seq=seq)
    set_state(db_uri=db_uri, state="idle")
    assert release(client=library_api, send_id=send_id, screen_turn="idle", screen_box="clear").json()["delivered"] == "to_type"
    assert tray_notes(client=library_api, page_id=page) == []


@pytest.mark.parametrize("registered", [True, False])
def test_a_send_waits_for_the_resume_of_a_codex_agent_whose_relaunch_failed(*, factory_home, library_api, page, registered):
    """Whether a process registered on the relaunch or none did, its row offers Resume."""
    db_uri = factory_home.db_uri
    ready_writer(db_uri=db_uri, harness="codex_tab")
    record_exit(db_uri=db_uri, session_id=WRITER, exited=HostedTabExit(quitting=True, pid=4242))
    seq = launch(db_uri=db_uri, harness="codex_tab", relaunch="restore")
    if registered:
        spawn(db_uri=db_uri, expected_seq=seq)
    record_exit(db_uri=db_uri, session_id=WRITER, expected_seq=seq, exited=HostedTabExit(
        quitting=False, pid=4242 if registered else None, exit_code=1 if registered else None,
    ))
    answer = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    assert (answer["delivered"], answer["reason"]) == ("queued", "stopped")


@pytest.mark.parametrize("relaunching", [True, False])
def test_a_relaunch_that_started_no_process_keeps_the_queued_send_while_it_can_be_tried_again(
    *, factory_home, library_api, page, writer, relaunching,
):
    """Desktop main closes the launch the sidecar opened for it, with a second receipt."""
    db_uri = factory_home.db_uri
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page, state="needs_you")["send_id"]
    record_exit(db_uri=db_uri, session_id=WRITER, exited=HostedTabExit(quitting=True, relaunching=True, pid=4242))
    seq = launch(db_uri=db_uri, relaunch="resume")
    record_exit(db_uri=db_uri, session_id=WRITER, expected_seq=seq, exited=HostedTabExit(quitting=True, relaunching=relaunching))
    stored = _stored(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reason) == (("queued", "needs_you") if relaunching else ("needs_attention", "writer_ended"))


def _redirects(*, factory_home) -> list[tuple[str, str]]:
    return [
        (intervention.kind, intervention.source)
        for intervention in read_interventions(db_uri=factory_home.db_uri, session_id=WRITER)
        if intervention.kind == "redirect"
    ]


@pytest.mark.parametrize("send_now", [True, False])
def test_send_now_counts_one_redirect_on_the_sends_first_written_report(
    *, factory_home, library_api, page, send_now,
):
    seq = recorded_writer(db_uri=factory_home.db_uri)
    capability = hook_capability(db_uri=factory_home.db_uri, seq=seq)
    start = datetime.now(UTC) - timedelta(seconds=30)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1", received_at=start)
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page, state="starting")["send_id"]
    set_state(db_uri=factory_home.db_uri, state="working")
    assert release(client=library_api, send_id=send_id, send_now=send_now).json()["delivered"] == "to_type"
    entered = start + timedelta(seconds=10)
    body = {**written(entered_at=entered), "send_now": send_now}
    first = _report(client=library_api, send_id=send_id, body=body)
    assert (first.status_code, first.json()["state"]) == (200, "next_step")
    # The same report again, as desktop main repeats it, counts nothing more.
    assert _report(client=library_api, send_id=send_id, body=body).status_code == 200
    assert _redirects(factory_home=factory_home) == ([("redirect", "window")] if send_now else [])


def _turn_index(*, factory_home, prompt_id: str) -> int:
    with read_transaction(db_uri=factory_home.db_uri) as session:
        started = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.kind == "turn.started", FactoryEventRow.prompt_id == prompt_id,
        )).one()
    return started.data["turn_index"]


def _redirect_turns(*, factory_home) -> list[int | None]:
    return [
        intervention.turn_index for intervention in read_interventions(db_uri=factory_home.db_uri, session_id=WRITER)
        if intervention.kind == "redirect"
    ]


def test_send_now_counts_one_redirect_on_a_writer_whose_last_turn_ended(*, factory_home, library_api, page):
    """WaitingOutside: the writer's turn ended and it waits for the user.
    A Send now still counts, on that ended turn."""
    seq = recorded_writer(db_uri=factory_home.db_uri)
    capability = hook_capability(db_uri=factory_home.db_uri, seq=seq)
    start = datetime.now(UTC) - timedelta(seconds=30)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1", received_at=start)
    hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    send_id = _queued(
        factory_home=factory_home, library_api=library_api, page_id=page, state="waiting_outside",
    )["send_id"]
    assert _stored(factory_home=factory_home, send_id=send_id).reason == "no_input_state"
    assert release(client=library_api, send_id=send_id, send_now=True).json()["delivered"] == "to_type"
    body = {**written(entered_at=start + timedelta(seconds=10)), "send_now": True}
    assert _report(client=library_api, send_id=send_id, body=body).status_code == 200
    # The same report again counts nothing more.
    assert _report(client=library_api, send_id=send_id, body=body).status_code == 200
    assert _redirect_turns(factory_home=factory_home) == [_turn_index(factory_home=factory_home, prompt_id="p-1")]
    assert _redirects(factory_home=factory_home) == [("redirect", "window")]


def test_send_now_before_the_writers_first_turn_counts_on_no_turn(*, factory_home, library_api, page):
    recorded_writer(db_uri=factory_home.db_uri)
    answer = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    body = {**written(), "send_now": True}
    assert _report(client=library_api, send_id=answer["send_id"], body=body).status_code == 200
    assert _redirect_turns(factory_home=factory_home) == [None]


def test_without_a_session_record_a_send_now_counts_nothing(*, factory_home, library_api, page, writer):
    answer = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    assert _report(client=library_api, send_id=answer["send_id"], body={**written(), "send_now": True}).status_code == 200
    assert _redirects(factory_home=factory_home) == []


def test_a_send_now_count_that_fails_leaves_the_written_report(*, factory_home, library_api, page, monkeypatch, caplog):
    from cowork.factory import tray

    def failing(**_kwargs):
        raise RuntimeError("store busy")

    monkeypatch.setattr(tray, "record_send_now", failing)
    seq = recorded_writer(db_uri=factory_home.db_uri)
    capability = hook_capability(db_uri=factory_home.db_uri, seq=seq)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    answer = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    report = _report(client=library_api, send_id=answer["send_id"], body={**written(), "send_now": True})
    assert (report.status_code, report.json()["state"]) == (200, "next_step")
    assert any(getattr(record, "event", None) == "factory_send_now_count_failed" for record in caplog.records)


def _release_path(*, send_id: str) -> str:
    return FACTORY_TRAY_RELEASE_PATH.replace("{send_id}", send_id)


@pytest.mark.parametrize("exit_code", [1, None])
def test_a_release_after_an_exit_resume_can_continue_keeps_the_send_for_the_resume(
    *, factory_home, library_api, page, writer, exit_code,
):
    """The writer's process ends alone with a code other than 0, or none: its
    tab closes and its launch is no longer open, but it is Failed with Resume
    offered, so the send waits for the Resume rather than come back."""
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page)["send_id"]
    exit_writer(db_uri=factory_home.db_uri, seq=writer, exit_code=exit_code)
    for send_now in (False, True):
        answer = release(client=library_api, send_id=send_id, send_now=send_now).json()
        assert (answer["delivered"], answer["reason"], answer["writer_state"]) == ("queued", "stopped", None)
    stored = _stored(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reason) == ("queued", "stopped")
    assert tray_notes(client=library_api, page_id=page) == []
    # A new send to the same writer joins the wait.
    later = send(client=library_api, page_id=page, notes=[
        add_note(client=library_api, page_id=page, quote="The cause is the NTP poll."),
    ]).json()
    assert (later["delivered"], later["reason"]) == ("queued", "stopped")


def test_a_release_after_an_exit_before_any_hook_moves_the_send_to_needs_attention(*, factory_home, library_api, page):
    """The writer's row is Failed with Open terminal, not Resume, so the send
    needs attention rather than wait for a Resume nobody offers."""
    spawn(db_uri=factory_home.db_uri, expected_seq=launch(db_uri=factory_home.db_uri))
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page, state="starting")["send_id"]
    exit_before_any_hook(db_uri=factory_home.db_uri)
    answer = release(client=library_api, send_id=send_id).json()
    assert (answer["delivered"], answer["reason"]) == ("held", "writer_ended")
    stored = _stored(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reason) == ("needs_attention", "writer_ended")


def test_a_release_after_end_agent_moves_the_send_to_needs_attention(*, factory_home, library_api, page, writer):
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page)["send_id"]
    exit_writer(db_uri=factory_home.db_uri, seq=writer, exit_code=1)
    append_event(db_uri=factory_home.db_uri, event=events.SessionEnded(
        user_id=OWNER, project_id=PROJECT, session_id=WRITER, work_item_id="wi_12", harness="claude_code",
        source="launcher", data=events.ReasonData(reason=events.END_AGENT_REASON),
    ))
    answer = release(client=library_api, send_id=send_id).json()
    assert (answer["delivered"], answer["reason"]) == ("held", "writer_ended")
    assert _stored(factory_home=factory_home, send_id=send_id).state == "needs_attention"


def _projection(*, factory_home) -> SessionProjection:
    with read_transaction(db_uri=factory_home.db_uri) as session:
        return SessionProjection.model_validate(session.get(FactorySessionRow, WRITER).projection)


@pytest.mark.parametrize(("prompt", "state"), [
    ("workspace_trust", "waiting_on_trust"), ("server_managed_settings", "waiting_on_approval"),
    ("first_run_setup", "waiting_on_setup"),
])
def test_a_trust_or_approval_dialog_the_agent_list_found_holds_a_send_now(
    *, factory_home, library_api, page, prompt, state,
):
    """The agent list alone opens the trust and approval states, below full
    watch, and Cowork never types into their dialog."""
    seq = launch(db_uri=factory_home.db_uri)
    spawn(db_uri=factory_home.db_uri, expected_seq=seq)
    append_event(db_uri=factory_home.db_uri, event=events.SessionTrustPending(
        user_id=OWNER, project_id=PROJECT, work_item_id="wi_12", session_id=WRITER, harness="claude_code",
        source="agent_view", data=events.SessionTrustPendingData(prompt=prompt),
    ))
    shown = _projection(factory_home=factory_home)
    assert (shown.state, shown.watch_level) == (state, "agent_list")
    answer = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    assert (answer["delivered"], answer["reason"]) == ("queued", "needs_you")
    again = release(client=library_api, send_id=answer["send_id"], send_now=True).json()
    assert (again["delivered"], again["reason"]) == ("queued", "needs_you")
    assert _stored(factory_home=factory_home, send_id=answer["send_id"]).state == "queued"


def test_a_permission_dialog_open_across_a_sidecar_restart_holds_a_send_now(*, factory_home, library_api, page):
    """A restart drops the writer's watch below full and keeps the ask the
    dialog opened, so even an idle screen read holds the send."""
    seq = ready_writer(db_uri=factory_home.db_uri)
    capability = hook_capability(db_uri=factory_home.db_uri, seq=seq)
    hook(capability=capability, kind="SessionStart", source="startup")
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    hook(capability=capability, kind="PermissionRequest", prompt_id="p-1", tool_name="Bash",
         tool_input={"command": "make test"})
    held = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    assert (held["delivered"], held["reason"]) == ("queued", "needs_you")
    append_event(db_uri=factory_home.db_uri, event=events.AdapterDegraded(
        user_id=OWNER, project_id=PROJECT, work_item_id="wi_12", session_id=WRITER, harness="claude_code",
        source="sidecar", data=events.AdapterDegradedData(reason="sidecar_restarted"),
    ))
    shown = _projection(factory_home=factory_home)
    assert (shown.state, shown.watch_level, shown.watch_cause, bool(shown.blocking_asks)) == (
        "needs_you", "agent_list", "sidecar_restarted", True,
    )
    answer = release(client=library_api, send_id=held["send_id"], send_now=True, screen_turn="idle").json()
    assert (answer["delivered"], answer["reason"]) == ("queued", "needs_you")


def test_a_hold_report_of_no_input_state_keeps_the_hold_desktop_main_found(*, factory_home, library_api, page, writer):
    """Desktop main's own ``no_input_state``, from the agent list's read,
    says less than its own holds of the tab, so it leaves them; its report
    of a dialog or a wait for Resume replaces them."""
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page)["send_id"]
    held = _report(client=library_api, send_id=send_id, body={"result": "queued", "reason": "unsent_text"})
    assert held.json()["reason"] == "unsent_text"
    report = _report(client=library_api, send_id=send_id, body={"result": "queued", "reason": "no_input_state"})
    assert report.json()["reason"] == "unsent_text"
    paused = _report(client=library_api, send_id=send_id, body={"result": "queued", "reason": "writer_paused"})
    assert paused.json()["reason"] == "writer_paused"
    for reason in ("stopped", "needs_you", "no_input_state"):
        answered = _report(client=library_api, send_id=send_id, body={"result": "queued", "reason": reason})
        assert answered.json()["reason"] == reason
    # A report of desktop main's own hold over a sidecar hold sets it.
    cleared = _report(client=library_api, send_id=send_id, body={"result": "queued", "reason": "input_not_clear"})
    assert cleared.json()["reason"] == "input_not_clear"


@pytest.mark.parametrize("found", ["unsent_text", "input_not_clear", "writer_paused"])
def test_a_releases_hold_replaces_the_hold_desktop_main_found(*, factory_home, library_api, page, writer, found):
    """Desktop main posts a release only once its own checks of the tab
    pass, so the writer's hold replaces the reason those checks left, and
    Send now then types through ``no_input_state``."""
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page)["send_id"]
    held = _report(client=library_api, send_id=send_id, body={"result": "queued", "reason": found})
    assert held.json()["reason"] == found
    # The writer's turn ended with a background task still running.
    set_state(db_uri=factory_home.db_uri, state="waiting_outside")
    answer = release(client=library_api, send_id=send_id).json()
    assert (answer["delivered"], answer["reason"]) == ("queued", "no_input_state")
    assert _stored(factory_home=factory_home, send_id=send_id).reason == "no_input_state"
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (send_id, "queued", "no_input_state", "window")
    sent = release(client=library_api, send_id=send_id, send_now=True).json()
    assert (sent["delivered"], sent["writer_state"], sent["reason"]) == ("to_type", "working", None)


def test_a_sending_send_desktop_main_holds_takes_its_hold_whatever_it_is(*, factory_home, library_api, page, writer):
    """A release cleared the send's reason, so desktop main's hold report sets it."""
    answer = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    body = {"result": "queued", "reason": "no_input_state"}
    report = _report(client=library_api, send_id=answer["send_id"], body=body)
    assert (report.json()["state"], report.json()["reason"]) == ("queued", "no_input_state")


def _attempt(digit: str) -> str:
    return "ra_" + digit * 32


def _release_with(*, client, send_id: str, attempt_id: str | None, send_now: bool = False):
    body: dict = {"send_now": send_now}
    if attempt_id is not None:
        body["attempt_id"] = attempt_id
    return client.post(_release_path(send_id=send_id), json=body, headers=MAIN)


def test_a_release_whose_answer_was_lost_answers_to_type_again_for_the_same_attempt(
    *, factory_home, library_api, page, writer,
):
    held = _queued(factory_home=factory_home, library_api=library_api, page_id=page)
    send_id = held["send_id"]
    set_state(db_uri=factory_home.db_uri, state="working")
    first = _release_with(client=library_api, send_id=send_id, attempt_id=_attempt("a")).json()
    assert (first["delivered"], first["writer_state"]) == ("to_type", "working")
    moved = _stored(factory_home=factory_home, send_id=send_id)
    assert (moved.state, moved.release_attempt_id) == ("sending", _attempt("a"))
    events_after = tray_events(db_uri=factory_home.db_uri)
    # A dialog opened meanwhile: the writer takes no text, so the repeat answers the stored state.
    set_state(db_uri=factory_home.db_uri, state="needs_you")
    repeat = _release_with(client=library_api, send_id=send_id, attempt_id=_attempt("a"))
    assert repeat.status_code == 200, repeat.text
    assert {key: repeat.json()[key] for key in ("delivered", "writer_state", "parts", "reason")} == {
        "delivered": "to_type", "writer_state": "working", "parts": held["parts"], "reason": None,
    }
    # The writer went idle meanwhile: the repeat answers its state now, and starts no new clock.
    set_state(db_uri=factory_home.db_uri, state="idle")
    repeat = _release_with(client=library_api, send_id=send_id, attempt_id=_attempt("a"))
    assert repeat.status_code == 200, repeat.text
    assert {key: repeat.json()[key] for key in ("delivered", "writer_state", "parts", "reason")} == {
        "delivered": "to_type", "writer_state": "idle", "parts": held["parts"], "reason": None,
    }
    stored = _stored(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.writer_state, stored.updated_at) == ("sending", "idle", moved.updated_at)
    assert tray_events(db_uri=factory_home.db_uri) == events_after
    for attempt_id in (_attempt("b"), None):
        refused = _release_with(client=library_api, send_id=send_id, attempt_id=attempt_id)
        assert (refused.status_code, refused.json()) == (409, {"detail": "send_not_queued"}), attempt_id
    # The typed label follows the state the writer had when Cowork typed. Once desktop main
    # reported the typing, the same attempt is refused too.
    assert _report(client=library_api, send_id=send_id, body=written()).json()["state"] == "typed"
    late = _release_with(client=library_api, send_id=send_id, attempt_id=_attempt("a"))
    assert (late.status_code, late.json()) == (409, {"detail": "send_not_queued"})


def test_a_held_attempt_releases_again_as_a_queued_send(*, factory_home, library_api, page, writer):
    """Desktop main held the released send before its first key, so the
    attempt's repeat is a release of a queued send like any other."""
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page)["send_id"]
    set_state(db_uri=factory_home.db_uri, state="idle")
    assert _release_with(client=library_api, send_id=send_id, attempt_id=_attempt("c")).json()["delivered"] == "to_type"
    _report(client=library_api, send_id=send_id, body={"result": "queued", "reason": "input_not_clear"})
    set_state(db_uri=factory_home.db_uri, state="needs_you")
    answer = _release_with(client=library_api, send_id=send_id, attempt_id=_attempt("c")).json()
    assert (answer["delivered"], answer["reason"]) == ("queued", "needs_you")


@pytest.mark.parametrize("attempt_id", ["ra_1", "ra_" + "A" * 32, "rb_" + "0" * 32, ""])
def test_a_release_attempt_id_desktop_main_couldnt_make_is_refused(
    *, factory_home, library_api, page, writer, attempt_id,
):
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page)["send_id"]
    refused = _release_with(client=library_api, send_id=send_id, attempt_id=attempt_id)
    assert (refused.status_code, refused.json()) == (422, {"detail": "invalid_argument"})


@pytest.mark.parametrize("send_id", [
    "snd_" + "0" * 31,
    "snd_" + "A" * 32,
    "snd_0x" + "0" * 30,
    "snd_" + "0" * 31 + " ",
    "SND_" + "0" * 32,
    "0" * 32,
])
def test_a_send_id_that_isnt_one_the_sidecar_wrote_is_not_found(*, factory_home, library_api, page, writer, send_id):
    """The release and the notes edit read a send only by the id rebuilt from its number."""
    for response in (
        library_api.post(_release_path(send_id=send_id), json={}, headers=MAIN),
        _edit(client=library_api, send_id=send_id, notes=[]),
    ):
        assert (response.status_code, response.json()) == (404, {"detail": "not_found"})
        assert response.headers[ERROR_CODE_HEADER] == "not_found"


def test_a_written_send_id_is_its_own_key():
    for _ in range(50):
        send_id = f"snd_{uuid4().hex}"
        assert tray.send_key(send_id) == send_id
    assert tray.send_key("snd_1/../snd_2") is None


@pytest.mark.parametrize(("answer", "send_now", "outcome"), [
    ("idle", False, ("to_type", "idle", None)),
    ("idle", True, ("to_type", "idle", None)),
    ("working", False, ("to_type", "working", None)),
    ("working", True, ("to_type", "working", None)),
    ("no_input_state", False, ("queued", None, "no_input_state")),
    ("no_input_state", True, ("to_type", "working", None)),
    ("needs_you", False, ("queued", None, "needs_you")),
    ("needs_you", True, ("queued", None, "needs_you")),
    ("stopped", False, ("queued", None, "stopped")),
    ("stopped", True, ("queued", None, "stopped")),
    ("tab_gone", False, ("held", None, None)),
    ("tab_gone", True, ("held", None, None)),
])
def test_one_rule_says_what_each_writer_answer_does_to_a_queued_send(*, answer, send_now, outcome):
    """A tray send and a text send from Chat or the coordinator's panel both follow ``queue_outcome``."""
    found = tray.queue_outcome(answer=answer, send_now=send_now)
    assert (found.delivered, found.writer_state, found.reason) == outcome
