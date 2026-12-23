"""A tray send that stalls after it left the tray reads Needs attention, one
whose reading turn stopped with no answer reads Finished without answering,
and the user's Retry or Ask again types either again under the same send id.
The timed checks run on a clock each test passes in (``settle_due_sends``)."""

from datetime import UTC, datetime, timedelta

import pytest
from sqlmodel import select

from cowork.factory import events, tray_joins
from cowork.factory.contract import (
    FACTORY_TRAY_DELIVERY_PATH,
    FACTORY_TRAY_RESOLVE_PATH,
    FACTORY_TRAY_RETRY_PATH,
    FACTORY_TRAY_SENDS_PATH,
    FACTORY_TRAY_TAKE_BACK_PATH,
    STOP_NOW_PATH,
    STOP_OBSERVATION_PATH,
    TRAY_QUEUED_CHECK_SECONDS,
    TRAY_SUBMIT_CHECK_SECONDS,
    HostedTabExit,
)
from cowork.factory.event_stream import append_event
from cowork.factory.hosted_tabs import record_exit, set_visibility
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactoryEventRow, LibraryTraySendRow
from cowork.factory.session_end import end_session
from cowork.factory.tray_checks import settle_due_sends
from cowork.factory.write_path import read_transaction
from tests.factory.tray_setup import (
    MAIN,
    OWNER,
    PROJECT,
    WINDOW,
    WRITER,
    add_note,
    hook,
    hook_capability,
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

SUBMIT = timedelta(seconds=TRAY_SUBMIT_CHECK_SECONDS)
QUEUED = timedelta(seconds=TRAY_QUEUED_CHECK_SECONDS)
OTHER = "0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d"


@pytest.fixture
def writer(*, factory_home, library_api, handoff_held):
    """The writer's page and its first turn's end: the writer is idle, its hooks reach the sidecar."""
    run_factory_migrations(db_uri=factory_home.db_uri)
    page_id = write(db_uri=factory_home.db_uri).page_id
    seq = ready_writer(db_uri=factory_home.db_uri)
    capability = hook_capability(db_uri=factory_home.db_uri, seq=seq)
    hook(capability=capability, kind="SessionStart", source="startup")
    hook(capability=capability, kind="UserPromptSubmit", prompt="Write the clock report.", prompt_id="p-0")
    hook(capability=capability, kind="Stop", last_assistant_message="Saved it.")
    set_state(db_uri=factory_home.db_uri, state="idle")
    return page_id, capability


def _delivery(*, send_id: str) -> str:
    return FACTORY_TRAY_DELIVERY_PATH.replace("{send_id}", send_id)


def _retry(*, library_api, send_id: str, attempt: str, headers=MAIN):
    return library_api.post(FACTORY_TRAY_RETRY_PATH.replace("{send_id}", send_id), json={"attempt_id": attempt},
                            headers=headers)


def _stored(*, factory_home, send_id: str) -> LibraryTraySendRow:
    with read_transaction(db_uri=factory_home.db_uri) as session:
        return session.get(LibraryTraySendRow, send_id)


def _state(*, factory_home, send_id: str) -> tuple[str, str | None]:
    stored = _stored(factory_home=factory_home, send_id=send_id)
    return stored.state, stored.reason


def _prompt(*, answer: dict) -> str:
    return "".join(part["text"] for part in answer["parts"])


def _typed(*, library_api, page_id: str, entered_at: datetime | None = None) -> dict:
    """A send typed into the idle writer, which no prompt holds yet."""
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    assert answer["delivered"] == "to_type", answer
    report = library_api.post(_delivery(send_id=answer["send_id"]), json=written(entered_at=entered_at), headers=MAIN)
    assert report.json()["state"] == "typed", report.text
    return answer


def _read(*, library_api, page_id: str, capability, prompt_id: str = "p-1") -> dict:
    """A send the writer's prompt ``prompt_id`` read: its reading turn runs."""
    answer = _typed(library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id=prompt_id)
    return answer


def _queued(*, factory_home, library_api, page_id: str, state: str = "waiting_outside") -> dict:
    """A send the writer's state holds in desktop main's queue."""
    set_state(db_uri=factory_home.db_uri, state=state)
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    assert answer["delivered"] == "queued", answer
    return answer


def _mail(*, factory_home, session_id: str = WRITER, to: str = "user") -> None:
    """The agent's message, as ``mail._deliver`` stores it."""
    append_event(db_uri=factory_home.db_uri, event=events.MailSent(
        user_id=OWNER, project_id=PROJECT, session_id=session_id, harness="claude_code", work_item_id="wi_12",
        source="mcp", data=events.MailSentData(mail_id="mail_1", to_session_id=to),
    ))


def _stop_now(*, library_api) -> None:
    """Cowork's Stop interrupts the writer's turn: Claude Code fires no Stop hook."""
    asked = library_api.post(STOP_NOW_PATH, json={"session_id": WRITER}, headers=MAIN)
    assert asked.status_code == 200, asked.text
    command, = asked.json()["commands"]
    for outcome in ("authorized", "dispatched", "stopped"):
        observed = library_api.post(STOP_OBSERVATION_PATH, headers=MAIN, json={
            "session_id": WRITER, "attempt_id": command["attempt_id"], "outcome": outcome,
            "at": datetime.now(UTC).isoformat(),
        })
        assert observed.status_code == 204, observed.text


def _reading_turn(*, factory_home, send_id: str) -> int:
    turn = _stored(factory_home=factory_home, send_id=send_id).reading_turn_index
    assert turn is not None
    return turn


def test_a_typed_send_no_prompt_holds_needs_attention_30_seconds_after_coworks_enter(
    *, factory_home, library_api, writer,
):
    page_id, _ = writer
    entered = datetime.now(UTC) - timedelta(seconds=5)
    answer = _typed(library_api=library_api, page_id=page_id, entered_at=entered)
    send_id = answer["send_id"]
    assert _stored(factory_home=factory_home, send_id=send_id).check_due_at == entered + SUBMIT
    assert settle_due_sends(db_uri=factory_home.db_uri, now=entered + SUBMIT - timedelta(seconds=1)) == 0
    assert _state(factory_home=factory_home, send_id=send_id) == ("typed", None)
    assert settle_due_sends(db_uri=factory_home.db_uri, now=entered + SUBMIT) == 1
    assert _state(factory_home=factory_home, send_id=send_id) == ("needs_attention", "typed_not_sent")
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (send_id, "needs_attention", "typed_not_sent", "sidecar")
    # Its notes stay out of the tray, and the Sent tab counts it as open.
    assert tray_notes(client=library_api, page_id=page_id) == []
    assert [row["state"] for row in sends(client=library_api, page_id=page_id)] == ["needs_attention"]
    # A second pass moves nothing.
    assert settle_due_sends(db_uri=factory_home.db_uri, now=entered + 2 * SUBMIT) == 0


def test_a_late_prompt_reads_a_send_that_needs_attention_for_typed_not_sent(*, factory_home, library_api, writer):
    page_id, capability = writer
    entered = datetime.now(UTC) - timedelta(seconds=5)
    answer = _typed(library_api=library_api, page_id=page_id, entered_at=entered)
    settle_due_sends(db_uri=factory_home.db_uri, now=entered + SUBMIT)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    stored = _stored(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reason, stored.read_at is not None) == ("read", None, True)
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (answer["send_id"], "read", None, "sidecar")


def test_a_send_typed_under_a_working_turn_needs_attention_only_30_seconds_after_that_turn_ends(
    *, factory_home, library_api, writer,
):
    page_id, capability = writer
    hook(capability=capability, kind="UserPromptSubmit", prompt="Summarize each section.", prompt_id="p-1")
    set_state(db_uri=factory_home.db_uri, state="working")
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    send_id = answer["send_id"]
    report = library_api.post(_delivery(send_id=send_id), json=written(), headers=MAIN)
    assert report.json()["state"] == "next_step"
    assert _stored(factory_home=factory_home, send_id=send_id).check_due_at is None
    # However long the turn runs, the send waits for it.
    assert settle_due_sends(db_uri=factory_home.db_uri, now=datetime.now(UTC) + timedelta(hours=1)) == 0
    ended = datetime.now(UTC) + timedelta(seconds=40)
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1", received_at=ended)
    assert _stored(factory_home=factory_home, send_id=send_id).check_due_at == ended + SUBMIT
    assert settle_due_sends(db_uri=factory_home.db_uri, now=ended + SUBMIT - timedelta(seconds=1)) == 0
    assert settle_due_sends(db_uri=factory_home.db_uri, now=ended + SUBMIT) == 1
    assert _state(factory_home=factory_home, send_id=send_id) == ("needs_attention", "typed_not_sent")


def test_a_queued_send_needs_attention_10_minutes_after_the_later_of_its_queuing_and_the_last_turn_end(
    *, factory_home, library_api, writer,
):
    page_id, capability = writer
    answer = _queued(factory_home=factory_home, library_api=library_api, page_id=page_id)
    send_id = answer["send_id"]
    stored = _stored(factory_home=factory_home, send_id=send_id)
    assert (stored.reason, stored.check_due_at) == ("no_input_state", stored.created_at + QUEUED)
    # The writer's turn that ends after the queuing moves the check on.
    ended = stored.created_at + timedelta(minutes=4)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Another task.", prompt_id="p-1",
         received_at=ended - timedelta(minutes=1))
    hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id="p-1", received_at=ended)
    assert _stored(factory_home=factory_home, send_id=send_id).check_due_at == ended + QUEUED
    assert settle_due_sends(db_uri=factory_home.db_uri, now=stored.created_at + QUEUED) == 0
    assert settle_due_sends(db_uri=factory_home.db_uri, now=ended + QUEUED - timedelta(seconds=1)) == 0
    assert settle_due_sends(db_uri=factory_home.db_uri, now=ended + QUEUED) == 1
    assert _state(factory_home=factory_home, send_id=send_id) == ("needs_attention", "queued_too_long")
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (send_id, "needs_attention", "queued_too_long", "sidecar")
    assert tray_notes(client=library_api, page_id=page_id) == []
    # Desktop main's release of it is refused, so it types it only on Retry.
    assert release(client=library_api, send_id=send_id).status_code == 409


def test_a_send_queued_behind_the_users_dialog_never_needs_attention_until_its_reason_changes(
    *, factory_home, library_api, writer,
):
    page_id, _ = writer
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page_id, state="needs_you")["send_id"]
    assert _stored(factory_home=factory_home, send_id=send_id).check_due_at is None
    assert settle_due_sends(db_uri=factory_home.db_uri, now=datetime.now(UTC) + timedelta(days=1)) == 0
    assert _state(factory_home=factory_home, send_id=send_id) == ("queued", "needs_you")
    # The dialog closed, and the writer still takes no text: the check starts at the change.
    set_state(db_uri=factory_home.db_uri, state="waiting_outside")
    before = datetime.now(UTC)
    assert release(client=library_api, send_id=send_id).json()["delivered"] == "queued"
    stored = _stored(factory_home=factory_home, send_id=send_id)
    assert stored.reason == "no_input_state" and before + QUEUED <= stored.check_due_at <= datetime.now(UTC) + QUEUED
    # Back behind a dialog, the check stops again.
    set_state(db_uri=factory_home.db_uri, state="needs_you")
    release(client=library_api, send_id=send_id)
    assert _stored(factory_home=factory_home, send_id=send_id).check_due_at is None


def test_a_tab_gone_report_on_a_queued_send_needs_attention_as_its_writer_ended(*, factory_home, library_api, writer):
    page_id, _ = writer
    send_id = _queued(factory_home=factory_home, library_api=library_api, page_id=page_id)["send_id"]
    gone = library_api.post(_delivery(send_id=send_id), json={"result": "tab_gone"}, headers=MAIN)
    assert (gone.json()["state"], gone.json()["reason"], gone.json()["closed"]) == (
        "needs_attention", "writer_ended", False,
    )
    assert tray_notes(client=library_api, page_id=page_id) == []
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (send_id, "needs_attention", "writer_ended", "window")


def test_a_plain_stop_with_no_answer_leaves_the_send_finished_unanswered(*, factory_home, library_api, writer):
    page_id, capability = writer
    send_id = _read(library_api=library_api, page_id=page_id, capability=capability)["send_id"]
    hook(capability=capability, kind="Stop", last_assistant_message="   ", prompt_id="p-1")
    assert _state(factory_home=factory_home, send_id=send_id) == ("finished_unanswered", None)
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (send_id, "finished_unanswered", None, "sidecar")
    assert tray_notes(client=library_api, page_id=page_id) == []
    assert [row["state"] for row in sends(client=library_api, page_id=page_id)] == ["finished_unanswered"]


def test_the_reading_turns_reply_answers_the_send(*, factory_home, library_api, writer):
    page_id, capability = writer
    send_id = _read(library_api=library_api, page_id=page_id, capability=capability)["send_id"]
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run the poll late.", prompt_id="p-1")
    stored = _stored(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reply) == ("answered", "Mondays run the poll late.")


def test_a_message_to_the_user_in_the_reading_turn_answers_the_send(*, factory_home, library_api, writer):
    page_id, capability = writer
    send_id = _read(library_api=library_api, page_id=page_id, capability=capability)["send_id"]
    # Another agent's message, and the writer's message to another agent, answer nothing.
    _mail(factory_home=factory_home, session_id=OTHER)
    _mail(factory_home=factory_home, to=OTHER)
    assert _state(factory_home=factory_home, send_id=send_id) == ("read", None)
    _mail(factory_home=factory_home)
    stored = _stored(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reply, stored.answered_version, stored.answered_at is not None) == (
        "answered", None, None, True,
    )
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (send_id, "answered", None, "sidecar")
    # The turn's Stop with no reply leaves the answer.
    hook(capability=capability, kind="Stop", last_assistant_message="   ", prompt_id="p-1")
    assert _state(factory_home=factory_home, send_id=send_id) == ("answered", None)


def test_the_stop_looks_back_for_a_message_to_the_user_the_mail_join_missed(
    *, factory_home, library_api, writer, monkeypatch,
):
    page_id, capability = writer
    send_id = _read(library_api=library_api, page_id=page_id, capability=capability)["send_id"]
    monkeypatch.setattr(tray_joins, "answer_sends_with_mail", lambda **_: None)
    _mail(factory_home=factory_home)
    assert _state(factory_home=factory_home, send_id=send_id) == ("read", None)
    hook(capability=capability, kind="Stop", last_assistant_message="   ", prompt_id="p-1")
    assert _state(factory_home=factory_home, send_id=send_id) == ("answered", None)


def test_a_message_to_the_user_before_the_reading_turn_answers_nothing(*, factory_home, library_api, writer):
    page_id, capability = writer
    _mail(factory_home=factory_home)
    send_id = _read(library_api=library_api, page_id=page_id, capability=capability)["send_id"]
    hook(capability=capability, kind="Stop", last_assistant_message="   ", prompt_id="p-1")
    assert _state(factory_home=factory_home, send_id=send_id) == ("finished_unanswered", None)


def _interrupt(*, capability, **_) -> None:
    """An abort Claude Code pins on the system, not the user's take-back."""
    hook(capability=capability, kind="Interrupt", reason="other", source="system", prompt_id="p-1")


def _cowork_stop(*, factory_home, library_api, **_) -> None:
    set_state(db_uri=factory_home.db_uri, state="working")
    _stop_now(library_api=library_api)


def _failure(*, capability, **_) -> None:
    hook(capability=capability, kind="StopFailure", error="server_error", prompt_id="p-1")


def _limit(*, capability, **_) -> None:
    hook(capability=capability, kind="StopFailure", error="rate_limit", prompt_id="p-1")


def _turn_error(*, factory_home, send_id: str, **_) -> None:
    """A writer's turn end that reports an error."""
    append_event(db_uri=factory_home.db_uri, event=events.TurnEnded(
        user_id=OWNER, project_id=PROJECT, session_id=WRITER, harness="claude_code", work_item_id="wi_12",
        source="hook", prompt_id="p-1", data=events.TurnEndedData(
            turn_index=_reading_turn(factory_home=factory_home, send_id=send_id), reason="failed",
        ),
    ))


def _end_agent(*, factory_home, **_) -> None:
    end_session(db_uri=factory_home.db_uri, session_id=WRITER)


def _app_quit(*, factory_home, **_) -> None:
    record_exit(db_uri=factory_home.db_uri, session_id=WRITER, exited=HostedTabExit(quitting=True, pid=4242))


@pytest.mark.parametrize(("end", "reason"), [
    (_interrupt, "writer_interrupted"),
    (_cowork_stop, "writer_stopped"),
    (_failure, "writer_failed"),
    (_limit, "writer_limited"),
    (_turn_error, "turn_error"),
    (_end_agent, "writer_ended"),
    (_app_quit, "writer_interrupted"),
], ids=["interrupt", "cowork_stop", "failed", "limit", "turn_error", "end_agent", "app_quit"])
def test_a_reading_turn_that_ends_without_its_reply_moves_the_send_to_needs_attention(
    *, factory_home, library_api, writer, end, reason,
):
    page_id, capability = writer
    send_id = _read(library_api=library_api, page_id=page_id, capability=capability)["send_id"]
    end(factory_home=factory_home, library_api=library_api, capability=capability, send_id=send_id)
    assert _state(factory_home=factory_home, send_id=send_id) == ("needs_attention", reason)
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (send_id, "needs_attention", reason, "sidecar")
    assert tray_notes(client=library_api, page_id=page_id) == []


def test_a_kill_of_the_writers_process_moves_its_read_send_to_needs_attention(*, factory_home, library_api, writer):
    """A kill -9 makes the launcher store ``failed`` and then ``session.ended``
    (``process_exit``): the launch's end moves the send, as ``writer_ended``."""
    page_id, capability = writer
    send_id = _read(library_api=library_api, page_id=page_id, capability=capability)["send_id"]
    record_exit(db_uri=factory_home.db_uri, session_id=WRITER, exited=HostedTabExit(
        quitting=False, pid=4242, exit_code=137,
    ))
    with read_transaction(db_uri=factory_home.db_uri) as session:
        ends = session.exec(select(FactoryEventRow.kind, FactoryEventRow.source).where(
            FactoryEventRow.kind.in_(("failed", "session.ended")),
        ).order_by(FactoryEventRow.seq)).all()
    assert ends == [("failed", "launcher"), ("session.ended", "launcher")]
    assert _state(factory_home=factory_home, send_id=send_id) == ("needs_attention", "writer_ended")


def test_an_app_quit_moves_read_and_queued_sends_to_needs_attention_and_returns_a_typed_one(
    *, factory_home, library_api, writer,
):
    page_id, capability = writer
    typed = _typed(library_api=library_api, page_id=page_id)["send_id"]
    read = _read(library_api=library_api, page_id=page_id, capability=capability)["send_id"]
    queued = _queued(factory_home=factory_home, library_api=library_api, page_id=page_id)["send_id"]
    _app_quit(factory_home=factory_home)
    assert _state(factory_home=factory_home, send_id=read) == ("needs_attention", "writer_interrupted")
    assert _state(factory_home=factory_home, send_id=queued) == ("needs_attention", "writer_ended")
    assert _state(factory_home=factory_home, send_id=typed) == ("returned", "not_delivered")


def test_the_users_take_back_still_returns_a_send_its_interrupt_put_back(*, factory_home, library_api, writer):
    """The user's own Esc before any tool step puts the prompt back: the
    take-back return runs first, before the Interrupt's Needs attention."""
    page_id, capability = writer
    send_id = _read(library_api=library_api, page_id=page_id, capability=capability)["send_id"]
    key = datetime.now(UTC)
    taken = library_api.post(_delivery(send_id=send_id), json={"result": "taken_back", "at": key.isoformat()},
                             headers=MAIN)
    assert taken.status_code == 200, taken.text
    hook(capability=capability, kind="Interrupt", reason="stop", source="user", via="terminal", prompt_id="p-1",
         received_at=key + timedelta(milliseconds=100))
    assert _state(factory_home=factory_home, send_id=send_id) == ("returned", "taken_back")


def test_an_answered_send_never_moves_again(*, factory_home, library_api, writer):
    page_id, capability = writer
    send_id = _read(library_api=library_api, page_id=page_id, capability=capability)["send_id"]
    _mail(factory_home=factory_home)
    assert _state(factory_home=factory_home, send_id=send_id) == ("answered", None)
    changes = tray_events(db_uri=factory_home.db_uri)
    hook(capability=capability, kind="StopFailure", error="server_error", prompt_id="p-1")
    settle_due_sends(db_uri=factory_home.db_uri, now=datetime.now(UTC) + timedelta(days=1))
    _end_agent(factory_home=factory_home)
    assert _state(factory_home=factory_home, send_id=send_id) == ("answered", None)
    assert tray_events(db_uri=factory_home.db_uri) == changes


def test_a_closed_tab_moves_no_send(*, factory_home, library_api, writer):
    page_id, capability = writer
    typed = _typed(library_api=library_api, page_id=page_id)["send_id"]
    read = _read(library_api=library_api, page_id=page_id, capability=capability)["send_id"]
    queued = _queued(factory_home=factory_home, library_api=library_api, page_id=page_id)["send_id"]
    changes = tray_events(db_uri=factory_home.db_uri)
    set_visibility(db_uri=factory_home.db_uri, session_id=WRITER, tab_open=False)
    assert [_state(factory_home=factory_home, send_id=send_id)[0] for send_id in (read, typed, queued)] == [
        "read", "typed", "queued",
    ]
    assert tray_events(db_uri=factory_home.db_uri) == changes


def _needs_attention(*, factory_home, library_api, page_id: str, capability) -> str:
    entered = datetime.now(UTC) - timedelta(seconds=5)
    send_id = _typed(library_api=library_api, page_id=page_id, entered_at=entered)["send_id"]
    settle_due_sends(db_uri=factory_home.db_uri, now=entered + SUBMIT)
    return send_id


def _finished(*, factory_home, library_api, page_id: str, capability) -> str:
    send_id = _read(library_api=library_api, page_id=page_id, capability=capability)["send_id"]
    hook(capability=capability, kind="Stop", last_assistant_message="   ", prompt_id="p-1")
    return send_id


STALLED = [_needs_attention, _finished]
STALLED_IDS = ["needs_attention", "finished_unanswered"]


@pytest.mark.parametrize("stalled", STALLED, ids=STALLED_IDS)
def test_resolve_and_back_to_tray_close_a_stalled_send(*, factory_home, library_api, writer, stalled):
    page_id, capability = writer
    resolved = stalled(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability)
    answer = library_api.post(FACTORY_TRAY_RESOLVE_PATH.replace("{send_id}", resolved), headers=WINDOW)
    assert (answer.status_code, answer.json()["state"]) == (200, "resolved")

    hook(capability=capability, kind="UserPromptSubmit", prompt="Next.", prompt_id="p-9")
    hook(capability=capability, kind="Stop", last_assistant_message="Ok.", prompt_id="p-9")
    taken = stalled(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability)
    back = library_api.post(FACTORY_TRAY_TAKE_BACK_PATH.replace("{send_id}", taken), headers=WINDOW)
    assert (back.status_code, back.json()["state"], back.json()["reason"]) == (200, "returned", "taken_back_by_user")
    assert len(tray_notes(client=library_api, page_id=page_id)) == 1


@pytest.mark.parametrize("stalled", STALLED, ids=STALLED_IDS)
def test_retry_types_a_stalled_send_again_under_the_same_send_id(*, factory_home, library_api, writer, stalled):
    page_id, capability = writer
    send_id = stalled(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability)
    first = sends(client=library_api, page_id=page_id)[0]
    attempt = "ra_" + "1" * 32
    retried = _retry(library_api=library_api, send_id=send_id, attempt=attempt)
    assert retried.status_code == 200, retried.text
    answer = retried.json()
    assert (answer["send_id"], answer["delivered"], answer["writer_state"], answer["session_id"]) == (
        send_id, "to_type", "idle", WRITER,
    )
    assert "Passage 1" in _prompt(answer=answer)
    stored = _stored(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reason, stored.release_attempt_id) == ("sending", None, attempt)
    assert (stored.reading_turn_index, stored.read_at, stored.entered_at, stored.delivery_result) == (
        None, None, None, None,
    )
    assert stored.note_count == first["note_count"]
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (send_id, "sending", None, "window")
    assert tray_notes(client=library_api, page_id=page_id) == []

    # A repeat of the same try answers it again and changes nothing.
    changes = tray_events(db_uri=factory_home.db_uri)
    again = _retry(library_api=library_api, send_id=send_id, attempt=attempt)
    assert (again.status_code, again.json()["parts"], again.json()["delivered"]) == (200, answer["parts"], "to_type")
    assert tray_events(db_uri=factory_home.db_uri) == changes
    # Another try on a send that isn't stalled is refused.
    other = _retry(library_api=library_api, send_id=send_id, attempt="ra_" + "2" * 32)
    assert (other.status_code, other.json()["detail"]) == (409, "send_not_retryable")

    # The new typing is reported and read as a first one.
    report = library_api.post(_delivery(send_id=send_id), json=written(), headers=MAIN)
    assert report.json()["state"] == "typed", report.text
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-5")
    assert _state(factory_home=factory_home, send_id=send_id) == ("read", None)


@pytest.mark.parametrize(("screen_session", "delivered", "reason"), [
    (WRITER, "to_type", None),
    # A clear box read of another session's tab changes nothing.
    (OTHER, "queued", "needs_you"),
])
def test_a_retry_whose_writers_screen_reads_a_clear_box_types_into_a_needs_you_writer(
    *, factory_home, library_api, writer, screen_session, delivered, reason,
):
    page_id, capability = writer
    send_id = _needs_attention(factory_home=factory_home, library_api=library_api, page_id=page_id,
                               capability=capability)
    set_state(db_uri=factory_home.db_uri, state="needs_you", blocking=True)
    retried = library_api.post(FACTORY_TRAY_RETRY_PATH.replace("{send_id}", send_id), headers=MAIN, json={
        "attempt_id": "ra_" + "6" * 32, "screen": {"session_id": screen_session, "turn": "idle", "box": "clear"},
    })
    assert retried.status_code == 200, retried.text
    assert (retried.json()["delivered"], retried.json()["reason"]) == (delivered, reason)


def test_retry_of_a_send_whose_passage_is_stale_returns_its_notes(*, factory_home, library_api, writer):
    page_id, capability = writer
    send_id = _needs_attention(factory_home=factory_home, library_api=library_api, page_id=page_id,
                               capability=capability)
    note_id = sends(client=library_api, page_id=page_id, open=False)[0]["passages"][0]["note_id"]
    write(db_uri=factory_home.db_uri, markdown="# Clock test\n\nThe clock drifts by 2 s.\n", base_version=1)
    stale = _retry(library_api=library_api, send_id=send_id, attempt="ra_" + "3" * 32)
    assert (stale.status_code, stale.headers["X-Cowork-Reason"], stale.json()) == (
        422, "stale_passage", {"notes": [note_id]},
    )
    assert _state(factory_home=factory_home, send_id=send_id) == ("returned", "stale_passage")
    assert tray_notes(client=library_api, page_id=page_id) == [note_id]
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (send_id, "returned", "stale_passage", "window")


def test_retry_types_again_a_passage_the_reader_found_on_a_newer_version(*, factory_home, library_api, writer):
    """The writer's own answer saves a version; the reader still finds the
    passage there, so the Retry types it with that version's line."""
    page_id, capability = writer
    send_id = _needs_attention(factory_home=factory_home, library_api=library_api, page_id=page_id,
                               capability=capability)
    note_id = sends(client=library_api, page_id=page_id, open=False)[0]["passages"][0]["note_id"]
    write(db_uri=factory_home.db_uri, markdown="# Clock test\n\nA reply.\n\nThe clock drifts.\n", base_version=1)

    def retry(attempt: str, notes: list[dict]):
        return library_api.post(FACTORY_TRAY_RETRY_PATH.replace("{send_id}", send_id), headers=MAIN,
                                json={"attempt_id": attempt, "notes": notes})

    # A note the send doesn't carry, or a version past the head, is refused and changes nothing.
    for notes in ([{"note_id": "nt_other", "resolved_version": 2, "line": 5}],
                  [{"note_id": note_id, "resolved_version": 3, "line": 5}]):
        refused = retry("ra_" + "4" * 32, notes)
        assert (refused.status_code, refused.json()["detail"]) == (422, "invalid_argument"), refused.text
        assert _state(factory_home=factory_home, send_id=send_id) == ("needs_attention", "typed_not_sent")

    retried = retry("ra_" + "5" * 32, [{"note_id": note_id, "resolved_version": 2, "line": 5}])
    assert (retried.status_code, retried.json()["delivered"]) == (200, "to_type"), retried.text
    assert f"library:{page_id}#L5" in _prompt(answer=retried.json())
    assert _state(factory_home=factory_home, send_id=send_id) == ("sending", None)
    passage = sends(client=library_api, page_id=page_id, open=False)[0]["passages"][0]
    assert (passage["resolved_version"], passage["line"]) == (2, 5)


def test_retry_refuses_a_send_outside_the_stalled_states_and_needs_the_app_secret(
    *, factory_home, library_api, writer,
):
    page_id, capability = writer
    typed = _typed(library_api=library_api, page_id=page_id)["send_id"]
    refused = _retry(library_api=library_api, send_id=typed, attempt="ra_" + "4" * 32)
    assert (refused.status_code, refused.json()["detail"]) == (409, "send_not_retryable")
    stalled = _needs_attention(factory_home=factory_home, library_api=library_api, page_id=page_id,
                               capability=capability)
    secretless = _retry(library_api=library_api, send_id=stalled, attempt="ra_" + "5" * 32, headers=WINDOW)
    assert (secretless.status_code, secretless.json()) == (403, {"detail": "app_secret_required"})
    assert _state(factory_home=factory_home, send_id=stalled) == ("needs_attention", "typed_not_sent")
    assert _retry(library_api=library_api, send_id="snd_missing", attempt="ra_" + "6" * 32).status_code == 404
    bad = library_api.post(FACTORY_TRAY_RETRY_PATH.replace("{send_id}", stalled), json={"attempt_id": "nope"},
                           headers=MAIN)
    assert (bad.status_code, bad.json()["detail"]) == (422, "invalid_argument")


def test_the_open_list_without_a_page_lists_every_open_send_of_the_owner(*, factory_home, library_api, writer):
    page_id, capability = writer
    other_page = write(db_uri=factory_home.db_uri, title="Another page").page_id
    stranger = write(db_uri=factory_home.db_uri, owner="someone-else", title="Not yours").page_id
    first = _typed(library_api=library_api, page_id=other_page)["send_id"]
    second = _read(library_api=library_api, page_id=page_id, capability=capability)["send_id"]
    listed = library_api.get(FACTORY_TRAY_SENDS_PATH, params={"open": True})
    assert listed.status_code == 200, listed.text
    rows = listed.json()["sends"]
    assert [(row["send_id"], row["page_id"], row["session_id"], row["state"]) for row in rows] == [
        (second, page_id, WRITER, "read"), (first, other_page, WRITER, "typed"),
    ]
    assert all("passages" not in row for row in rows)
    assert stranger not in {row["page_id"] for row in rows}
    refused = library_api.get(FACTORY_TRAY_SENDS_PATH, params={"open": False})
    assert (refused.status_code, refused.json()["detail"]) == (422, "invalid_argument")
