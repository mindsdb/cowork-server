"""A tray send that stalls after it left the tray reads Needs attention, one
whose reading turn stopped with no answer reads Finished without answering,
and the user's Retry or Ask again types either again under the same send id.
The timed checks run on a clock each test passes in (``settle_due_sends``)."""

import time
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
from cowork.factory.models import ClaudeHookPolicy, FactoryEventRow, LibraryTraySendRow
from cowork.factory.session_end import end_session
from cowork.factory.tray_checks import settle_due_sends
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.tray_setup import (
    MAIN,
    OWNER,
    PROJECT,
    UNCONFIRMABLE_CAUSES,
    WINDOW,
    WRITER,
    add_note,
    hook,
    hook_capability,
    launch,
    list_turn,
    lose_hooks,
    ready_writer,
    recorded_writer,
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


@pytest.fixture
def hookless(*, factory_home, library_api, handoff_held):
    """The page and the hook capability of a writer none of whose hooks has reached the sidecar."""
    run_factory_migrations(db_uri=factory_home.db_uri)
    page_id = write(db_uri=factory_home.db_uri).page_id
    seq = ready_writer(db_uri=factory_home.db_uri)
    return page_id, hook_capability(db_uri=factory_home.db_uri, seq=seq)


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


@pytest.mark.parametrize("cause", UNCONFIRMABLE_CAUSES)
@pytest.mark.parametrize(("state", "typed_as"), [("idle", "typed"), ("working", "next_step")])
def test_a_send_to_a_writer_whose_hooks_cant_confirm_it_is_never_typed_not_sent(
    *, factory_home, library_api, hookless, cause, state, typed_as,
):
    page_id, _ = hookless
    lose_hooks(db_uri=factory_home.db_uri, cause=cause, state=state)
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)],
                  screen_box="clear").json()
    send_id = answer["send_id"]
    if state == "working":
        # It waits for the turn's end, and the user's Send now types it into the turn.
        assert (answer["delivered"], answer["reason"]) == ("queued", "no_input_state")
        answer = release(client=library_api, send_id=send_id, send_now=True, screen_box="clear").json()
    assert answer["delivered"] == "to_type", answer
    # Cowork's Enter, then the repeat desktop main sends while a dialog that fires no hook holds the message.
    for _ in range(2):
        report = library_api.post(_delivery(send_id=send_id), json=written(), headers=MAIN)
        assert report.json()["state"] == typed_as, report.text
        assert _stored(factory_home=factory_home, send_id=send_id).check_due_at is None
    list_turn(db_uri=factory_home.db_uri, turn_index=1)
    assert _stored(factory_home=factory_home, send_id=send_id).check_due_at is None
    assert settle_due_sends(db_uri=factory_home.db_uri, now=datetime.now(UTC) + timedelta(days=1)) == 0
    assert _state(factory_home=factory_home, send_id=send_id) == (typed_as, None)


def _typed_unconfirmed(*, factory_home, library_api, page_id: str, state: str) -> str:
    """A send typed while no hook of the tab can confirm it: into an idle writer, or by Send now into a turn."""
    lose_hooks(db_uri=factory_home.db_uri, cause="no_hooks", state=state)
    send_id = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)],
                   screen_box="clear").json()["send_id"]
    if state == "working":
        release(client=library_api, send_id=send_id, send_now=True, screen_box="clear").raise_for_status()
    report = library_api.post(_delivery(send_id=send_id), json=written(), headers=MAIN)
    assert report.json()["state"] == ("next_step" if state == "working" else "typed"), report.text
    return send_id


def _open_turn(*, factory_home) -> int:
    with read_transaction(db_uri=factory_home.db_uri) as session:
        return session.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "turn.started").order_by(
            FactoryEventRow.seq.desc(),
        )).first().data["turn_index"]


def _list_ends_turn(*, factory_home) -> None:
    """The agent list ends the writer's open turn, with no Stop hook."""
    append_event(db_uri=factory_home.db_uri, event=events.TurnEnded(
        user_id=OWNER, project_id=PROJECT, session_id=WRITER, harness="claude_code", work_item_id="wi_12", source="agent_view",
        data=events.TurnEndedData(turn_index=_open_turn(factory_home=factory_home), reason="unknown"),
    ))


def _list_starts_turn(*, factory_home) -> None:
    """The agent list opens the writer's next turn, with no prompt hook."""
    append_event(db_uri=factory_home.db_uri, event=events.TurnStarted(
        user_id=OWNER, project_id=PROJECT, session_id=WRITER, harness="claude_code", work_item_id="wi_12", source="agent_view",
        data=events.TurnStartedData(turn_index=_open_turn(factory_home=factory_home) + 1, opened_by="task_notification"),
    ))


def _end_launch(*, factory_home, how: str) -> None:
    if how == "relaunch":
        launch(db_uri=factory_home.db_uri)
        return
    record_exit(db_uri=factory_home.db_uri, session_id=WRITER, exited=HostedTabExit(
        quitting=how == "quit", pid=4242, exit_code=None if how == "quit" else 1,
    ))


@pytest.mark.parametrize("how", ["exit", "quit"])
def test_the_end_of_a_launch_asks_the_user_about_a_send_whose_turn_ended_before_its_hooks_went_off(
    *, factory_home, library_api, writer, how,
):
    """Claude Code ran the queued send in a turn no hook reported, so its notes don't go back to the tray."""
    page_id, capability = writer
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    send_id = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()["send_id"]
    report = library_api.post(_delivery(send_id=send_id), json=written(), headers=MAIN)
    assert report.json()["state"] == "next_step", report.text
    hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id="p-1")
    assert _stored(factory_home=factory_home, send_id=send_id).check_due_at is not None
    lose_hooks(db_uri=factory_home.db_uri, cause="all_hooks_off", state="working")
    assert settle_due_sends(db_uri=factory_home.db_uri, now=datetime.now(UTC) + SUBMIT) == 0
    _end_launch(factory_home=factory_home, how=how)
    assert _state(factory_home=factory_home, send_id=send_id) == (
        "needs_attention", "writer_interrupted" if how == "quit" else "writer_ended",
    )


@pytest.mark.parametrize("how", ["exit", "quit", "relaunch"])
@pytest.mark.parametrize("state", ["idle", "working"])
def test_the_end_of_a_launch_asks_the_user_about_a_send_no_hook_could_confirm(
    *, factory_home, library_api, hookless, state, how,
):
    """The agent may have read it, so its notes stay out of the tray, and the user may still take them back."""
    page_id, _ = hookless
    send_id = _typed_unconfirmed(factory_home=factory_home, library_api=library_api, page_id=page_id, state=state)
    _end_launch(factory_home=factory_home, how=how)
    reached, reason = _state(factory_home=factory_home, send_id=send_id)
    assert reached == "needs_attention" and reason == ("writer_interrupted" if how == "quit" else "writer_ended")
    assert tray_notes(client=library_api, page_id=page_id) == []
    back = library_api.post(FACTORY_TRAY_TAKE_BACK_PATH.replace("{send_id}", send_id), headers=WINDOW)
    assert (back.status_code, back.json()["state"]) == (200, "returned"), back.text


@pytest.mark.parametrize("how", ["exit", "quit", "relaunch"])
@pytest.mark.parametrize("in_a_turn", [False, True])
def test_the_end_of_a_launch_returns_a_send_whose_missing_prompt_says_it_was_never_read(
    *, factory_home, library_api, writer, in_a_turn, how,
):
    page_id, capability = writer
    if in_a_turn:
        hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    report = library_api.post(_delivery(send_id=answer["send_id"]), json=written(), headers=MAIN)
    assert report.json()["state"] == ("next_step" if in_a_turn else "typed"), report.text
    _end_launch(factory_home=factory_home, how=how)
    assert _state(factory_home=factory_home, send_id=answer["send_id"]) == ("returned", "not_delivered")


@pytest.mark.parametrize("how", ["exit", "quit", "relaunch"])
def test_the_end_of_a_launch_asks_about_a_send_typed_after_the_list_alone_ended_the_hooks_last_turn(
    *, factory_home, library_api, writer, how,
):
    """The tab's hooks stopped inside a turn, so its Stop never comes, and Send now typed into a later one."""
    page_id, capability = writer
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    _list_ends_turn(factory_home=factory_home)
    send_id = _typed_unconfirmed(factory_home=factory_home, library_api=library_api, page_id=page_id, state="working")
    _end_launch(factory_home=factory_home, how=how)
    assert _state(factory_home=factory_home, send_id=send_id)[0] == "needs_attention"
    assert tray_notes(client=library_api, page_id=page_id) == []


@pytest.mark.parametrize(("evidence", "after"), [(None, ("next_step", None)), ("queued", ("returned", "taken_back"))])
def test_a_key_takes_back_a_send_no_hook_could_confirm_only_on_the_screens_evidence(
    *, factory_home, library_api, hookless, evidence, after,
):
    """An Up long after the send recalls the prompt history, and the agent may have read the message. Only the screen
    can say that the key took it back."""
    page_id, _ = hookless
    send_id = _typed_unconfirmed(factory_home=factory_home, library_api=library_api, page_id=page_id, state="working")
    key = {"result": "taken_back", "at": datetime.now(UTC).isoformat(), "evidence": evidence}
    library_api.post(_delivery(send_id=send_id), json=key, headers=MAIN).raise_for_status()
    assert _state(factory_home=factory_home, send_id=send_id) == after


def test_the_end_of_the_turn_a_send_was_typed_under_starts_its_check_when_it_came_before_the_report(
    *, factory_home, library_api, writer,
):
    """The turn ended just after Cowork's Enter, and the hook that says so is stored after desktop main's report."""
    page_id, capability = writer
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    assert (answer["delivered"], answer["writer_state"]) == ("to_type", "working")
    send_id = answer["send_id"]
    entered, ended = datetime.now(UTC), datetime.now(UTC) + timedelta(milliseconds=1)
    time.sleep(0.005)
    report = library_api.post(_delivery(send_id=send_id), json=written(entered_at=entered), headers=MAIN)
    assert report.json()["state"] == "next_step", report.text
    hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id="p-1", received_at=ended)
    assert _stored(factory_home=factory_home, send_id=send_id).check_due_at == ended + SUBMIT


def test_hooks_that_come_back_for_a_turns_end_give_a_send_typed_into_it_no_check(*, factory_home, library_api, writer):
    """The hooks stopped inside a turn the list alone ended. The agent may have read the send at a step of the turn
    that followed, before the hooks worked again."""
    page_id, capability = writer
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    _list_ends_turn(factory_home=factory_home)
    _list_starts_turn(factory_home=factory_home)
    send_id = _typed_unconfirmed(factory_home=factory_home, library_api=library_api, page_id=page_id, state="working")
    set_state(db_uri=factory_home.db_uri, state="working")
    hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id="p-2")
    assert _stored(factory_home=factory_home, send_id=send_id).check_due_at is None


def test_a_later_turns_end_starts_no_check_of_a_send_whose_own_turn_ended_before(*, factory_home, library_api, writer):
    """The hooks went off after that turn, which dropped the send's check, and then came back. The agent may have read
    the send in between."""
    page_id, capability = writer
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    send_id = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()["send_id"]
    library_api.post(_delivery(send_id=send_id), json=written(), headers=MAIN).raise_for_status()
    hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id="p-1")
    assert _stored(factory_home=factory_home, send_id=send_id).check_due_at is not None
    lose_hooks(db_uri=factory_home.db_uri, cause="all_hooks_off", state="working")
    settle_due_sends(db_uri=factory_home.db_uri, now=datetime.now(UTC) + SUBMIT)
    set_state(db_uri=factory_home.db_uri, state="idle")
    hook(capability=capability, kind="UserPromptSubmit", prompt="Another task.", prompt_id="p-2")
    hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id="p-2")
    assert _stored(factory_home=factory_home, send_id=send_id).check_due_at is None
    assert _state(factory_home=factory_home, send_id=send_id) == ("next_step", None)


@pytest.mark.parametrize("heard_since", [False, True])
def test_a_hook_policy_no_hook_came_after_gives_a_send_no_check_before_the_row_says_so(
    *, factory_home, library_api, handoff_held, heard_since,
):
    """The policy turned the tab's hooks off inside a turn, and its row still reads full watch at that turn's end."""
    db_uri = factory_home.db_uri
    run_factory_migrations(db_uri=db_uri)
    page_id = write(db_uri=db_uri).page_id
    seq = recorded_writer(db_uri=db_uri)
    capability = hook_capability(db_uri=db_uri, seq=seq)
    hook(capability=capability, kind="SessionStart", source="startup")
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    with write_transaction(db_uri=db_uri) as session:
        session.add(ClaudeHookPolicy(
            session_id=WRITER, launch_seq=seq, at=datetime.now(UTC), event_sequence=1, cause="all_hooks_off",
        ))
    if heard_since:
        hook(capability=capability, kind="PostToolUse", tool_name="Bash", tool_input={"command": "sleep 3"},
             tool_response="done", tool_use_id="toolu_1", prompt_id="p-1")
    send_id = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()["send_id"]
    library_api.post(_delivery(send_id=send_id), json=written(), headers=MAIN).raise_for_status()
    _list_ends_turn(factory_home=factory_home)
    assert (_stored(factory_home=factory_home, send_id=send_id).check_due_at is not None) is heard_since


def test_a_send_typed_into_a_turn_only_the_list_reports_gets_its_check_at_its_report(*, factory_home, library_api, writer):
    """The user's Esc ended the hooks' last turn with no Stop, and a background task's end started the next one."""
    page_id, capability = writer
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    _list_ends_turn(factory_home=factory_home)
    _list_starts_turn(factory_home=factory_home)
    set_state(db_uri=factory_home.db_uri, state="working")
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    assert (answer["delivered"], answer["writer_state"]) == ("to_type", "working")
    report = library_api.post(_delivery(send_id=answer["send_id"]), json=written(), headers=MAIN)
    assert report.json()["state"] == "next_step", report.text
    assert _stored(factory_home=factory_home, send_id=answer["send_id"]).check_due_at is not None


def test_hooks_that_come_back_after_a_mid_turn_send_give_it_no_check(*, factory_home, library_api, writer):
    """The hooks reported the launch's first turn, stopped, and came back after the send. The end of the turn they
    then report says nothing of it."""
    page_id, capability = writer
    send_id = _typed_unconfirmed(factory_home=factory_home, library_api=library_api, page_id=page_id, state="working")
    hook(capability=capability, kind="UserPromptSubmit", prompt="Another task.", prompt_id="p-1")
    hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id="p-1")
    assert _stored(factory_home=factory_home, send_id=send_id).check_due_at is None
    assert settle_due_sends(db_uri=factory_home.db_uri, now=datetime.now(UTC) + timedelta(days=1)) == 0


@pytest.mark.parametrize("cause", UNCONFIRMABLE_CAUSES)
def test_a_send_typed_before_the_sidecar_learns_its_hooks_cant_confirm_it_drops_its_check(
    *, factory_home, library_api, hookless, cause,
):
    """The first message of a tab, typed before the sidecar can tell that no hook of it arrives."""
    page_id, _ = hookless
    set_state(db_uri=factory_home.db_uri, state="starting", watch_level="none")
    entered = datetime.now(UTC)
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)],
                  screen_box="clear").json()
    send_id = answer["send_id"]
    library_api.post(_delivery(send_id=send_id), json=written(entered_at=entered), headers=MAIN).raise_for_status()
    assert _stored(factory_home=factory_home, send_id=send_id).check_due_at == entered + SUBMIT
    lose_hooks(db_uri=factory_home.db_uri, cause=cause)
    assert settle_due_sends(db_uri=factory_home.db_uri, now=entered + SUBMIT) == 0
    stored = _stored(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reason, stored.check_due_at) == ("typed", None, None)


def test_hooks_that_start_after_a_mid_turn_send_give_it_no_check(*, factory_home, library_api, hookless):
    """The user trusts the tab's hooks after their Send now typed a send into a turn no hook reported. A later turn's
    end says nothing of that send."""
    page_id, capability = hookless
    lose_hooks(db_uri=factory_home.db_uri, cause="no_hooks", state="working")
    send_id = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)],
                   screen_box="clear").json()["send_id"]
    released = release(client=library_api, send_id=send_id, send_now=True, screen_box="clear").json()
    assert (released["delivered"], released["writer_state"]) == ("to_type", "working")
    report = library_api.post(_delivery(send_id=send_id), json=written(), headers=MAIN)
    assert report.json()["state"] == "next_step", report.text
    hook(capability=capability, kind="UserPromptSubmit", prompt="Another task.", prompt_id="p-1")
    hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id="p-1")
    assert _stored(factory_home=factory_home, send_id=send_id).check_due_at is None
    assert settle_due_sends(db_uri=factory_home.db_uri, now=datetime.now(UTC) + timedelta(days=1)) == 0


@pytest.mark.parametrize(("watch_level", "watch_cause"), [
    ("full", None), ("none", None), ("agent_list", "sidecar_restarted"),
])
def test_a_send_to_a_writer_whose_hooks_can_confirm_it_keeps_its_check(
    *, factory_home, library_api, hookless, watch_level, watch_cause,
):
    page_id, _ = hookless
    set_state(db_uri=factory_home.db_uri, state="idle", watch_level=watch_level, watch_cause=watch_cause)
    entered = datetime.now(UTC)
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)],
                  screen_box="clear").json()
    send_id = answer["send_id"]
    library_api.post(_delivery(send_id=send_id), json=written(entered_at=entered), headers=MAIN).raise_for_status()
    assert _stored(factory_home=factory_home, send_id=send_id).check_due_at == entered + SUBMIT
    assert settle_due_sends(db_uri=factory_home.db_uri, now=entered + SUBMIT) == 1
    assert _state(factory_home=factory_home, send_id=send_id) == ("needs_attention", "typed_not_sent")


def test_a_send_desktop_main_typed_into_a_turn_the_sidecar_missed_is_its_next_step(
    *, factory_home, library_api, writer,
):
    page_id, _ = writer
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    assert (answer["delivered"], answer["writer_state"]) == ("to_type", "idle")
    send_id = answer["send_id"]
    report = library_api.post(_delivery(send_id=send_id), json=written(writer_state="working"), headers=MAIN)
    assert report.json()["state"] == "next_step", report.text
    assert _stored(factory_home=factory_home, send_id=send_id).writer_state == "working"
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (send_id, "next_step", None, "window")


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
