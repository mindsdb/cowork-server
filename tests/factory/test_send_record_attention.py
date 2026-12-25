"""A text send's record after its typing: the prompt that carries its text
reads it, its reading turn's end answers it, leaves it Finished without
answering or moves it to Needs attention, and the user's Retry, Ask again
and Resolve act on a stalled one. Every move stores a ``send_record.changed``
event. The timed checks run on a clock each test passes in
(``settle_due_sends``)."""

from datetime import UTC, datetime, timedelta

import pytest
from sqlmodel import select

from cowork import app_secret
from cowork.api.v1.permissions import WindowProof
from cowork.factory import events, send_records
from cowork.factory.contract import (
    FACTORY_SEND_RECORD_PATH,
    FACTORY_SEND_RECORD_RESOLVE_PATH,
    FACTORY_SEND_RECORD_TAKEN_PATH,
    FACTORY_SEND_RECORDS_PATH,
    STOP_NOW_PATH,
    STOP_OBSERVATION_PATH,
    TRAY_QUEUED_CHECK_SECONDS,
    TRAY_SUBMIT_CHECK_SECONDS,
    HostedTabExit,
)
from cowork.factory.event_stream import append_event
from cowork.factory.hosted_tabs import record_exit, set_visibility
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactoryEventRow, FactorySendRecordRow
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
    hook,
    hook_capability,
    launch,
    list_turn,
    lose_hooks,
    ready_writer,
    set_state,
)

SUBMIT = timedelta(seconds=TRAY_SUBMIT_CHECK_SECONDS)
QUEUED = timedelta(seconds=TRAY_QUEUED_CHECK_SECONDS)
RECORD = "rec_" + "0" * 32
OTHER_RECORD = "rec_" + "1" * 32
TEXT = "Run the flaky login test again."
OTHER = "0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d"


@pytest.fixture
def writer(*, factory_home, library_api, handoff_held):
    """The writer's first turn ended: it is idle, and its hooks reach the sidecar. Its hook capability."""
    run_factory_migrations(db_uri=factory_home.db_uri)
    seq = ready_writer(db_uri=factory_home.db_uri)
    capability = hook_capability(db_uri=factory_home.db_uri, seq=seq)
    hook(capability=capability, kind="SessionStart", source="startup")
    hook(capability=capability, kind="UserPromptSubmit", prompt="Write the clock report.", prompt_id="p-0")
    hook(capability=capability, kind="Stop", last_assistant_message="Saved it.")
    set_state(db_uri=factory_home.db_uri, state="idle")
    return capability


@pytest.fixture
def hookless(*, factory_home, library_api, handoff_held):
    """The hook capability of a writer none of whose hooks has reached the sidecar."""
    run_factory_migrations(db_uri=factory_home.db_uri)
    seq = ready_writer(db_uri=factory_home.db_uri)
    return hook_capability(db_uri=factory_home.db_uri, seq=seq)


def _put(*, client, body: dict, record_id: str = RECORD, headers=MAIN):
    return client.put(FACTORY_SEND_RECORD_PATH.replace("{record_id}", record_id), json=body, headers=headers)


def _queued(*, box: str = "chat_view", text: str = TEXT, retry: bool = False) -> dict:
    return {"state": "queued", "session_id": WRITER, "box": box, "text": text, "retry": retry}


def _over_a_clear_box(**fields) -> dict:
    """The ``queued`` write of a tab whose input box reads clear."""
    return {**_queued(), "screen": {"session_id": WRITER, "turn": None, "box": "clear"}, **fields}


def _written(*, box: str = "chat_view", entered_at: datetime | None = None, **fields) -> dict:
    return {
        "state": "written", "session_id": WRITER, "box": box,
        "entered_at": (entered_at or datetime.now(UTC)).isoformat(), **fields,
    }


def _resolve(*, client, record_id: str = RECORD, headers=MAIN):
    return client.post(FACTORY_SEND_RECORD_RESOLVE_PATH.replace("{record_id}", record_id), headers=headers)


def _stored(*, factory_home, record_id: str = RECORD) -> FactorySendRecordRow:
    with read_transaction(db_uri=factory_home.db_uri) as session:
        return session.get(FactorySendRecordRow, record_id)


def _state(*, factory_home, record_id: str = RECORD) -> tuple[str, str | None]:
    stored = _stored(factory_home=factory_home, record_id=record_id)
    return stored.state, stored.reason


def _events(*, factory_home) -> list[tuple[str, str, str, str | None, str]]:
    """Each stored send_record.changed event: its record, box, state, reason and source."""
    with read_transaction(db_uri=factory_home.db_uri) as session:
        rows = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.kind == "send_record.changed",
        ).order_by(FactoryEventRow.seq)).all()
    return [
        (row.data["record_id"], row.data["box"], row.data["state"], row.data.get("reason"), row.source)
        for row in rows
    ]


def _typed(*, library_api, box: str = "chat_view", record_id: str = RECORD, entered_at: datetime | None = None,
           text: str = TEXT) -> datetime:
    """A record typed into the idle writer, which no prompt carried yet; Cowork's Enter."""
    entered = entered_at or datetime.now(UTC)
    assert _put(client=library_api, body=_queued(box=box, text=text), record_id=record_id).json()["delivered"] == (
        "to_type"
    )
    written = _put(client=library_api, body=_written(box=box, entered_at=entered), record_id=record_id)
    assert written.json()["record"]["state"] == "written", written.text
    return entered


def _read(*, library_api, capability, box: str = "chat_view", record_id: str = RECORD,
          prompt_id: str = "p-1") -> None:
    """A record the writer's prompt ``prompt_id`` read: its reading turn runs."""
    _typed(library_api=library_api, box=box, record_id=record_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=TEXT, prompt_id=prompt_id)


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


def test_a_written_record_no_prompt_carries_needs_attention_30_seconds_after_coworks_enter(
    *, factory_home, library_api, writer,
):
    entered = _typed(library_api=library_api)
    stored = _stored(factory_home=factory_home)
    assert (stored.check_due_at, stored.text) == (entered + SUBMIT, TEXT)
    assert _events(factory_home=factory_home) == [(RECORD, "chat_view", "written", None, "window")]
    assert settle_due_sends(db_uri=factory_home.db_uri, now=entered + SUBMIT - timedelta(seconds=1)) == 0
    assert _state(factory_home=factory_home) == ("written", None)
    assert settle_due_sends(db_uri=factory_home.db_uri, now=entered + SUBMIT) == 1
    assert _state(factory_home=factory_home) == ("needs_attention", "typed_not_sent")
    assert _events(factory_home=factory_home)[-1] == (RECORD, "chat_view", "needs_attention", "typed_not_sent", "sidecar")
    # It keeps its text for the user's Retry, and a second pass moves nothing.
    assert _stored(factory_home=factory_home).text == TEXT
    assert settle_due_sends(db_uri=factory_home.db_uri, now=entered + 2 * SUBMIT) == 0


def test_a_record_typed_at_the_next_step_of_a_running_turn_gets_its_check_at_that_turns_end(
    *, factory_home, library_api, writer,
):
    hook(capability=writer, kind="UserPromptSubmit", prompt="Keep going.", prompt_id="p-1")
    set_state(db_uri=factory_home.db_uri, state="working")
    queued = _put(client=library_api, body=_queued(), headers=MAIN)
    assert queued.json()["delivered"] == "to_type", queued.text
    entered = datetime.now(UTC)
    assert _put(client=library_api, body=_written(entered_at=entered)).json()["record"]["state"] == "written"
    # The running turn holds the typed text at its next step: no check yet.
    assert _stored(factory_home=factory_home).check_due_at is None
    assert settle_due_sends(db_uri=factory_home.db_uri, now=entered + 10 * SUBMIT) == 0
    hook(capability=writer, kind="Stop", last_assistant_message="Done with that.", prompt_id="p-1")
    ended = _stored(factory_home=factory_home).check_due_at
    assert ended is not None and ended >= entered + SUBMIT
    assert settle_due_sends(db_uri=factory_home.db_uri, now=ended - timedelta(seconds=1)) == 0
    assert settle_due_sends(db_uri=factory_home.db_uri, now=ended) == 1
    assert _state(factory_home=factory_home) == ("needs_attention", "typed_not_sent")


@pytest.mark.parametrize("cause", UNCONFIRMABLE_CAUSES)
@pytest.mark.parametrize("state", ["idle", "working"])
def test_a_record_for_a_writer_whose_hooks_cant_confirm_it_is_never_typed_not_sent(
    *, factory_home, library_api, hookless, cause, state,
):
    lose_hooks(db_uri=factory_home.db_uri, cause=cause, state=state)
    answer = _put(client=library_api, body=_over_a_clear_box()).json()
    if state == "working":
        # It waits for the turn's end, and the user's Send now types it into the turn.
        assert (answer["delivered"], answer["record"]["reason"]) == ("queued", "no_input_state")
        answer = _put(client=library_api, body=_over_a_clear_box(send_now=True)).json()
    assert answer["delivered"] == "to_type"
    # Cowork's Enter, then the same write again.
    for _ in range(2):
        written = _put(client=library_api, body=_written())
        assert written.json()["record"]["state"] == "written", written.text
        assert _stored(factory_home=factory_home).check_due_at is None
    list_turn(db_uri=factory_home.db_uri, turn_index=1)
    assert _stored(factory_home=factory_home).check_due_at is None
    # The user trusts the hooks later: another turn's end says nothing of the record.
    hook(capability=hookless, kind="UserPromptSubmit", prompt="Another task.", prompt_id="p-1")
    hook(capability=hookless, kind="Stop", last_assistant_message="Done.", prompt_id="p-1")
    assert _stored(factory_home=factory_home).check_due_at is None
    assert settle_due_sends(db_uri=factory_home.db_uri, now=datetime.now(UTC) + timedelta(days=1)) == 0
    assert _state(factory_home=factory_home) == ("written", None)


def test_the_end_of_an_earlier_turn_gives_a_record_typed_at_an_idle_writer_no_check(
    *, factory_home, library_api, writer,
):
    """The hooks missed that turn's end and then report it late, after they work again."""
    hook(capability=writer, kind="UserPromptSubmit", prompt="Keep going.", prompt_id="p-1")
    lose_hooks(db_uri=factory_home.db_uri, cause="no_hooks", state="idle")
    typed = _put(client=library_api, body=_over_a_clear_box()).json()
    assert (typed["delivered"], typed["writer_state"]) == ("to_type", "idle")
    _put(client=library_api, body=_written()).raise_for_status()
    hook(capability=writer, kind="Stop", last_assistant_message="Done with that.", prompt_id="p-1")
    assert _stored(factory_home=factory_home).check_due_at is None
    assert settle_due_sends(db_uri=factory_home.db_uri, now=datetime.now(UTC) + timedelta(days=1)) == 0
    assert _state(factory_home=factory_home) == ("written", None)


@pytest.mark.parametrize("quitting", [False, True])
@pytest.mark.parametrize("state", ["idle", "working"])
def test_the_end_of_a_launch_asks_the_user_about_a_record_no_hook_could_confirm(
    *, factory_home, library_api, hookless, state, quitting,
):
    """The agent may have read it, and nothing else would ever settle it once the agent is gone."""
    lose_hooks(db_uri=factory_home.db_uri, cause="no_hooks", state=state)
    typed = _put(client=library_api, body=_over_a_clear_box(send_now=state == "working")).json()
    assert typed["delivered"] == "to_type", typed
    _put(client=library_api, body=_written()).raise_for_status()
    assert _state(factory_home=factory_home) == ("written", None)
    record_exit(db_uri=factory_home.db_uri, session_id=WRITER, exited=HostedTabExit(
        quitting=quitting, pid=4242, exit_code=None if quitting else 1,
    ))
    reached, reason = _state(factory_home=factory_home)
    assert reached == "needs_attention" and reason == ("writer_interrupted" if quitting else "writer_ended")


@pytest.mark.parametrize("how", ["exit", "quit", "relaunch"])
def test_the_end_of_a_launch_says_a_record_typed_under_its_last_turn_was_not_sent(
    *, factory_home, library_api, writer, how,
):
    """No prompt carried it, and Claude Code's queue went with its process."""
    hook(capability=writer, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    assert _put(client=library_api, body=_queued()).json()["writer_state"] == "working"
    _put(client=library_api, body=_written()).raise_for_status()
    assert (_state(factory_home=factory_home), _stored(factory_home=factory_home).check_due_at) == (("written", None), None)
    if how == "relaunch":
        launch(db_uri=factory_home.db_uri)
    else:
        record_exit(db_uri=factory_home.db_uri, session_id=WRITER, exited=HostedTabExit(
            quitting=how == "quit", pid=4242, exit_code=None if how == "quit" else 1,
        ))
    settle_due_sends(db_uri=factory_home.db_uri, now=datetime.now(UTC) + SUBMIT)
    assert _state(factory_home=factory_home) == ("needs_attention", "typed_not_sent")


@pytest.mark.parametrize("quitting", [False, True])
def test_the_end_of_a_launch_asks_the_user_about_a_record_whose_turn_ended_before_its_hooks_went_off(
    *, factory_home, library_api, writer, quitting,
):
    """Claude Code ran the queued record in a turn no hook reported, so the agent may have read it."""
    hook(capability=writer, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    assert _put(client=library_api, body=_queued()).json()["writer_state"] == "working"
    _put(client=library_api, body=_written()).raise_for_status()
    hook(capability=writer, kind="Stop", last_assistant_message="Done.", prompt_id="p-1")
    assert _stored(factory_home=factory_home).check_due_at is not None
    lose_hooks(db_uri=factory_home.db_uri, cause="all_hooks_off", state="working")
    assert settle_due_sends(db_uri=factory_home.db_uri, now=datetime.now(UTC) + SUBMIT) == 0
    assert (_state(factory_home=factory_home), _stored(factory_home=factory_home).check_due_at) == (("written", None), None)
    record_exit(db_uri=factory_home.db_uri, session_id=WRITER, exited=HostedTabExit(
        quitting=quitting, pid=4242, exit_code=None if quitting else 1,
    ))
    assert _state(factory_home=factory_home) == ("needs_attention", "writer_interrupted" if quitting else "writer_ended")


def test_a_record_whose_turns_prompt_came_between_its_enter_and_its_report_gets_its_check_at_that_turns_end(
    *, factory_home, library_api, writer,
):
    assert _put(client=library_api, body=_queued()).json()["delivered"] == "to_type"
    entered = datetime.now(UTC)
    hook(capability=writer, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    _put(client=library_api, body=_written(entered_at=entered, writer_state="working")).raise_for_status()
    assert _stored(factory_home=factory_home).check_due_at is None
    hook(capability=writer, kind="Stop", last_assistant_message="Done.", prompt_id="p-1")
    assert _stored(factory_home=factory_home).check_due_at is not None


@pytest.mark.parametrize("cause", UNCONFIRMABLE_CAUSES)
def test_a_record_typed_before_the_sidecar_learns_its_hooks_cant_confirm_it_drops_its_check(
    *, factory_home, library_api, hookless, cause,
):
    set_state(db_uri=factory_home.db_uri, state="starting", watch_level="none")
    entered = datetime.now(UTC)
    assert _put(client=library_api, body=_over_a_clear_box()).json()["delivered"] == "to_type"
    assert _put(client=library_api, body=_written(entered_at=entered)).status_code == 200
    assert _stored(factory_home=factory_home).check_due_at == entered + SUBMIT
    lose_hooks(db_uri=factory_home.db_uri, cause=cause)
    assert settle_due_sends(db_uri=factory_home.db_uri, now=entered + SUBMIT) == 0
    stored = _stored(factory_home=factory_home)
    assert (stored.state, stored.reason, stored.check_due_at) == ("written", None, None)


@pytest.mark.parametrize(("watch_level", "watch_cause"), [
    ("full", None), ("none", None), ("agent_list", "sidecar_restarted"),
])
def test_a_record_for_a_writer_whose_hooks_can_confirm_it_keeps_its_check(
    *, factory_home, library_api, hookless, watch_level, watch_cause,
):
    set_state(db_uri=factory_home.db_uri, state="idle", watch_level=watch_level, watch_cause=watch_cause)
    entered = datetime.now(UTC)
    assert _put(client=library_api, body=_over_a_clear_box()).json()["delivered"] == "to_type"
    assert _put(client=library_api, body=_written(entered_at=entered)).status_code == 200
    assert _stored(factory_home=factory_home).check_due_at == entered + SUBMIT
    assert settle_due_sends(db_uri=factory_home.db_uri, now=entered + SUBMIT) == 1
    assert _state(factory_home=factory_home) == ("needs_attention", "typed_not_sent")


def test_a_record_desktop_main_typed_into_a_turn_the_sidecar_missed_keeps_that_writer_state(
    *, factory_home, library_api, writer,
):
    answer = _put(client=library_api, body=_queued()).json()
    assert (answer["delivered"], answer["writer_state"]) == ("to_type", "idle")
    written = _put(client=library_api, body=_written(writer_state="working"))
    assert written.json()["record"]["state"] == "written", written.text
    assert _stored(factory_home=factory_home).writer_state == "working"


def test_a_record_typed_under_a_long_turn_is_read_by_the_prompt_after_that_turn(*, factory_home, library_api, writer):
    hook(capability=writer, kind="UserPromptSubmit", prompt="Keep going.", prompt_id="p-1")
    set_state(db_uri=factory_home.db_uri, state="working")
    assert _put(client=library_api, body=_queued()).json()["delivered"] == "to_type"
    entered = datetime.now(UTC) - timedelta(minutes=4)
    assert _put(client=library_api, body=_written(entered_at=entered)).json()["record"]["state"] == "written"
    hook(capability=writer, kind="Stop", last_assistant_message="Done with that.", prompt_id="p-1")
    hook(capability=writer, kind="UserPromptSubmit", prompt=TEXT, prompt_id="p-2")
    assert _state(factory_home=factory_home) == ("read", None)


def test_the_prompt_that_carries_the_text_reads_the_record_and_ends_its_check(*, factory_home, library_api, writer):
    entered = _typed(library_api=library_api)
    prompted = datetime.now(UTC)
    hook(capability=writer, kind="UserPromptSubmit", prompt=TEXT, prompt_id="p-1", received_at=prompted)
    stored = _stored(factory_home=factory_home)
    assert (stored.state, stored.reason, stored.read_at, stored.check_due_at, stored.text) == (
        "read", None, prompted, None, TEXT,
    )
    assert stored.reading_turn_index is not None
    assert _events(factory_home=factory_home)[-1] == (RECORD, "chat_view", "read", None, "sidecar")
    assert settle_due_sends(db_uri=factory_home.db_uri, now=entered + timedelta(days=1)) == 0


def test_a_late_prompt_reads_a_record_that_needs_attention_for_typed_not_sent(*, factory_home, library_api, writer):
    entered = _typed(library_api=library_api)
    settle_due_sends(db_uri=factory_home.db_uri, now=entered + SUBMIT)
    # However long the text waited in the input, the user's submit of it reads the record.
    hook(capability=writer, kind="UserPromptSubmit", prompt=TEXT, prompt_id="p-1",
         received_at=entered + timedelta(minutes=5))
    stored = _stored(factory_home=factory_home)
    assert (stored.state, stored.reason, stored.read_at) == ("read", None, entered + timedelta(minutes=5))
    assert _events(factory_home=factory_home)[-1] == (RECORD, "chat_view", "read", None, "sidecar")


def test_a_queued_record_needs_attention_10_minutes_after_the_later_of_its_queuing_and_the_last_turn_end(
    *, factory_home, library_api, writer,
):
    set_state(db_uri=factory_home.db_uri, state="waiting_outside")
    answer = _put(client=library_api, body=_queued()).json()
    assert (answer["delivered"], answer["record"]["reason"]) == ("queued", "no_input_state")
    stored = _stored(factory_home=factory_home)
    assert stored.check_due_at == stored.created_at + QUEUED
    # A release check that holds it again keeps the check.
    _put(client=library_api, body=_queued())
    assert _stored(factory_home=factory_home).check_due_at == stored.created_at + QUEUED
    # The writer's turn that ends after the queuing moves the check on.
    ended = stored.created_at + timedelta(minutes=4)
    hook(capability=writer, kind="UserPromptSubmit", prompt="Another task.", prompt_id="p-1",
         received_at=ended - timedelta(minutes=1))
    hook(capability=writer, kind="Stop", last_assistant_message="Done.", prompt_id="p-1", received_at=ended)
    assert _stored(factory_home=factory_home).check_due_at == ended + QUEUED
    assert settle_due_sends(db_uri=factory_home.db_uri, now=stored.created_at + QUEUED) == 0
    assert settle_due_sends(db_uri=factory_home.db_uri, now=ended + QUEUED - timedelta(seconds=1)) == 0
    assert settle_due_sends(db_uri=factory_home.db_uri, now=ended + QUEUED) == 1
    assert _state(factory_home=factory_home) == ("needs_attention", "queued_too_long")
    assert _stored(factory_home=factory_home).text == TEXT
    assert _events(factory_home=factory_home) == [(RECORD, "chat_view", "needs_attention", "queued_too_long", "sidecar")]
    # Desktop main's next release check, a queued write with no retry,
    # answers the record as it stands: it stays flagged, with no event.
    checked = _put(client=library_api, body=_queued()).json()
    assert (checked["delivered"], checked["record"]["state"], checked["record"]["reason"]) == (
        None, "needs_attention", "queued_too_long",
    )
    assert _state(factory_home=factory_home) == ("needs_attention", "queued_too_long")
    assert len(_events(factory_home=factory_home)) == 1


def test_a_record_queued_behind_the_users_dialog_never_needs_attention_until_its_reason_changes(
    *, factory_home, library_api, writer,
):
    set_state(db_uri=factory_home.db_uri, state="needs_you")
    assert _put(client=library_api, body=_queued()).json()["record"]["reason"] == "needs_you"
    assert _stored(factory_home=factory_home).check_due_at is None
    assert settle_due_sends(db_uri=factory_home.db_uri, now=datetime.now(UTC) + timedelta(days=1)) == 0
    assert _state(factory_home=factory_home) == ("queued", "needs_you")
    # The dialog closed and the writer still takes no text: the check starts at the change.
    set_state(db_uri=factory_home.db_uri, state="waiting_outside")
    before = datetime.now(UTC)
    _put(client=library_api, body=_queued())
    stored = _stored(factory_home=factory_home)
    assert stored.reason == "no_input_state" and before + QUEUED <= stored.check_due_at <= datetime.now(UTC) + QUEUED


@pytest.mark.parametrize("box", ["chat_view", "dock"])
def test_the_reading_turns_reply_answers_a_record_and_drops_its_text(*, factory_home, library_api, writer, box):
    """Chat and the coordinator's panel both show the turn's reply, so it answers a record from either box."""
    _read(library_api=library_api, capability=writer, box=box)
    hook(capability=writer, kind="Stop", last_assistant_message="It passes now.", prompt_id="p-1")
    stored = _stored(factory_home=factory_home)
    assert (stored.state, stored.reason, stored.text, stored.answered_at is not None) == ("answered", None, None, True)
    assert _events(factory_home=factory_home)[-1] == (RECORD, box, "answered", None, "sidecar")


@pytest.mark.parametrize("box", ["chat_view", "dock"])
def test_a_stop_with_no_answer_leaves_the_record_finished_unanswered(*, factory_home, library_api, writer, box):
    """The Stop has no reply, and a coordinator-panel record's writer sent the user no message."""
    _read(library_api=library_api, capability=writer, box=box)
    hook(capability=writer, kind="Stop", last_assistant_message="   ", prompt_id="p-1")
    stored = _stored(factory_home=factory_home)
    assert (stored.state, stored.reason, stored.text) == ("finished_unanswered", None, TEXT)
    assert _events(factory_home=factory_home)[-1] == (RECORD, box, "finished_unanswered", None, "sidecar")


def test_a_message_to_the_user_in_the_reading_turn_answers_a_panel_record(*, factory_home, library_api, writer):
    _read(library_api=library_api, capability=writer, box="dock")
    # Another agent's message, and the writer's message to another agent, answer nothing.
    _mail(factory_home=factory_home, session_id=OTHER)
    _mail(factory_home=factory_home, to=OTHER)
    assert _state(factory_home=factory_home) == ("read", None)
    _mail(factory_home=factory_home)
    stored = _stored(factory_home=factory_home)
    assert (stored.state, stored.text, stored.answered_at is not None) == ("answered", None, True)
    assert _events(factory_home=factory_home)[-1] == (RECORD, "dock", "answered", None, "sidecar")
    # The turn's Stop with no reply leaves the answer.
    hook(capability=writer, kind="Stop", last_assistant_message="   ", prompt_id="p-1")
    assert _state(factory_home=factory_home) == ("answered", None)


@pytest.mark.parametrize(("box", "state"), [("dock", "answered"), ("chat_view", "finished_unanswered")])
def test_a_stop_that_opens_the_coordinators_change_card_answers_a_panel_record(
    *, factory_home, library_api, writer, monkeypatch, box, state,
):
    """The card waits on the user as the turn's answer, so Ask again can't propose the same changes twice."""
    from cowork.factory import change_proposals

    monkeypatch.setattr(change_proposals, "open_completed_change_cards", lambda **_: True)
    _read(library_api=library_api, capability=writer, box=box)
    hook(capability=writer, kind="Stop", last_assistant_message="   ", prompt_id="p-1")
    stored = _stored(factory_home=factory_home)
    assert (stored.state, stored.answered_at is not None) == (state, state == "answered")
    assert _events(factory_home=factory_home)[-1] == (RECORD, box, state, None, "sidecar")


def test_a_message_to_the_user_answers_no_chat_record(*, factory_home, library_api, writer):
    _read(library_api=library_api, capability=writer)
    _mail(factory_home=factory_home)
    assert _state(factory_home=factory_home) == ("read", None)
    hook(capability=writer, kind="Stop", last_assistant_message="   ", prompt_id="p-1")
    assert _state(factory_home=factory_home) == ("finished_unanswered", None)


def test_the_stop_looks_back_for_a_message_to_the_user_the_mail_join_missed(
    *, factory_home, library_api, writer, monkeypatch,
):
    _read(library_api=library_api, capability=writer, box="dock")
    monkeypatch.setattr(send_records, "answer_records_with_mail", lambda **_: None)
    _mail(factory_home=factory_home)
    assert _state(factory_home=factory_home) == ("read", None)
    hook(capability=writer, kind="Stop", last_assistant_message="   ", prompt_id="p-1")
    assert _state(factory_home=factory_home) == ("answered", None)


def test_a_message_to_the_user_before_the_reading_turn_answers_nothing(*, factory_home, library_api, writer):
    _mail(factory_home=factory_home)
    _read(library_api=library_api, capability=writer, box="dock")
    assert _state(factory_home=factory_home) == ("read", None)
    hook(capability=writer, kind="Stop", last_assistant_message="   ", prompt_id="p-1")
    assert _state(factory_home=factory_home) == ("finished_unanswered", None)


def _interrupt(*, writer, **_) -> None:
    """An abort Claude Code pins on the system, not the user's own Esc."""
    hook(capability=writer, kind="Interrupt", reason="other", source="system", prompt_id="p-1")


def _cowork_stop(*, factory_home, library_api, **_) -> None:
    set_state(db_uri=factory_home.db_uri, state="working")
    _stop_now(library_api=library_api)


def _failure(*, writer, **_) -> None:
    hook(capability=writer, kind="StopFailure", error="server_error", prompt_id="p-1")


def _limit(*, writer, **_) -> None:
    hook(capability=writer, kind="StopFailure", error="rate_limit", prompt_id="p-1")


def _turn_error(*, factory_home, **_) -> None:
    """A writer's turn end that reports an error."""
    append_event(db_uri=factory_home.db_uri, event=events.TurnEnded(
        user_id=OWNER, project_id=PROJECT, session_id=WRITER, harness="claude_code", work_item_id="wi_12",
        source="hook", prompt_id="p-1", data=events.TurnEndedData(
            turn_index=_stored(factory_home=factory_home).reading_turn_index, reason="failed",
        ),
    ))


def _end_agent(*, factory_home, **_) -> None:
    end_session(db_uri=factory_home.db_uri, session_id=WRITER)


def _app_quit(*, factory_home, **_) -> None:
    record_exit(db_uri=factory_home.db_uri, session_id=WRITER, exited=HostedTabExit(quitting=True, pid=4242))


def _kill(*, factory_home, **_) -> None:
    """A kill -9 of the writer's process: the launcher stores ``failed`` and then ``session.ended``."""
    record_exit(db_uri=factory_home.db_uri, session_id=WRITER, exited=HostedTabExit(
        quitting=False, pid=4242, exit_code=137,
    ))


@pytest.mark.parametrize("box", ["chat_view", "dock"])
@pytest.mark.parametrize(("end", "reason"), [
    (_interrupt, "writer_interrupted"),
    (_cowork_stop, "writer_stopped"),
    (_failure, "writer_failed"),
    (_limit, "writer_limited"),
    (_turn_error, "turn_error"),
    (_end_agent, "writer_ended"),
    (_kill, "writer_ended"),
    (_app_quit, "writer_interrupted"),
], ids=["interrupt", "cowork_stop", "failed", "limit", "turn_error", "end_agent", "kill", "app_quit"])
def test_a_reading_turn_that_ends_without_its_answer_moves_the_record_to_needs_attention(
    *, factory_home, library_api, writer, end, reason, box,
):
    _read(library_api=library_api, capability=writer, box=box)
    end(factory_home=factory_home, library_api=library_api, writer=writer)
    stored = _stored(factory_home=factory_home)
    assert (stored.state, stored.reason, stored.text) == ("needs_attention", reason, TEXT)
    assert _events(factory_home=factory_home)[-1] == (RECORD, box, "needs_attention", reason, "sidecar")


def test_a_record_whose_written_write_never_landed_needs_attention_when_the_writer_ends(
    *, factory_home, library_api, writer,
):
    """The prompt's hook marked the queued record, and the writer ended before desktop main's written write."""
    assert _put(client=library_api, body=_queued()).json()["delivered"] == "to_type"
    hooked = datetime.now(UTC)
    hook(capability=writer, kind="UserPromptSubmit", prompt=TEXT, prompt_id="p-1", received_at=hooked)
    assert _state(factory_home=factory_home) == ("queued", None)
    # Its 10-minute check waits on no written write once a prompt carried it.
    assert settle_due_sends(db_uri=factory_home.db_uri, now=hooked + 2 * QUEUED) == 0
    _end_agent(factory_home=factory_home)
    stored = _stored(factory_home=factory_home)
    assert (stored.state, stored.reason, stored.written_at, stored.read_at, stored.text) == (
        "needs_attention", "writer_ended", hooked, hooked, TEXT,
    )


def test_a_written_record_no_prompt_carried_waits_for_its_check_at_the_writers_end(
    *, factory_home, library_api, writer,
):
    entered = _typed(library_api=library_api)
    _end_agent(factory_home=factory_home)
    assert _state(factory_home=factory_home) == ("written", None)
    settle_due_sends(db_uri=factory_home.db_uri, now=entered + SUBMIT)
    assert _state(factory_home=factory_home) == ("needs_attention", "typed_not_sent")


def test_an_answered_record_never_moves_again(*, factory_home, library_api, writer):
    _read(library_api=library_api, capability=writer)
    hook(capability=writer, kind="Stop", last_assistant_message="It passes now.", prompt_id="p-1")
    assert _state(factory_home=factory_home) == ("answered", None)
    changes = _events(factory_home=factory_home)
    hook(capability=writer, kind="StopFailure", error="server_error", prompt_id="p-1")
    _mail(factory_home=factory_home)
    settle_due_sends(db_uri=factory_home.db_uri, now=datetime.now(UTC) + timedelta(days=1))
    # Neither Retry nor Resolve takes it, and desktop main's repeat of its written write answers it as it stands.
    refused = _put(client=library_api, body=_queued())
    assert (refused.status_code, refused.json()) == (409, {"detail": "send_record_closed"})
    resolved = _resolve(client=library_api)
    assert (resolved.status_code, resolved.json()) == (409, {"detail": "send_record_not_open"})
    repeat = _put(client=library_api, body=_written())
    assert (repeat.status_code, repeat.json()["record"]["state"]) == (200, "answered")
    _end_agent(factory_home=factory_home)
    assert _state(factory_home=factory_home) == ("answered", None)
    assert _events(factory_home=factory_home) == changes


def test_a_closed_tab_moves_no_record(*, factory_home, library_api, writer):
    _read(library_api=library_api, capability=writer)
    _typed(library_api=library_api, record_id=OTHER_RECORD, text="Second words.")
    changes = _events(factory_home=factory_home)
    set_visibility(db_uri=factory_home.db_uri, session_id=WRITER, tab_open=False)
    assert [_state(factory_home=factory_home, record_id=record_id)[0] for record_id in (RECORD, OTHER_RECORD)] == [
        "read", "written",
    ]
    assert _events(factory_home=factory_home) == changes


def _needs_attention(*, factory_home, library_api, writer, box: str) -> None:
    entered = _typed(library_api=library_api, box=box)
    settle_due_sends(db_uri=factory_home.db_uri, now=entered + SUBMIT)


def _finished(*, factory_home, library_api, writer, box: str) -> None:
    _read(library_api=library_api, capability=writer, box=box)
    hook(capability=writer, kind="Stop", last_assistant_message="   ", prompt_id="p-1")


STALLED = [_needs_attention, _finished]
STALLED_IDS = ["needs_attention", "finished_unanswered"]


@pytest.mark.parametrize("box", ["chat_view", "dock"])
@pytest.mark.parametrize("stalled", STALLED, ids=STALLED_IDS)
def test_retry_types_a_stalled_record_again_under_the_same_id(*, factory_home, library_api, writer, stalled, box):
    stalled(factory_home=factory_home, library_api=library_api, writer=writer, box=box)
    first = _stored(factory_home=factory_home)
    retried = _put(client=library_api, body=_queued(box=box, retry=True))
    assert retried.status_code == 200, retried.text
    answer = retried.json()
    assert (answer["delivered"], answer["writer_state"], answer["record"]["record_id"], answer["record"]["state"]) == (
        "to_type", "idle", RECORD, "queued",
    )
    stored = _stored(factory_home=factory_home)
    assert (stored.reason, stored.text, stored.written_at, stored.typed_at, stored.reading_turn_index,
            stored.read_at, stored.text_sha256) == (None, TEXT, None, None, None, None, None)
    assert stored.created_at == first.created_at
    assert stored.check_due_at is not None and stored.check_due_at > first.updated_at
    assert _events(factory_home=factory_home)[-1] == (RECORD, box, "queued", None, "window")

    # The new typing is written and read as a first one.
    entered = _typed_again(library_api=library_api, box=box)
    assert _stored(factory_home=factory_home).check_due_at == entered + SUBMIT
    hook(capability=writer, kind="UserPromptSubmit", prompt=TEXT, prompt_id="p-5")
    assert _state(factory_home=factory_home) == ("read", None)
    # A Retry of a record no longer stalled is refused.
    refused = _put(client=library_api, body=_queued(box=box, retry=True))
    assert (refused.status_code, refused.json()) == (409, {"detail": "send_record_closed"})


def _typed_again(*, library_api, box: str) -> datetime:
    entered = datetime.now(UTC)
    written = _put(client=library_api, body=_written(box=box, entered_at=entered))
    assert written.json()["record"]["state"] == "written", written.text
    return entered


def test_a_retry_the_writer_holds_waits_in_the_queue_with_its_check(*, factory_home, library_api, writer):
    _needs_attention(factory_home=factory_home, library_api=library_api, writer=writer, box="chat_view")
    set_state(db_uri=factory_home.db_uri, state="needs_you")
    answer = _put(client=library_api, body=_queued(retry=True)).json()
    assert (answer["delivered"], answer["record"]["state"], answer["record"]["reason"]) == (
        "queued", "queued", "needs_you",
    )
    assert _stored(factory_home=factory_home).check_due_at is None


@pytest.mark.parametrize("stalled", STALLED, ids=STALLED_IDS)
def test_resolve_closes_a_stalled_record_and_drops_its_text(*, factory_home, library_api, writer, stalled):
    stalled(factory_home=factory_home, library_api=library_api, writer=writer, box="dock")
    reason = _stored(factory_home=factory_home).reason
    resolved = _resolve(client=library_api)
    assert resolved.status_code == 200, resolved.text
    row = resolved.json()
    assert (row["record_id"], row["state"], row["reason"], row["text"]) == (RECORD, "resolved", reason, None)
    assert datetime.fromisoformat(row["resolved_at"]) > datetime.now(UTC) - timedelta(seconds=5)
    assert _stored(factory_home=factory_home).text is None
    assert _events(factory_home=factory_home)[-1] == (RECORD, "dock", "resolved", reason, "window")
    # Resolve again answers it as it stands, and nothing moves it after.
    changes = _events(factory_home=factory_home)
    again = _resolve(client=library_api)
    assert (again.status_code, again.json()) == (200, row)
    refused = _put(client=library_api, body=_queued(box="dock"))
    assert (refused.status_code, refused.json()) == (409, {"detail": "send_record_closed"})
    hook(capability=writer, kind="UserPromptSubmit", prompt=TEXT, prompt_id="p-7")
    settle_due_sends(db_uri=factory_home.db_uri, now=datetime.now(UTC) + timedelta(days=1))
    assert _state(factory_home=factory_home) == ("resolved", reason)
    assert _events(factory_home=factory_home) == changes


def test_resolve_refuses_a_record_outside_the_stalled_states_and_one_the_owner_does_not_hold(
    *, factory_home, library_api, writer,
):
    set_state(db_uri=factory_home.db_uri, state="needs_you")
    _put(client=library_api, body=_queued())
    set_state(db_uri=factory_home.db_uri, state="idle")
    _typed(library_api=library_api, record_id=OTHER_RECORD, text="Second words.")
    for record_id in (RECORD, OTHER_RECORD):
        refused = _resolve(client=library_api, record_id=record_id)
        assert (refused.status_code, refused.json()) == (409, {"detail": "send_record_not_open"}), record_id
    hook(capability=writer, kind="UserPromptSubmit", prompt="Second words.", prompt_id="p-1")
    assert _state(factory_home=factory_home, record_id=OTHER_RECORD) == ("read", None)
    refused = _resolve(client=library_api, record_id=OTHER_RECORD)
    assert (refused.status_code, refused.json()) == (409, {"detail": "send_record_not_open"})
    for record_id in ("rec_" + "2" * 32, "rec_1", "snd_" + "0" * 32):
        missing = _resolve(client=library_api, record_id=record_id)
        assert (missing.status_code, missing.json()) == (404, {"detail": "not_found"}), record_id
    hook(capability=writer, kind="Stop", last_assistant_message="   ", prompt_id="p-1")
    with write_transaction(db_uri=factory_home.db_uri) as session:
        stored = session.get(FactorySendRecordRow, OTHER_RECORD)
        stored.owner_user_id = "someone-else"
        session.add(stored)
    elsewhere = _resolve(client=library_api, record_id=OTHER_RECORD)
    assert (elsewhere.status_code, elsewhere.json()) == (404, {"detail": "not_found"})


def test_resolve_needs_the_window_proof_and_the_launch_app_secret(*, factory_home, library_api, writer):
    _needs_attention(factory_home=factory_home, library_api=library_api, writer=writer, box="chat_view")
    without_proof = {key: value for key, value in MAIN.items() if key != app_secret.WINDOW_PROOF_HEADER}
    refused = _resolve(client=library_api, headers=without_proof)
    assert (refused.status_code, refused.json()) == (403, {"detail": WindowProof.REFUSAL})
    refused = _resolve(client=library_api, headers=WINDOW)
    assert (refused.status_code, refused.json()) == (403, {"detail": "app_secret_required"})
    assert _state(factory_home=factory_home) == ("needs_attention", "typed_not_sent")


def test_the_list_returns_the_sessions_records_after_their_typing_with_their_text(
    *, factory_home, library_api, writer,
):
    def listed(session_id: str = WRITER) -> list[tuple[str, str, str | None, str | None]]:
        response = library_api.get(FACTORY_SEND_RECORDS_PATH, params={"session_id": session_id})
        assert response.status_code == 200, response.text
        return [(row["record_id"], row["state"], row["reason"], row["text"]) for row in response.json()["records"]]

    stalled = "rec_" + "2" * 32
    answered = "rec_" + "3" * 32
    held = "rec_" + "4" * 32
    entered = _typed(library_api=library_api, record_id=stalled, text="First words.")
    settle_due_sends(db_uri=factory_home.db_uri, now=entered + SUBMIT)
    _typed(library_api=library_api, record_id=answered)
    hook(capability=writer, kind="UserPromptSubmit", prompt=TEXT, prompt_id="p-1")
    hook(capability=writer, kind="Stop", last_assistant_message="It passes now.", prompt_id="p-1")
    _typed(library_api=library_api, record_id=RECORD, text="Third words.")
    set_state(db_uri=factory_home.db_uri, state="needs_you")
    _put(client=library_api, body=_queued(text="Held words."), record_id=held)
    assert _state(factory_home=factory_home, record_id=answered) == ("answered", None)
    # Oldest first: a queued, answered or resolved record is no row of the list.
    assert listed() == [
        (stalled, "needs_attention", "typed_not_sent", "First words."), (RECORD, "written", None, "Third words."),
    ]
    _resolve(client=library_api, record_id=stalled)
    assert listed() == [(RECORD, "written", None, "Third words.")]
    assert listed(session_id=OTHER) == []
    with write_transaction(db_uri=factory_home.db_uri) as session:
        stored = session.get(FactorySendRecordRow, RECORD)
        stored.owner_user_id = "someone-else"
        session.add(stored)
    assert listed() == []
    missing = library_api.get(FACTORY_SEND_RECORDS_PATH)
    assert (missing.status_code, missing.json()) == (422, {"detail": "invalid_argument"})


def test_a_take_of_a_typed_record_keeps_its_text_for_the_retry(*, factory_home, library_api, writer):
    _typed(library_api=library_api)
    taken = library_api.post(FACTORY_SEND_RECORD_TAKEN_PATH.replace("{record_id}", RECORD), headers=MAIN)
    assert (taken.status_code, taken.json()["text"], taken.json()["taken_at"]) == (200, TEXT, None)
    assert _stored(factory_home=factory_home).text == TEXT
