"""A Pause's note on a Claude Code agent: Stopping until the running turn ends, one typing of the fixed text,
and Stopped when the turn it opened ends (cowork.factory.session_wrap_up). The key that ends the running turn first is
in test_wrap_up_interrupt.py; here the turn mostly ends on its own before that key goes."""

from datetime import UTC, datetime, timedelta

import pytest
from sqlmodel import Session, create_engine, select

from cowork.factory import events, library, session_wrap_up, stop_commands
from cowork.factory.contract import STOP_ALL_NOW_PATH, STOP_NOW_PATH, STOP_READY_PATH, WRAP_UP_TEXT
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.models import FactoryEventRow, FactorySessionRow, FactoryTurnRecordRow, LibraryPageRow
from cowork.factory.records import launch_pick
from cowork.factory.session_resume import preview_resume
from tests.factory.test_stop_commands import HEADERS, agent, desktop, observe  # noqa: F401  (fixture)
from tests.factory.waiting_pause import waiting_pause


@pytest.fixture
def no_retry_wait(monkeypatch):
    """Let the next stop-ready poll claim a wrap-up a receipt sent back to ready, with no 10 second wait."""
    monkeypatch.setattr(session_wrap_up, "WRAP_UP_RETRY_AFTER", timedelta(0))


def _row(uri: str, session_id: str) -> dict:
    with Session(create_engine(uri)) as db:
        return db.get(FactorySessionRow, session_id).projection


def _stop(client, session_id: str, how: str = "wrap_up"):
    response = client.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": session_id, "how": how})
    assert response.status_code == 200, response.text
    return response.json()


def _ready(client):
    return client.post(STOP_READY_PATH, headers=HEADERS).json()


def _turn(uri: str, scope: dict, index: int, *, opened_by: str = "user", prompt: str = "work") -> None:
    append_event(db_uri=uri, event=events.TurnStarted(
        **scope, source="hook", harness_session_id="conversation",
        data=events.TurnStartedData(turn_index=index, prompt=prompt, opened_by=opened_by),
    ))


def _end(uri: str, scope: dict, index: int, *, background: int = 0, at: datetime | None = None) -> None:
    tasks = events.BackgroundTasks(count=background) if background else None
    append_event(db_uri=uri, event=events.TurnEnded(
        **scope, source="hook", harness_session_id="conversation", at=at,
        data=events.TurnEndedData(turn_index=index, reason="stop", background_tasks=tasks),
    ))


def _card(uri: str, scope: dict, version: int = 1) -> None:
    append_event(db_uri=uri, event=events.ResumeCardWritten(
        **scope, data=events.ResumeCardWrittenData(page_id="page-1", version=version),
    ))


def _stopped(uri: str) -> list[tuple[str, str, bool]]:
    return [(r.session_id, r.data["how"], r.data.get("wrote_note", False))
            for r in events_after(db_uri=uri, after=0) if r.kind == "stopped"]


def _type_once(client, uri: str, scope: dict, index: int) -> dict:
    """Desktop main's part: claim the ready wrap-up, take the grant, type, report the receipt."""
    command = _typed(client, scope)
    _turn(uri, scope, index, opened_by="wrap_up", prompt=WRAP_UP_TEXT)
    return command


def _typed(client, scope: dict) -> dict:
    """Claim the ready wrap-up and report its text typed, with no turn started yet."""
    command, = _ready(client)["commands"]
    assert (command["session_id"], command["how"], command["force"]) == (scope["session_id"], "wrap_up", False)
    assert observe(client, command, "authorized").status_code == 204
    assert observe(client, command, "dispatched").status_code == 204
    return command


def _phase(uri: str, session_id: str) -> str:
    return _row(uri, session_id)["stop_attempt"]["phase"]


def _ask(uri: str, scope: dict, ask_id: str) -> None:
    append_event(db_uri=uri, event=events.AskOpened(**scope, source="hook", data=events.AskOpenedData(
        ask_id=ask_id, kind="permission", summary="Write probe.txt", tool_name="Write", tool_use_id=f"tool-{ask_id}",
        answerable_in=["inbox", "tab"],
    )))


def _sign_off(uri: str, scope: dict, ask_id: str) -> None:
    _open_sign_off(uri=uri, scope=scope, ask_id=ask_id)
    _end(uri, scope, 1)


def _open_sign_off(*, uri: str, scope: dict, ask_id: str) -> None:
    append_event(db_uri=uri, event=events.AskOpened(**scope, source="mcp", data=events.AskOpenedData(
        ask_id=ask_id, kind="sign_off", summary="Start Build?", answerable_in=["inbox"],
    )))


def _answer(uri: str, scope: dict, ask_id: str) -> None:
    with Session(create_engine(uri)) as db:
        opened = db.exec(select(FactoryEventRow.seq).where(
            FactoryEventRow.kind == "ask.opened", FactoryEventRow.session_id == scope["session_id"],
        )).one()
    append_event(db_uri=uri, event=events.AskAnswered(**scope, source="hook", data=events.AskAnsweredData(
        ask_id=ask_id, opened_seq=opened, decision="allow", answered_in="tab",
    )))


def test_a_pause_that_waits_holds_a_working_agent_until_its_turn_ends_then_types_once_and_stops_with_its_note(
    desktop, factory_home,
):
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    assert waiting_pause(uri=uri, session_id="build").commands == []
    assert _ready(desktop)["pending"] is True
    row = _row(uri, "build")
    assert (row["state"], row["line_code"], row["action_code"]) == ("stopping", "stopping_wrap_up", "stop_now")
    assert _ready(desktop)["commands"] == []
    _end(uri, scope, 1)
    assert _row(uri, "build")["state"] == "stopping"
    _type_once(desktop, uri, scope, 2)
    assert _ready(desktop)["commands"] == []
    assert _row(uri, "build")["state"] == "stopping"
    _card(uri, scope)
    _end(uri, scope, 2)
    row = _row(uri, "build")
    assert (row["state"], row["line_code"], row["action_code"]) == ("stopped", "stopped_wrote_note", "resume")
    assert _stopped(uri) == [("build", "wrap_up", True)]


def test_a_wrap_up_turn_without_the_card_reads_stopped_no_note(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    _stop(desktop, "build")
    _end(uri, scope, 1)
    _type_once(desktop, uri, scope, 2)
    _end(uri, scope, 2)
    assert _row(uri, "build")["line_code"] == "stopped_no_note"
    assert _stopped(uri) == [("build", "wrap_up", False)]


def test_stop_on_an_idle_agent_stops_it_with_nothing_typed(desktop, factory_home):
    uri = factory_home.db_uri
    agent(uri, "idle", state="idle")
    reply = _stop(desktop, "idle")
    assert reply["commands"] == []
    row = _row(uri, "idle")
    assert (row["state"], row["line_code"]) == ("stopped", "stopped")
    assert _stopped(uri) == [("idle", "wrap_up", False)]


@pytest.mark.parametrize("resumed", [True, False], ids=["limit-resumed", "another-sessions-message"])
def test_a_limit_during_the_wrap_up_waits_then_the_turn_end_types_the_text(desktop, factory_home, resumed):
    uri = factory_home.db_uri
    scope = agent(uri, "held")
    _stop(desktop, "held")
    append_event(db_uri=uri, event=events.LimitReached(**scope, source="hook", data=events.LimitReachedData()))
    row = _row(uri, "held")
    assert (row["state"], row["line_code"], row["stop_pending"]) == ("limit_reached", "stop_wrap_up_waits_limit", "wrap_up")
    assert _ready(desktop)["commands"] == []
    turn = 1 if resumed else 2
    if resumed:
        append_event(db_uri=uri, event=events.LimitResumed(**scope, source="hook", data=events.NoData()))
    else:
        _turn(uri, scope, turn, opened_by="peer_message", prompt="hi")
    row = _row(uri, "held")
    assert (row["state"], row["line_code"], row["stop_pending"]) == ("stopping", "stopping_turn", None)
    _end(uri, scope, turn)
    _type_once(desktop, uri, scope, turn + 1)
    _card(uri, scope)
    _end(uri, scope, turn + 1)
    assert _row(uri, "held")["line_code"] == "stopped_wrote_note"


def test_a_permission_ask_during_the_wrap_up_moves_the_row_to_needs_you_and_the_answer_continues_it(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "asker")
    _stop(desktop, "asker")
    _ask(uri, scope, "ask-1")
    row = _row(uri, "asker")
    assert (row["state"], row["line_code"], row["stop_pending"]) == ("needs_you", "stop_wrap_up_waits_ask", "wrap_up")
    _answer(uri, scope, "ask-1")
    row = _row(uri, "asker")
    assert (row["state"], row["line_code"]) == ("stopping", "stopping_turn")
    _end(uri, scope, 1)
    _type_once(desktop, uri, scope, 2)
    _card(uri, scope)
    _end(uri, scope, 2)
    assert _row(uri, "asker")["line_code"] == "stopped_wrote_note"



def test_stop_on_an_agent_left_idle_by_an_answer_after_its_turn_stops_it_with_nothing_typed(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "signed")
    _sign_off(uri, scope, "ask-1")
    _answer(uri, scope, "ask-1")
    assert _row(uri, "signed")["state"] == "idle"
    assert _stop(desktop, "signed")["commands"] == []
    row = _row(uri, "signed")
    assert (row["state"], row["line_code"]) == ("stopped", "stopped")
    assert _stopped(uri) == [("signed", "wrap_up", False)]


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
@pytest.mark.parametrize("pause_first", [False, True])
def test_stop_with_an_idle_sign_off_needs_no_key_even_after_pause_all(*, desktop, factory_home, harness, pause_first):
    uri = factory_home.db_uri
    scope = agent(uri, "signer", harness=harness)
    _sign_off(uri, scope, "ask-1")
    claimed = []
    if pause_first:
        claimed = desktop.post(STOP_ALL_NOW_PATH, headers=HEADERS, json={"how": "wrap_up"}).json()["commands"]
    reply = desktop.post(STOP_NOW_PATH, headers=HEADERS, json={
        "session_id": "signer", "interrupt_pending": pause_first,
    })
    assert reply.status_code == 200 and reply.json()["commands"] == []
    row = _row(uri, "signer")
    assert (row["state"], row["action_code"], row["blocking_asks"]) == ("stopped", "resume", {})
    assert _stopped(uri) == [("signer", "now", False)]
    if pause_first:
        command, = claimed
        assert observe(desktop, command, "authorized").status_code == 409
    assert _ready(desktop)["commands"] == []
    _turn(uri, scope, 2)
    assert _row(uri, "signer")["state"] == "working"


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
@pytest.mark.parametrize("timing", ["idle", "active", "after_request"])
def test_pause_all_writes_one_note_with_the_sign_off_open(*, desktop, factory_home, harness, timing):
    uri = factory_home.db_uri
    scope = agent(uri, "signer", harness=harness)
    if timing != "after_request":
        _open_sign_off(uri=uri, scope=scope, ask_id="ask-1")
    if timing == "idle":
        _end(uri, scope, 1)
    commands = desktop.post(STOP_ALL_NOW_PATH, headers=HEADERS, json={"how": "wrap_up"}).json()["commands"]
    if timing == "after_request":
        _open_sign_off(uri=uri, scope=scope, ask_id="ask-1")
    row = _row(uri, "signer")
    assert (row["state"], row["action_code"]) == ("stopping", "stop_now")
    if timing != "idle":
        key, = commands
        assert key["step"] == "interrupt" and _ready(desktop)["commands"] == []
        _end(uri, scope, 1)
        commands = _ready(desktop)["commands"]
    command, = commands
    assert (command["how"], command["step"]) == ("wrap_up", "note")
    assert observe(desktop, command, "authorized").status_code == 204
    assert observe(desktop, command, "dispatched").status_code == 204
    _turn(uri, scope, 2, opened_by="wrap_up", prompt=WRAP_UP_TEXT)
    _card(uri, scope)
    _end(uri, scope, 2)
    assert _row(uri, "signer")["line_code"] == "stopped_wrote_note"
    assert _stopped(uri) == [("signer", "wrap_up", True)]
    assert _ready(desktop)["commands"] == []


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
def test_stop_interrupts_the_note_turn_once_with_the_sign_off_open(*, desktop, factory_home, harness):
    uri = factory_home.db_uri
    scope = agent(uri, "signer", harness=harness)
    _sign_off(uri, scope, "ask-1")
    note, = desktop.post(STOP_ALL_NOW_PATH, headers=HEADERS, json={"how": "wrap_up"}).json()["commands"]
    assert observe(desktop, note, "authorized").status_code == 204
    _turn(uri, scope, 2, opened_by="wrap_up", prompt=WRAP_UP_TEXT)
    command, = _stop(desktop, "signer", "now")["commands"]
    assert (command["how"], command["turn_index"]) == ("now", 2)
    assert observe(desktop, note, "dispatched").status_code == 409
    for outcome in ("authorized", "dispatched"):
        assert observe(desktop, command, outcome).status_code == 204
    if harness == "claude_code":
        assert observe(desktop, command, "stopped").status_code == 204
    else:
        append_event(db_uri=uri, event=events.TurnEnded(
            **scope, source="hook", harness_session_id="conversation",
            data=events.TurnEndedData(turn_index=2, reason="interrupt"),
        ))
    assert _stopped(uri) == [("signer", "now", False)] and _ready(desktop)["commands"] == []


def test_stop_on_an_agent_already_waiting_outside_says_it_writes_its_note_when_its_wait_ends(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "bg")
    _end(uri, scope, 1, background=2)
    assert _row(uri, "bg")["state"] == "waiting_outside"
    _stop(desktop, "bg")
    row = _row(uri, "bg")
    assert (row["state"], row["line_code"], row["line_args"].get("cause"), row["action_code"]) == (
        "waiting_outside", "stop_wrap_up_waits_outside", None, "stop_now",
    )
    assert _ready(desktop)["commands"] == []
    # Stop now from the row ends it at once, with nothing typed.
    reply = desktop.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": "bg", "interrupt_pending": True})
    assert reply.json()["commands"] == []
    assert _row(uri, "bg")["state"] == "stopped"


def test_a_wrap_up_turn_that_leaves_background_tasks_before_the_card_is_not_finished(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "bg")
    _stop(desktop, "bg")
    _end(uri, scope, 1)
    _type_once(desktop, uri, scope, 2)
    _end(uri, scope, 2, background=2)
    row = _row(uri, "bg")
    assert (row["line_code"], row["line_args"]["cause"]) == ("stop_wrap_up_unfinished", "background_tasks")
    assert _stopped(uri) == []
    # The tasks' notice opens a turn, and its end finishes the wrap-up without typing the text again.
    _turn(uri, scope, 3, opened_by="task_notification")
    _card(uri, scope)
    _end(uri, scope, 3)
    assert _ready(desktop)["commands"] == []
    assert _row(uri, "bg")["line_code"] == "stopped_wrote_note"


@pytest.mark.parametrize("outcome", ["unconfirmed", "no_row", "dialog"])
def test_a_typing_refused_with_no_turn_since_is_claimed_again_after_the_retry_wait(desktop, factory_home, monkeypatch, outcome):
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    _stop(desktop, "build")
    _end(uri, scope, 1)
    command, = _ready(desktop)["commands"]
    assert observe(desktop, command, outcome).status_code == 204
    row = _row(uri, "build")
    assert (row["state"], row["line_code"], row["action_code"], row["stop_attempt"]["phase"]) == (
        "stopping", "stopping_wrap_up", "stop_now", "ready",
    )
    # Within the wait the poll claims nothing and still reports the stop pending.
    waiting = _ready(desktop)
    assert (waiting["commands"], waiting["pending"]) == ([], True)
    monkeypatch.setattr(session_wrap_up, "WRAP_UP_RETRY_AFTER", timedelta(0))
    again, = _ready(desktop)["commands"]
    assert (again["attempt_id"], again["turn_index"]) == (command["attempt_id"], 1)
    assert observe(desktop, again, "authorized").status_code == 204
    assert observe(desktop, again, "dispatched").status_code == 204
    _turn(uri, scope, 2, opened_by="wrap_up", prompt=WRAP_UP_TEXT)
    _end(uri, scope, 2)
    assert _row(uri, "build")["state"] == "stopped"


def test_the_retry_wait_holds_its_agent_while_the_poll_claims_another(desktop, factory_home):
    uri = factory_home.db_uri
    first = agent(uri, "first")
    second = agent(uri, "second")
    _stop(desktop, "first")
    _end(uri, first, 1)
    refused, = _ready(desktop)["commands"]
    assert observe(desktop, refused, "unconfirmed").status_code == 204
    _stop(desktop, "second")
    _end(uri, second, 1)
    command, = _ready(desktop)["commands"]
    assert command["session_id"] == "second"
    assert _phase(uri, "first") == "ready"


def test_a_claim_that_expires_is_claimed_again(desktop, factory_home, monkeypatch, no_retry_wait):
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    _stop(desktop, "build")
    _end(uri, scope, 1)
    command, = _ready(desktop)["commands"]
    monkeypatch.setattr(stop_commands, "_CLAIM_TIMEOUT", timedelta(0))
    # The poll that finds the claim expired records it, and the next one claims the text again.
    assert _ready(desktop)["commands"] == []
    assert _phase(uri, "build") == "ready"
    again, = _ready(desktop)["commands"]
    assert again["attempt_id"] == command["attempt_id"]


def test_a_refusal_after_the_users_own_turn_started_waits_for_that_turns_end(desktop, factory_home, no_retry_wait):
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    _stop(desktop, "build")
    _end(uri, scope, 1)
    command, = _ready(desktop)["commands"]
    _turn(uri, scope, 2)
    assert observe(desktop, command, "unconfirmed").status_code == 204
    assert (_phase(uri, "build"), _row(uri, "build")["stop_attempt"]["turn_index"]) == ("awaiting_turn_end", 2)
    assert _ready(desktop)["commands"] == []
    _end(uri, scope, 2)
    again, = _ready(desktop)["commands"]
    assert (again["attempt_id"], again["turn_index"]) == (command["attempt_id"], 2)


def test_a_turn_that_starts_while_the_text_waits_for_a_turn_end_becomes_the_one_it_waits_for(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    _stop(desktop, "build")
    _end(uri, scope, 1)
    _turn(uri, scope, 2)
    _end(uri, scope, 2, background=1)
    assert _phase(uri, "build") == "pending_outside"
    # A turn that opens by itself gets the Pause's key (test_wrap_up_interrupt.py); the person's own prompt runs on.
    _turn(uri, scope, 3)
    assert (_phase(uri, "build"), _row(uri, "build")["stop_attempt"]["turn_index"]) == ("awaiting_turn_end", 3)
    _turn(uri, scope, 4)
    assert _row(uri, "build")["stop_attempt"]["turn_index"] == 4
    _end(uri, scope, 4)
    command, = _ready(desktop)["commands"]
    assert command["turn_index"] == 4


def test_an_unconfirmed_receipt_for_the_users_draft_says_the_wrap_up_waits_for_their_text(desktop, factory_home, no_retry_wait):
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    _stop(desktop, "build")
    _end(uri, scope, 1)
    command, = _ready(desktop)["commands"]
    assert observe(desktop, command, "unconfirmed", reason="draft").status_code == 204
    row = _row(uri, "build")
    assert (row["state"], row["line_code"], row["action_code"]) == ("stopping", "stop_wrap_up_waits_draft", "stop_now")
    with Session(create_engine(uri)) as db:
        updated = db.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "stop.updated")
                          .order_by(FactoryEventRow.seq.desc())).first()
    assert (updated.data["outcome"], updated.data["reason"]) == ("unconfirmed", "draft")
    # The line stays through the next claim, and the typing that goes in ends it.
    again, = _ready(desktop)["commands"]
    assert _row(uri, "build")["line_code"] == "stop_wrap_up_waits_draft"
    assert observe(desktop, again, "authorized").status_code == 204
    assert observe(desktop, again, "dispatched").status_code == 204
    assert _row(uri, "build")["line_code"] == "stopping_wrap_up"


def test_a_reason_goes_only_with_an_unconfirmed_receipt_for_a_wrap_up(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    _stop(desktop, "build")
    _end(uri, scope, 1)
    command, = _ready(desktop)["commands"]
    assert observe(desktop, command, "authorized", reason="draft").status_code == 422
    assert _phase(uri, "build") == "claimed"
    agent(uri, "now")
    key, = _stop(desktop, "now", how="now")["commands"]
    assert observe(desktop, key, "unconfirmed", reason="draft").status_code == 422
    assert _row(uri, "now")["stop_attempt"]["phase"] == "claimed"
    assert observe(desktop, command, "unconfirmed", reason="draft").status_code == 204


@pytest.mark.parametrize("opened_by", ["wrap_up", "user"])
def test_a_text_typed_but_not_sent_is_never_typed_again_and_the_next_turn_is_the_wrap_ups(
    desktop, factory_home, no_retry_wait, opened_by,
):
    """The user presses Enter on the text in the agent's box, alone or after words of their own."""
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    _stop(desktop, "build")
    _end(uri, scope, 1)
    command, = _ready(desktop)["commands"]
    assert observe(desktop, command, "authorized").status_code == 204
    at = datetime.now(UTC).isoformat()
    assert observe(desktop, command, "typed_not_sent", at=at).status_code == 204
    # A receipt sent again after its reply was lost changes nothing.
    assert observe(desktop, command, "typed_not_sent", at=at).status_code == 204
    assert observe(desktop, command, "dispatched").status_code == 409
    row = _row(uri, "build")
    assert (row["state"], row["line_code"], row["action_code"]) == ("stopping", "stop_wrap_up_typed_not_sent", "stop_now")
    assert row["stop_attempt"]["sent_at"] is not None
    assert _ready(desktop)["commands"] == []
    with Session(create_engine(uri)) as db:
        assert session_wrap_up.text_typed(db=db, session_id="build") is True
    _turn(uri, scope, 2, opened_by=opened_by, prompt=WRAP_UP_TEXT if opened_by == "wrap_up" else f"Also {WRAP_UP_TEXT}")
    assert _phase(uri, "build") == "wrap_up_running"
    _card(uri, scope)
    _end(uri, scope, 2)
    assert _row(uri, "build")["line_code"] == "stopped_wrote_note"
    assert _stopped(uri) == [("build", "wrap_up", True)]


def _typed_not_sent(client, uri: str, name: str) -> dict:
    """An idle agent whose box holds the wrap-up's text, since the typing stopped before Enter."""
    scope = agent(uri, name)
    _stop(client, name)
    _end(uri, scope, 1)
    command, = _ready(client)["commands"]
    for outcome in ("authorized", "typed_not_sent"):
        assert observe(client, command, outcome).status_code == 204
    return scope


@pytest.mark.parametrize("opener", ["peer_message", "task_notification"])
@pytest.mark.parametrize(("opened", "ended"), [
    (None, None), ("claimed", None), ("claimed", "authorized"), ("authorized", None), ("authorized", "authorized"),
])
def test_another_sessions_turn_leaves_a_text_typed_but_not_sent_waiting_for_its_enter(
    desktop, factory_home, opened, ended, opener,
):
    """Another session's message, or a finished background task's notice, sent none of the text, so the agent wasn't
    asked for its note yet. Its first turn starts after the receipt, or while desktop main holds the grant
    (``opened``), and can end before the receipt (``ended``). The person's own Pause sends a turn that starts before the
    grant a key instead (test_wrap_up_interrupt.py)."""
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    waiting_pause(uri=uri, session_id="build")
    _end(uri, scope, 1)
    command, = _ready(desktop)["commands"]
    for phase in ("claimed", "authorized", "typed_not_sent"):
        if phase != "claimed":
            assert observe(desktop, command, phase).status_code == 204
        if phase == opened:
            _turn(uri, scope, 2, opened_by=opener, prompt="hi")
        if phase == ended:
            _end(uri, scope, 2)
    waiting = ("stopping", "stop_wrap_up_typed_not_sent", "stop_now")
    for index in (2, 3):
        if index == 3 or opened is None:
            _turn(uri, scope, index, opened_by=opener, prompt="hi")
        row = _row(uri, "build")
        assert (row["state"], row["line_code"], row["action_code"]) == waiting
        if index == 3 or ended is None:
            _end(uri, scope, index)
        row = _row(uri, "build")
        assert (row["state"], row["line_code"], row["action_code"]) == waiting
        assert (_phase(uri, "build"), _stopped(uri)) == ("typed_not_sent", [])
    assert _ready(desktop)["commands"] == []
    _turn(uri, scope, 4, opened_by="wrap_up", prompt=WRAP_UP_TEXT)
    assert _phase(uri, "build") == "wrap_up_running"
    _card(uri, scope)
    _end(uri, scope, 4)
    assert _row(uri, "build")["line_code"] == "stopped_wrote_note"
    assert _stopped(uri) == [("build", "wrap_up", True)]


def test_the_users_own_turn_during_the_typing_ends_a_text_typed_but_not_sent(desktop, factory_home):
    """The user's Enter can go in before Cowork's, on the text that Cowork typed so far."""
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    _stop(desktop, "build")
    _end(uri, scope, 1)
    command, = _ready(desktop)["commands"]
    assert observe(desktop, command, "authorized").status_code == 204
    _turn(uri, scope, 2, opened_by="user", prompt="Write your resume")
    assert observe(desktop, command, "typed_not_sent").status_code == 204
    _end(uri, scope, 2)
    assert _stopped(uri) == [("build", "wrap_up", False)]


def test_another_sessions_turn_during_a_typing_that_wrote_nothing_makes_the_text_wait_for_its_end(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    waiting_pause(uri=uri, session_id="build")
    _end(uri, scope, 1)
    command, = _ready(desktop)["commands"]
    assert observe(desktop, command, "authorized").status_code == 204
    _turn(uri, scope, 2, opened_by="peer_message", prompt="hi")
    assert observe(desktop, command, "unconfirmed").status_code == 204
    assert (_phase(uri, "build"), _ready(desktop)["commands"]) == ("awaiting_turn_end", [])
    _end(uri, scope, 2)
    command, = _ready(desktop)["commands"]
    assert (command["how"], command["turn_index"]) == ("wrap_up", 2)


@pytest.mark.parametrize("opener", ["peer_message", "task_notification"])
@pytest.mark.parametrize("running", [True, False])
def test_stop_now_stops_an_agent_whose_unsent_wrap_up_text_another_sessions_turn_left(desktop, factory_home, running, opener):
    uri = factory_home.db_uri
    scope = _typed_not_sent(desktop, uri, "build")
    _turn(uri, scope, 2, opened_by=opener, prompt="hi")
    if not running:
        _end(uri, scope, 2)
    commands = _stop(desktop, "build", how="now")["commands"]
    assert [(command["how"], command["turn_index"]) for command in commands] == ([("now", 2)] if running else [])
    assert _row(uri, "build")["state"] == ("working" if running else "stopped")


def test_a_later_turn_that_reads_as_the_users_ends_a_typed_wrap_up(desktop, factory_home):
    """Claude Code's agent list reports the wrap-up turn's start as the user's."""
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    _stop(desktop, "build")
    _end(uri, scope, 1)
    _typed(desktop, scope)
    _turn(uri, scope, 2, opened_by="user", prompt=WRAP_UP_TEXT)
    assert _row(uri, "build")["state"] == "stopping"
    _end(uri, scope, 2)
    row = _row(uri, "build")
    assert (row["state"], row["line_code"]) == ("stopped", "stopped_no_note")
    assert _stopped(uri) == [("build", "wrap_up", False)]


def test_a_wrap_up_gets_no_watch_and_refuses_a_keys_receipts(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    _stop(desktop, "build")
    _end(uri, scope, 1)
    command = _typed(desktop, scope)
    assert _ready(desktop)["watches"] == []
    for outcome in ("stopped", "force_offered", "force_authorized", "forced"):
        assert observe(desktop, command, outcome).status_code == 409, outcome
    assert (_row(uri, "build")["state"], _phase(uri, "build")) == ("stopping", "dispatched")
    assert _stopped(uri) == []


def test_stop_now_over_a_claimed_wrap_up_with_no_turn_open_stops_the_agent_at_once(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    _stop(desktop, "build")
    _end(uri, scope, 1)
    claimed, = _ready(desktop)["commands"]
    reply = desktop.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": "build"}).json()
    assert reply["commands"] == []
    assert _row(uri, "build")["state"] == "stopped"
    assert _stopped(uri) == [("build", "now", False)]
    assert observe(desktop, claimed, "authorized").status_code == 409


def test_stop_now_over_an_authorized_wrap_up_sends_the_key_since_the_text_may_be_going_in(desktop, factory_home):
    """Desktop main holds the grant and may be typing into the agent's terminal, so the turn the text opens counts as
    about to run. An Anton agent's sidecar starts no turn once replaced (tests/factory/test_anton_wrap_up.py)."""
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    _stop(desktop, "build")
    _end(uri, scope, 1)
    claimed, = _ready(desktop)["commands"]
    assert observe(desktop, claimed, "authorized").status_code == 204
    command, = desktop.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": "build"}).json()["commands"]
    assert command["how"] == "now"
    assert (_row(uri, "build")["state"], _stopped(uri)) == ("working", [])


def test_stop_now_over_a_claimed_wrap_up_after_the_user_started_a_turn_sends_the_key(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    _stop(desktop, "build")
    _end(uri, scope, 1)
    _ready(desktop)
    _turn(uri, scope, 2)
    command, = desktop.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": "build"}).json()["commands"]
    assert (command["how"], command["turn_index"]) == ("now", 2)
    assert _stopped(uri) == []


def test_stop_now_during_a_wrap_up_replaces_it(desktop, factory_home):
    uri = factory_home.db_uri
    agent(uri, "build")
    _stop(desktop, "build")
    reply = desktop.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": "build", "interrupt_pending": True}).json()
    command, = reply["commands"]
    assert (command["how"], command["force"]) == ("now", False)
    assert _row(uri, "build")["stop_attempt"]["how"] == "now"


def test_a_second_stop_changes_nothing(desktop, factory_home):
    uri = factory_home.db_uri
    agent(uri, "build")
    _stop(desktop, "build")
    attempt = _row(uri, "build")["stop_attempt"]["id"]
    _stop(desktop, "build")
    assert _row(uri, "build")["stop_attempt"]["id"] == attempt
    assert [r.kind for r in events_after(db_uri=uri, after=0)].count("stop.requested") == 1


def test_stop_all_wraps_up_working_rows_stops_idle_ones_and_holds_a_limited_one(desktop, factory_home):
    uri = factory_home.db_uri
    agent(uri, "working")
    agent(uri, "idle", state="idle")
    limited = agent(uri, "limited")
    append_event(db_uri=uri, event=events.LimitReached(**limited, source="hook", data=events.LimitReachedData()))
    response = desktop.post(STOP_ALL_NOW_PATH, headers=HEADERS, json={"how": "wrap_up"})
    assert response.status_code == 200, response.text
    assert [(c["session_id"], c["step"]) for c in response.json()["commands"]] == [("working", "interrupt")]
    assert _row(uri, "working")["state"] == "stopping"
    assert _row(uri, "idle")["state"] == "stopped"
    row = _row(uri, "limited")
    assert (row["state"], row["stop_pending"]) == ("limit_reached", "wrap_up")


def test_stop_all_holds_a_row_that_needs_you_and_one_waiting_outside_without_typing(desktop, factory_home):
    uri = factory_home.db_uri
    asker = agent(uri, "asker")
    _ask(uri, asker, "ask-1")
    waiting = agent(uri, "waiting")
    _end(uri, waiting, 1, background=1)
    response = desktop.post(STOP_ALL_NOW_PATH, headers=HEADERS, json={"how": "wrap_up"})
    assert response.status_code == 200, response.text
    assert (response.json()["commands"], response.json()["pending"]) == ([], True)
    row = _row(uri, "asker")
    assert (row["state"], row["line_code"], row["stop_pending"]) == ("needs_you", "stop_wrap_up_waits_ask", "wrap_up")
    row = _row(uri, "waiting")
    assert (row["state"], row["line_code"], row["action_code"]) == ("waiting_outside", "stop_wrap_up_waits_outside", "stop_now")
    _answer(uri, asker, "ask-1")
    assert _row(uri, "asker")["state"] == "stopping"
    assert _stopped(uri) == []


def test_a_pause_that_waits_holds_a_working_anton_agent_and_pause_all_stops_the_turns_of_the_others(desktop, factory_home):
    """cowork.factory.anton_wrap_up gives the text once the reply ends (tests/factory/test_anton_wrap_up.py)."""
    uri = factory_home.db_uri
    agent(uri, "anton", harness="anton")
    assert waiting_pause(uri=uri, session_id="anton").commands == []
    row = _row(uri, "anton")
    assert (row["state"], row["line_code"], row["action_code"]) == ("stopping", "stopping_wrap_up", "stop_now")
    assert (row["stop_attempt"]["how"], row["stop_attempt"]["phase"]) == ("wrap_up", "awaiting_turn_end")
    agent(uri, "other-anton", harness="anton")
    agent(uri, "build")
    response = desktop.post(STOP_ALL_NOW_PATH, headers=HEADERS, json={"how": "wrap_up"})
    assert response.status_code == 200, response.text
    assert [(c["session_id"], c["step"]) for c in response.json()["commands"]] == [
        ("build", "interrupt"), ("other-anton", "interrupt"),
    ]
    for name in ("other-anton", "build"):
        assert (_row(uri, name)["state"], _row(uri, name)["stop_attempt"]["how"]) == ("stopping", "wrap_up"), name


def test_stop_all_with_no_body_stays_stop_now(desktop, factory_home):
    uri = factory_home.db_uri
    agent(uri, "working")
    command, = desktop.post(STOP_ALL_NOW_PATH, headers=HEADERS).json()["commands"]
    assert command["how"] == "now"


def test_a_wrap_up_takes_neither_force_nor_interrupt_pending(desktop, factory_home):
    agent(factory_home.db_uri, "build")
    for extra in ({"force": True}, {"interrupt_pending": True}):
        body = {"session_id": "build", "how": "wrap_up", **extra}
        assert desktop.post(STOP_NOW_PATH, headers=HEADERS, json=body).status_code == 422


def test_the_wrap_up_text_typed_by_the_user_alone_opens_a_user_turn(factory_home):
    uri = factory_home.db_uri
    from cowork.factory.lineage import run_factory_migrations
    run_factory_migrations(db_uri=uri)
    agent(uri, "build")
    with Session(create_engine(uri)) as db:
        assert session_wrap_up.text_typed(db=db, session_id="build") is False


def test_a_stopping_row_keeps_its_time_and_the_stop_time_is_the_stopped_event(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    _stop(desktop, "build")
    _end(uri, scope, 1)
    _type_once(desktop, uri, scope, 2)
    before = datetime.now(UTC)
    _end(uri, scope, 2)
    stopped_at = datetime.fromisoformat(_row(uri, "build")["state_since"])
    assert stopped_at >= before.replace(microsecond=0)


def test_a_turn_end_stamped_before_the_stop_still_readies_the_text(desktop, factory_home):
    """The turn ended just before the click, and its event reached the sidecar just after it."""
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    before = datetime.now(UTC)
    _stop(desktop, "build")
    _end(uri, scope, 1, at=before)
    command, = _ready(desktop)["commands"]
    assert command["how"] == "wrap_up"


def test_an_ask_inside_the_wrap_up_turn_moves_the_row_to_needs_you_and_the_answer_continues_it(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "asker")
    _stop(desktop, "asker")
    _end(uri, scope, 1)
    _type_once(desktop, uri, scope, 2)
    _ask(uri, scope, "ask-2")
    row = _row(uri, "asker")
    assert (row["state"], row["line_code"], row["stop_pending"]) == ("needs_you", "stop_wrap_up_waits_ask", "wrap_up")
    assert row["stop_attempt"]["phase"] == "wrap_up_running"
    _answer(uri, scope, "ask-2")
    assert (_row(uri, "asker")["state"], _phase(uri, "asker")) == ("stopping", "wrap_up_running")
    _card(uri, scope)
    _end(uri, scope, 2)
    assert _row(uri, "asker")["line_code"] == "stopped_wrote_note"
    assert _ready(desktop)["commands"] == []


@pytest.mark.parametrize("later_wrap_up", [False, True])
def test_the_earlier_note_stays_as_it_was_after_a_wrap_up_with_no_card(desktop, factory_home, later_wrap_up):
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    earlier = library.write_resume_card(
        db_uri=uri, owner_user_id="owner", project_id="project", session_id="build", flow_agent="coordinator",
        harness="claude_code", work_item_id=None, markdown="## Where I stand\n\nTests pass.\n",
    )
    before = library.list_page_versions(db_uri=uri, owner_user_id="owner", page_id=earlier.page_id)
    _stop(desktop, "build")
    _end(uri, scope, 1)
    _type_once(desktop, uri, scope, 2)
    _end(uri, scope, 2)
    assert _row(uri, "build")["line_code"] == "stopped_no_note"
    with Session(create_engine(uri)) as db:
        page = db.get(LibraryPageRow, earlier.page_id)
        assert (page.kind, page.head_version) == ("resume", earlier.version)
    assert library.list_page_versions(db_uri=uri, owner_user_id="owner", page_id=earlier.page_id) == before
    assert library.get_page_version(
        db_uri=uri, owner_user_id="owner", page_id=earlier.page_id, version=earlier.version,
    ).body_markdown == "## Where I stand\n\nTests pass.\n"
    _turn(uri, scope, 3)
    if later_wrap_up:
        _stop(desktop, "build")
        _end(uri, scope, 3)
        _type_once(desktop, uri, scope, 4)
        library.write_resume_card(db_uri=uri, owner_user_id="owner", project_id="project", session_id="build",
                                  flow_agent="coordinator", harness="claude_code", work_item_id=None, markdown="The current plan")
        _end(uri, scope, 4)
    else:
        _end(uri, scope, 3)
    append_event(db_uri=uri, event=events.SessionEnded(
        **scope, source="launcher", data=events.ReasonData(reason="transcript_missing"),
    ))
    shown = preview_resume(db_uri=uri, owner="owner", session_id="build", missing_transcript=True)
    if later_wrap_up:
        assert shown.agent.note is not None and shown.agent.note.markdown == "The current plan"
    else:
        assert shown.agent.note is None


def test_the_wrap_up_turns_record_keeps_its_own_end_and_is_not_interrupted(desktop, factory_home):
    uri = factory_home.db_uri
    scope = dict(user_id="owner", project_id="project", session_id="build", harness="claude_code")
    append_event(db_uri=uri, event=events.SessionLaunching(**scope, source="launcher", data=events.SessionLaunchingData(
        name="build", mode="manual", flow_agent="coordinator", launch_mode="own_login", started_by="user",
        launch=launch_pick(launched=events.HarnessPick(harness="claude_code", mode="manual", launch_mode="own_login")),
    )))
    _turn(uri, scope, 1)
    _stop(desktop, "build")
    _end(uri, scope, 1)
    _type_once(desktop, uri, scope, 2)
    _card(uri, scope)
    _end(uri, scope, 2)
    assert _stopped(uri) == [("build", "wrap_up", True)]
    with Session(create_engine(uri)) as db:
        records = db.exec(select(FactoryTurnRecordRow).where(FactoryTurnRecordRow.session_id == "build")
                          .order_by(FactoryTurnRecordRow.turn_index)).all()
    assert [(r.turn_index, r.opened_by, r.interrupted) for r in records] == [(1, "user", False), (2, "wrap_up", False)]


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
@pytest.mark.parametrize("answer", [True, False])
def test_pause_after_resume_writes_a_note_only_if_the_sign_off_is_still_open(*, desktop, factory_home, harness, answer):
    uri = factory_home.db_uri
    scope = agent(uri, "signer", harness=harness)
    _sign_off(uri, scope, "ask-1")
    assert _stop(desktop, "signer", "now")["commands"] == []
    _turn(uri, scope, 2, opened_by="resume")
    _end(uri, scope, 2)
    if answer:
        _answer(uri, scope, "ask-1")
    commands = desktop.post(STOP_ALL_NOW_PATH, headers=HEADERS, json={"how": "wrap_up"}).json()["commands"]
    if answer:
        assert commands == [] and _row(uri, "signer")["state"] == "stopped"
        return
    note, = commands
    assert note["how"] == "wrap_up"
    for outcome in ("authorized", "dispatched"):
        assert observe(desktop, note, outcome).status_code == 204
    _turn(uri, scope, 3, opened_by="wrap_up", prompt=WRAP_UP_TEXT)
    _card(uri, scope)
    _end(uri, scope, 3)
    assert _stopped(uri) == [("signer", "now", False), ("signer", "wrap_up", True)]
